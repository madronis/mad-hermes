//! Typed `config.yaml` schema, dot-path getter/setter, and atomic persistence.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use serde::de::{Error as _, MapAccess, Visitor};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{HermesError, HermesResult};
use crate::paths::open_regular_nofollow;
use crate::types::ThemeName;

/// Return the process-wide lock that serializes read-modify-write cycles for
/// one configuration file path.
///
/// The lock key is the canonical path when the file exists, otherwise the
/// canonical parent directory joined with the file name, or the absolute path
/// as a last resort. Different relative or symlinked spellings of the same
/// file therefore share one lock. A poisoned lock is recovered so one panicked
/// writer cannot disable later config updates for the rest of the process.
#[must_use]
pub fn config_file_lock(path: &Path) -> Arc<Mutex<()>> {
    static CONFIG_FILE_LOCKS: LazyLock<Mutex<HashMap<PathBuf, Arc<Mutex<()>>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    let key = normalized_config_lock_path(path);
    let mut locks = CONFIG_FILE_LOCKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(locks.entry(key).or_default())
}

fn normalized_config_lock_path(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    if let Some(parent) = path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(canonical_parent) = std::fs::canonicalize(parent) {
            return match path.file_name() {
                Some(name) => canonical_parent.join(name),
                None => canonical_parent,
            };
        }
    }
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
}

/// A guard holding the OS advisory lock on `<path>.lock`.
///
/// The caller holds the process-local per-path mutex separately; this guard
/// only serializes writers in other processes.
pub struct ConfigFileOsLock {
    _guard: crate::secrets::FileMutationGuard<'static>,
}

/// Acquire the OS advisory lock on `<path>.lock` for one configuration
/// read-modify-write cycle, without the process-local path mutex.
pub fn config_file_os_lock(path: &Path) -> HermesResult<ConfigFileOsLock> {
    Ok(ConfigFileOsLock {
        _guard: crate::secrets::acquire_file_os_lock(path)?,
    })
}

/// Run one read-modify-write cycle for the user configuration at `path`.
///
/// The process-wide path lock and the OS advisory lock on `<path>.lock` are
/// held from the read through the atomic write, so a concurrent writer in
/// another process cannot have its settings clobbered by a stale read. The
/// closure receives the configuration as it is on disk right now, not a copy
/// captured before the lock was taken.
pub fn user_config_edit<T>(
    path: &Path,
    mutate: impl FnOnce(&mut HermesConfig) -> HermesResult<T>,
) -> HermesResult<T> {
    let process_lock = config_file_lock(path);
    let _process_guard = process_lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _os_guard = config_file_os_lock(path)?;
    let mut config = HermesConfig::load(path)?;
    let value = mutate(&mut config)?;
    config.save_atomic(path)?;
    Ok(value)
}

/// Process-wide claim naming the folder the active single-session CLI chose.
///
/// A claim exists only in a single-session CLI process, for a folder on this
/// host (local backend): the folder its session chose (`-w`, `/worktree new`,
/// `/resume`, `--in`). `terminal.cwd` is the launch default: every bridge and
/// `.env` load runs as it always has, then the claim writer puts the claimed
/// folder back.
static SESSION_CWD_CLAIM: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Whether the terminal backend is the local host backend.
#[must_use]
pub fn local_backend_active() -> bool {
    std::env::var("TERMINAL_ENV").map_or(true, |value| value.trim().eq_ignore_ascii_case("local"))
}

/// Publish `path` as the session's working folder and claim it while the
/// backend is local.
///
/// Any other backend keeps the caller's plain write, so the next bridge
/// restores its configured folder. The claim is process-global and lives only
/// for this process; a gateway runner never claims a folder.
pub fn claim_session_cwd(path: &Path) {
    claim_session_cwd_for_backend(
        path,
        if local_backend_active() {
            "local"
        } else {
            "remote"
        },
    );
}

fn claim_session_cwd_for_backend(path: &Path, backend: &str) {
    if !backend.trim().eq_ignore_ascii_case("local") {
        return;
    }
    let mut claim = SESSION_CWD_CLAIM
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *claim = Some(path.to_path_buf());
}

/// Return the folder claimed by [`claim_session_cwd`], if any.
///
/// Callers that spawn a process must still verify the folder exists; a claim
/// whose directory was removed is dropped by [`clear_session_cwd_claim`].
#[must_use]
pub fn session_cwd_claim() -> Option<PathBuf> {
    let claim = SESSION_CWD_CLAIM.lock().ok()?;
    claim.clone()
}

/// Put the claimed folder back into a staged environment map while its
/// backend is local; a backend switch drops the claim.
///
/// Only a copy about to be published into this process's own environment is
/// rewritten. Any other mapping, e.g. another profile's child env, is left as
/// the caller built it.
pub fn reapply_session_cwd_claim(target: &mut BTreeMap<String, String>) {
    let Some(claim) = session_cwd_claim() else {
        return;
    };
    let backend = target
        .get("TERMINAL_ENV")
        .map_or("local", String::as_str)
        .trim()
        .to_ascii_lowercase();
    if backend != "local" {
        clear_session_cwd_claim();
        return;
    }
    let claim_text = claim.to_string_lossy().into_owned();
    if target
        .get("TERMINAL_CWD")
        .is_none_or(|value| value.as_str() != claim_text.as_str())
    {
        target.insert("TERMINAL_CWD".to_owned(), claim_text);
    }
}

/// Drop the process-wide session folder claim.
pub fn clear_session_cwd_claim() {
    let mut claim = SESSION_CWD_CLAIM
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *claim = None;
}

/// Approval enforcement mode for shell commands, writes, and sensitive tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Prompt human approval for every mutating or elevated command.
    #[default]
    Ask,
    /// Allow read-only operations automatically; refuse or ask for mutations.
    ///
    /// Upstream configs spell this mode `manual`.
    #[serde(alias = "manual")]
    Safe,
    /// Auto-allow low-risk dev commands; prompt on destructive/network/privilege patterns.
    Smart,
    /// Auto-approve all non-forbidden tool calls (non-interactive automation).
    ///
    /// Upstream configs spell this mode `off`; explicit `deny` rules and the
    /// hard forbidden floor still apply.
    #[serde(alias = "off")]
    Yolo,
}

/// Per-tool approval verb configured under `approvals.tools`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolVerb {
    /// No per-tool policy override; falls through to the standard approval rules.
    Allow,
    /// Prompt for approval before every invocation.
    Ask,
    /// Refuse the tool even when approval modes would otherwise allow it.
    Deny,
}

/// Terminal execution backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminalBackendKind {
    /// Direct local host subprocess with scoped environment.
    #[default]
    Local,
    /// Isolated Docker / Podman container workspace.
    Docker,
    /// Remote SSH workspace.
    Ssh,
    /// Ephemeral Kubernetes sandbox Pod (gVisor / Kata / KUBSEM).
    Kubernetes,
    /// Modal serverless sandbox.
    Modal,
    /// Daytona workspace sandbox.
    Daytona,
    /// Vercel sandbox.
    Vercel,
}

/// Typed subset of the upstream `agent:` configuration section.
///
/// Settings without a Rust consumer remain in [`AgentSection::upstream`] so a
/// configuration written by a newer upstream release still round-trips
/// without losing data.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AgentSection {
    /// Optional OpenAI fast-mode tier requested for primary completions.
    ///
    /// Upstream writes an empty string for the default (`normal`) tier, so
    /// consumers must trim and reject empty values before requesting it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    /// Upstream `agent.*` settings retained without typed semantics.
    #[serde(flatten)]
    pub upstream: BTreeMap<String, serde_json::Value>,
}

impl AgentSection {
    /// Return whether this section carries no configured value.
    fn is_empty(&self) -> bool {
        self.service_tier.is_none() && self.upstream.is_empty()
    }
}

/// Stable Chromium browser identifiers accepted for real-profile browsing.
pub const REAL_PROFILE_BROWSER_KEYS: &[&str] =
    &["chrome", "chromium", "brave", "brave-origin", "edge"];

/// Normalize an optional `browser.real_profile_browser` value.
///
/// Blank values follow the operating system default. Every nonblank value must
/// name one stable browser identifier; there is deliberately no fallback from
/// an unknown identifier to another browser or an absolute path.
pub fn normalize_real_profile_browser(raw: &str) -> HermesResult<Option<String>> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Config(
            "browser.real_profile_browser must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if raw.len() > 32 {
        return Err(HermesError::Config(
            "browser.real_profile_browser must be a supported browser identifier".to_owned(),
        ));
    }
    let normalized = trimmed.to_ascii_lowercase();
    if REAL_PROFILE_BROWSER_KEYS.contains(&normalized.as_str()) {
        Ok(Some(normalized))
    } else {
        Err(HermesError::Config(format!(
            "browser.real_profile_browser must be blank or one of: {}",
            REAL_PROFILE_BROWSER_KEYS.join(", ")
        )))
    }
}

/// Normalize an optional Chromium source-profile directory name.
///
/// Only names Chromium itself creates are accepted. Separators, traversal,
/// absolute paths, control characters, and lookalike names fail closed rather
/// than selecting another profile.
pub fn normalize_real_profile_pin(raw: &str) -> HermesResult<Option<String>> {
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Config(
            "browser.real_profile_pin must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let numbered = trimmed.strip_prefix("Profile ").is_some_and(|number| {
        !number.is_empty() && number.len() <= 9 && number.bytes().all(|byte| byte.is_ascii_digit())
    });
    if raw.len() > 128
        || trimmed.contains(['/', '\\'])
        || matches!(trimmed, "." | "..")
        || (trimmed != "Default" && !numbered)
    {
        return Err(HermesError::Config(
            "browser.real_profile_pin must be blank, 'Default', or a numbered profile directory such as 'Profile 2'"
                .to_owned(),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

/// Real-profile browser selection and consent settings.
///
/// Other upstream `browser.*` settings remain in [`BrowserConfig::upstream`]
/// so consuming these fields does not discard unrelated configuration.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BrowserConfig {
    /// Whether the agent may browse with copies of the user's signed-in profile.
    pub use_real_profile: bool,
    /// Whether approved recovery may close the source browser on locked platforms.
    pub real_profile_autoclose: bool,
    /// Stable browser identifier, or blank to follow the operating system default.
    pub real_profile_browser: String,
    /// Chromium source-profile directory, or blank to follow the last-used profile.
    pub real_profile_pin: String,
    /// Remaining upstream browser settings retained without typed semantics.
    #[serde(flatten)]
    pub upstream: BTreeMap<String, serde_json::Value>,
}

impl BrowserConfig {
    /// Validate both identity selectors without substituting defaults for bad input.
    pub fn validate(&self) -> HermesResult<()> {
        normalize_real_profile_browser(&self.real_profile_browser)?;
        normalize_real_profile_pin(&self.real_profile_pin)?;
        Ok(())
    }

    /// Normalized explicit browser identifier, or `None` for the system default.
    pub fn normalized_browser(&self) -> HermesResult<Option<String>> {
        normalize_real_profile_browser(&self.real_profile_browser)
    }

    /// Normalized explicit source profile, or `None` for the last-used profile.
    pub fn normalized_pin(&self) -> HermesResult<Option<String>> {
        normalize_real_profile_pin(&self.real_profile_pin)
    }
}

/// Maximum concurrent children accepted for one fan-out call.
pub const MAX_FANOUT_LANE_WIDTH: usize = 128;

/// Maximum accepted task identities in one fan-out card.
pub const MAX_FANOUT_TASKS: usize = 1_024;

/// Validated, immutable concurrency cap used by one fan-out call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DelegationFanoutLimits {
    /// Hard cap of concurrent children for one delegate_task call.
    pub lane_width: usize,
}

/// Typed fan-out controls from the upstream `delegation:` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DelegationConfig {
    /// Hard limit of concurrent children for one delegate_task call. Zero has
    /// the upstream meaning of one lane; a longer task list is refused.
    pub max_concurrent_children: usize,
    /// Other delegation settings retained without fan-out semantics.
    #[serde(flatten)]
    pub upstream: BTreeMap<String, serde_json::Value>,
}

impl Default for DelegationConfig {
    fn default() -> Self {
        Self {
            max_concurrent_children: 10,
            upstream: BTreeMap::new(),
        }
    }
}

impl DelegationConfig {
    /// Validate and freeze the hard concurrency cap from this one section snapshot.
    pub fn fanout_limits(&self) -> HermesResult<DelegationFanoutLimits> {
        let lane_width = self.max_concurrent_children.max(1);
        if lane_width > MAX_FANOUT_LANE_WIDTH {
            return Err(HermesError::Config(format!(
                "delegation.max_concurrent_children must be within 1..={MAX_FANOUT_LANE_WIDTH}"
            )));
        }
        Ok(DelegationFanoutLimits { lane_width })
    }
}

/// Read a configuration once and derive one coherent fan-out limits snapshot.
///
/// An unreadable configuration is returned to the caller, which must not start
/// any child. The reader is `FnOnce`, making an accidental second load impossible.
pub fn read_fanout_limits<F>(read: F) -> HermesResult<DelegationFanoutLimits>
where
    F: FnOnce() -> HermesResult<HermesConfig>,
{
    read()?.delegation.fanout_limits()
}

/// Current upstream configuration schema version.
///
/// Version 67 replaced the installer-seeded local speech-to-text model.
/// Version 68 records a home's core-era IRC use before IRC left core for the
/// `irc` Hermes Labs plugin.
pub const CURRENT_CONFIG_VERSION: u32 = 68;

/// Version that replaced the installer-seeded local speech-to-text model.
const STT_MODEL_CONFIG_VERSION: u32 = 67;

/// Version that records core-era IRC use before IRC left core.
const LEFT_CORE_IRC_CONFIG_VERSION: u32 = 68;

/// Default local speech-to-text engine after the version 67 migration.
pub const DEFAULT_LOCAL_STT_MODEL: &str = "tinyasr";

/// Installer-seeded local speech-to-text engine replaced by version 67.
pub const LEGACY_SEEDED_LOCAL_STT_MODEL: &str = "base";

/// Remove only the installer-seeded Whisper default from a JSON configuration.
///
/// Explicit Whisper choices other than `base`, other engines, malformed
/// sections, and all unrelated keys are left untouched. An emptied `local`
/// mapping is removed as well.
pub fn drop_seeded_whisper(config: &mut serde_json::Map<String, Value>) -> bool {
    let Some(stt) = config.get_mut("stt").and_then(Value::as_object_mut) else {
        return false;
    };
    let Some(local) = stt.get_mut("local").and_then(Value::as_object_mut) else {
        return false;
    };
    if local.get("model").and_then(Value::as_str) != Some(LEGACY_SEEDED_LOCAL_STT_MODEL) {
        return false;
    }
    local.remove("model");
    if local.is_empty() {
        stt.remove("local");
    }
    true
}

/// Apply the version 67 migration and stamp version 67.
///
/// Returns whether anything changed. A configuration already stamped at or
/// past version 67 is left completely untouched, so the seeded Whisper reset
/// never runs again on a config that already passed it. A present stamp the
/// migration cannot read fails closed the same way.
pub fn migrate_config_version_67(config: &mut serde_json::Map<String, Value>) -> bool {
    if config.contains_key("_config_version") {
        let Some(current) = stamped_config_version(config) else {
            return false;
        };
        if current >= STT_MODEL_CONFIG_VERSION {
            return false;
        }
    }
    let changed = drop_seeded_whisper(config);
    let stamp_changed = stamped_config_version(config) != Some(STT_MODEL_CONFIG_VERSION);
    config.insert(
        "_config_version".to_owned(),
        Value::from(STT_MODEL_CONFIG_VERSION),
    );
    changed || stamp_changed
}

/// Apply the v67 -> v68 left-core IRC recording step and stamp version 68.
///
/// A configuration already stamped at or past version 68 is left untouched.
/// A readable older stamp is moved forward after recording core-era IRC use;
/// an unreadable stamp fails closed.
pub fn migrate_config_version_68(
    config: &mut serde_json::Map<String, Value>,
    env_value: impl Fn(&str) -> Option<String>,
) -> bool {
    if config.contains_key("_config_version") {
        let Some(current) = stamped_config_version(config) else {
            return false;
        };
        if current >= LEFT_CORE_IRC_CONFIG_VERSION {
            return false;
        }
    }
    let recorded = record_left_core_irc_used(config, env_value);
    let stamp_changed = stamped_config_version(config) != Some(LEFT_CORE_IRC_CONFIG_VERSION);
    config.insert(
        "_config_version".to_owned(),
        Value::from(LEFT_CORE_IRC_CONFIG_VERSION),
    );
    recorded || stamp_changed
}

/// Apply both pending config migrations in order.
///
/// Version 67 resets only the seeded local speech model; version 68 records
/// core-era IRC use before stamping. Running this on an already-current
/// configuration changes nothing.
pub fn migrate_config_versions(
    config: &mut serde_json::Map<String, Value>,
    env_value: impl Fn(&str) -> Option<String>,
) -> bool {
    let mut changed = migrate_config_version_67(config);
    changed |= migrate_config_version_68(config, env_value);
    changed
}

/// The `_config_version` stamp of `config` as a readable version number.
fn stamped_config_version(config: &serde_json::Map<String, Value>) -> Option<u32> {
    let number = config.get("_config_version")?.as_u64()?;
    u32::try_from(number).ok()
}

/// Whether a JSON scalar counts as a set platform credential.
fn config_credential_set(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::String(text) => !text.trim().is_empty(),
        Value::Number(_) => true,
        _ => false,
    }
}

/// Python-style truthiness for one raw JSON config value.
fn json_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Number(number)) => number.as_f64() != Some(0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
    }
}

/// Read one `platforms.irc` credential field from `extra` or its promoted
/// top-level key, matching the upstream platform config shape.
fn irc_block_credential(block: &serde_json::Map<String, Value>, field: &str) -> bool {
    if let Some(value) = block
        .get("extra")
        .and_then(Value::as_object)
        .and_then(|extra| extra.get(field))
        && config_credential_set(value)
    {
        return true;
    }
    block.get(field).is_some_and(config_credential_set)
}

/// Whether a config list names the `hermes-irc` toolset.
fn json_list_lists_irc(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(|item| item.as_str() == Some("hermes-irc")),
        Value::String(text) if text.trim().starts_with('[') => {
            serde_yaml_ng::from_str::<serde_yaml_ng::Value>(text.trim())
                .ok()
                .and_then(|parsed| {
                    parsed
                        .as_sequence()
                        .map(|items| items.iter().any(|item| item.as_str() == Some("hermes-irc")))
                })
                .unwrap_or(false)
        }
        _ => false,
    }
}

/// Whether the raw config shows core-era IRC use.
fn left_core_irc_in_use(
    config: &serde_json::Map<String, Value>,
    env_value: &impl Fn(&str) -> Option<String>,
) -> bool {
    if let Some(disabled) = config
        .get("plugins")
        .and_then(|plugins| plugins.get("disabled"))
        .and_then(Value::as_array)
        && disabled.iter().any(|entry| {
            entry
                .as_str()
                .is_some_and(|name| matches!(name, "platforms/irc" | "irc-platform"))
        })
    {
        return false;
    }
    let block = config
        .get("platforms")
        .and_then(|platforms| platforms.get("irc"))
        .and_then(Value::as_object);
    let explicit_off = block
        .is_some_and(|block| block.get("enabled").is_some() && !json_truthy(block.get("enabled")));
    if !explicit_off {
        if let Some(block) = block {
            let block_on = match block.get("enabled") {
                Some(enabled) => json_truthy(Some(enabled)),
                None => block.get("token").is_some_and(config_credential_set),
            };
            if block_on {
                return true;
            }
            let server = irc_block_credential(block, "server")
                || env_value("IRC_SERVER").is_some_and(|value| !value.trim().is_empty());
            let channel = irc_block_credential(block, "channel")
                || env_value("IRC_CHANNEL").is_some_and(|value| !value.trim().is_empty());
            if server && channel {
                return true;
            }
        } else {
            let server = env_value("IRC_SERVER").is_some_and(|value| !value.trim().is_empty());
            let channel = env_value("IRC_CHANNEL").is_some_and(|value| !value.trim().is_empty());
            if server && channel {
                return true;
            }
        }
    }
    if let Some(rows) = config.get("platform_toolsets").and_then(Value::as_object) {
        for (name, selection) in rows {
            if name != "irc" && json_list_lists_irc(selection) {
                return true;
            }
        }
    }
    config.get("toolsets").is_some_and(json_list_lists_irc)
}

/// Add `irc` to `_left_core_used` when the raw config or profile environment
/// shows core-era IRC use. Idempotent: returns whether the list changed.
pub fn record_left_core_irc_used(
    config: &mut serde_json::Map<String, Value>,
    env_value: impl Fn(&str) -> Option<String>,
) -> bool {
    let in_use = left_core_irc_in_use(config, &env_value);
    if !in_use {
        return false;
    }
    let entry = config
        .entry("_left_core_used".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    let Some(list) = entry.as_array_mut() else {
        return false;
    };
    if list.iter().any(|entry| entry.as_str() == Some("irc")) {
        return false;
    }
    list.push(Value::String("irc".to_owned()));
    true
}

/// Record IRC use read from `source` into `target`, preserving existing entries.
fn record_left_core_irc_used_from(
    source: &serde_json::Map<String, Value>,
    target: &mut serde_json::Map<String, Value>,
    env_value: impl Fn(&str) -> Option<String>,
) -> bool {
    if !left_core_irc_in_use(source, &env_value) {
        return false;
    }
    let entry = target
        .entry("_left_core_used".to_owned())
        .or_insert_with(|| Value::Array(Vec::new()));
    let Some(list) = entry.as_array_mut() else {
        return false;
    };
    if list.iter().any(|entry| entry.as_str() == Some("irc")) {
        return false;
    }
    list.push(Value::String("irc".to_owned()));
    true
}

/// Apply first-stamp migration behavior without overwriting a fresh edit.
///
/// The seeded value is read from `on_disk`; only `to_write` is changed. A
/// caller-provided `stt.local.model` assignment is preserved. An unversioned
/// legacy home that already configured IRC records `_left_core_used` before
/// the version stamp is written. A configuration that already carries a
/// `_config_version` stamp is left untouched entirely: an unrelated save can
/// stamp an old config before post-update runs, and a first-stamp pass must
/// never reset choices that were made on a stamped configuration or move its
/// version backwards.
pub fn note_first_config_stamp(
    on_disk: &Value,
    to_write: &mut serde_json::Map<String, Value>,
    preserve_keys: &BTreeSet<String>,
) {
    note_first_config_stamp_with_env(on_disk, to_write, preserve_keys, |_| None);
}

/// First-stamp migration with an explicit profile-environment lookup for the
/// v68 left-core IRC record.
pub fn note_first_config_stamp_with_env(
    on_disk: &Value,
    to_write: &mut serde_json::Map<String, Value>,
    preserve_keys: &BTreeSet<String>,
    env_value: impl Fn(&str) -> Option<String>,
) {
    if on_disk.get("_config_version").is_some() {
        return;
    }
    let seeded = on_disk
        .get("stt")
        .and_then(Value::as_object)
        .and_then(|stt| stt.get("local"))
        .and_then(Value::as_object)
        .and_then(|local| local.get("model"))
        .and_then(Value::as_str)
        == Some(LEGACY_SEEDED_LOCAL_STT_MODEL);
    if seeded && !preserve_keys.contains("stt.local.model") {
        let _ = drop_seeded_whisper(to_write);
    }
    if let Some(source) = on_disk.as_object() {
        let _ = record_left_core_irc_used_from(source, to_write, env_value);
    }
    to_write.insert(
        "_config_version".to_owned(),
        Value::from(CURRENT_CONFIG_VERSION),
    );
}

/// Migrate a raw `config.yaml` through all pending config versions.
///
/// The profile `.env` supplies IRC environment keys for the v68 record step.
/// Missing or empty files are left untouched; a changed file is published
/// atomically with owner-only permissions.
///
/// # Errors
///
/// Returns an error when the config cannot be read safely, is not valid YAML,
/// or cannot be rewritten atomically.
pub fn migrate_config_file(path: &Path) -> HermesResult<bool> {
    let home = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let named_profile = home
        .parent()
        .and_then(Path::file_name)
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|parent| parent == crate::profiles::PROFILES_DIR_NAME);
    let env_path = home.join(".env");
    let env_scope = crate::secrets::SecretScope::load(&env_path, !named_profile)?;
    migrate_config_file_with_env(path, |key| {
        env_scope.get(key).map(|value| value.to_string())
    })
}

/// Migrate a raw `config.yaml` with an explicit profile-environment lookup.
///
/// # Errors
///
/// Returns an error when the config cannot be read safely, is not valid YAML,
/// or cannot be rewritten atomically.
pub fn migrate_config_file_with_env(
    path: &Path,
    env_value: impl Fn(&str) -> Option<String>,
) -> HermesResult<bool> {
    let Some(raw) = crate::paths::read_regular_string_bounded(
        path,
        crate::paths::MAX_YAML_FILE_BYTES,
        "config file",
    )?
    else {
        return Ok(false);
    };
    if raw.trim().is_empty() {
        return Ok(false);
    }
    crate::yaml::reject_yaml_aliases(&raw)?;
    let document: Value = serde_yaml_ng::from_str(&raw)?;
    let Some(mut mapping) = document.as_object().cloned() else {
        return Ok(false);
    };
    if !migrate_config_versions(&mut mapping, env_value) {
        return Ok(false);
    }
    let yaml = serde_yaml_ng::to_string(&Value::Object(mapping))?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        crate::paths::ensure_private_dir(parent)?;
    }
    let tmp = path.with_extension(format!("yaml.migrate.{}", uuid::Uuid::new_v4()));
    crate::paths::write_private_new(&tmp, yaml.as_bytes())?;
    let mut guard = crate::paths::TempFileGuard::new(&tmp);
    std::fs::rename(&tmp, path)?;
    crate::paths::sync_parent_directory_best_effort(path);
    guard.disarm();
    Ok(true)
}

/// Version a configuration must reach before an edit can safely be written.
///
/// Mirrors the upstream `_version_before_choice`: the version 60 LSP reset and
/// the version 67 speech-model reset each rewrite the same values a fresh edit
/// could set, so an edit naming one of those keys must wait until the file has
/// passed that step. Every other key returns `0`.
#[must_use]
pub fn version_before_choice(key: &str, value: &str) -> u32 {
    if key == "stt.local.model" && value.trim() == LEGACY_SEEDED_LOCAL_STT_MODEL {
        return STT_MODEL_CONFIG_VERSION;
    }
    if requires_lsp_migration(key, value) {
        60
    } else {
        0
    }
}

/// Whether the version 60 LSP reset rewrites the key a fresh edit would set.
fn requires_lsp_migration(key: &str, value: &str) -> bool {
    if key == "lsp" {
        return true;
    }
    if key == "lsp.enabled" {
        return !coerces_to_false(value);
    }
    if key == "lsp.install_strategy" {
        return !value.trim().eq_ignore_ascii_case("manual");
    }
    false
}

/// Whether a configuration value coerces to a disabled boolean.
fn coerces_to_false(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "false" | "no" | "off" | "0"
    )
}

/// Whether an edit cannot proceed until its configuration reaches `needed`.
#[must_use]
pub fn config_choice_needs_migration(current_version: Option<u32>, needed: u32) -> bool {
    needed > 0 && current_version.is_none_or(|version| version < needed)
}

/// Upper bound on bytes read from either file during a backup comparison.
const MAX_BACKUP_COMPARE_BYTES: u64 = 8 * 1024 * 1024;

/// Compare a configuration with its newest backup without reading unequal files.
///
/// Both paths are opened as regular files without following symbolic links, so
/// symlinks and special files (FIFOs, sockets, device nodes) are refused before
/// any read, and either side larger than the compare cap is rejected instead of
/// read. Metadata length is checked first; only equal-size files have their
/// contents read and compared, avoiding both a timestamp-based comparison cache
/// and unbounded reads of a large, known-different backup. A missing path is
/// simply not equal to anything.
pub fn config_backup_contents_equal(current: &Path, newest_backup: &Path) -> HermesResult<bool> {
    let Some((mut current_file, current_meta)) =
        open_regular_nofollow(current, "configuration file", false)?
    else {
        return Ok(false);
    };
    let Some((mut backup_file, backup_meta)) =
        open_regular_nofollow(newest_backup, "configuration backup", false)?
    else {
        return Ok(false);
    };
    config_backup_contents_equal_with_sizes(current_meta.len(), backup_meta.len(), || {
        Ok((
            read_bounded_backup(&mut current_file, current_meta.len())?,
            read_bounded_backup(&mut backup_file, backup_meta.len())?,
        ))
    })
}

/// Read at most [`MAX_BACKUP_COMPARE_BYTES`] bytes from an opened regular file.
fn read_bounded_backup(file: &mut std::fs::File, size: u64) -> HermesResult<Vec<u8>> {
    use std::io::Read as _;

    if size > MAX_BACKUP_COMPARE_BYTES {
        return Err(HermesError::Validation(
            "backup comparison refused a file larger than the compare cap".to_owned(),
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_BACKUP_COMPARE_BYTES)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn config_backup_contents_equal_with_sizes<F>(
    current_size: u64,
    backup_size: u64,
    read_both: F,
) -> HermesResult<bool>
where
    F: FnOnce() -> HermesResult<(Vec<u8>, Vec<u8>)>,
{
    if current_size != backup_size {
        return Ok(false);
    }
    let (current, backup) = read_both()?;
    Ok(current == backup)
}

/// Result of resolving a provider through the installed runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeProviderResolution {
    /// The runtime can resolve this provider.
    Resolved,
    /// The runtime positively rejected this provider as unknown.
    InvalidProvider,
}

/// Read-only facts used to decide whether a saved provider is certainly gone.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ProviderRemovalFacts {
    /// Whether the configuration file exists.
    pub config_exists: bool,
    /// Whether a required raw configuration read succeeded.
    pub config_readable: bool,
    /// Names and keys of configured custom providers, including disabled entries.
    pub custom_provider_names: BTreeSet<String>,
    /// Result from the runtime provider resolver.
    pub resolution: RuntimeProviderResolution,
    /// Whether a known package can install this provider.
    pub install_hint_available: bool,
    /// Whether a matching provider plugin directory exists.
    pub plugin_directory_present: bool,
    /// Whether any provider plugin failed to load.
    pub plugin_load_failed: bool,
}

impl Default for ProviderRemovalFacts {
    fn default() -> Self {
        Self {
            config_exists: true,
            config_readable: true,
            custom_provider_names: BTreeSet::new(),
            resolution: RuntimeProviderResolution::Resolved,
            install_hint_available: false,
            plugin_directory_present: false,
            plugin_load_failed: false,
        }
    }
}

fn normalized_custom_provider_name(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    normalized
        .strip_prefix("custom:")
        .unwrap_or(normalized.as_str())
        .to_owned()
}

/// Provider names that are never treated as removed.
///
/// The union of the upstream `provider_removed` reserved names (`""`, `auto`,
/// `custom`, `moa`, the llama.cpp-family aliases, the direct-API base-URL
/// spellings, and the Vertex names), every canonical provider id of the Rust
/// port's runtime (`PROVIDER_CANONICAL_IDS`), the curated OpenAI-compatible
/// preset ids and aliases, and the widely used alias spellings a saved
/// configuration may name (Claude, ChatGPT/Codex, Gemini, Grok, Kimi, Qwen,
/// Bedrock, Azure, Copilot, Perplexity, Cerebras, Mistral, and so on). Every
/// doubt resolves to "not removed": a name here can never be dropped.
const NEVER_DROP: &[&str] = &[
    "",
    "aci",
    "actual",
    "actual-computer",
    "actualcomputer",
    "ai-gateway",
    "aigateway",
    "alibaba",
    "alibaba-cloud",
    "aliyun",
    "amazon",
    "amazon-bedrock",
    "anthropic",
    "arcee",
    "arcee-ai",
    "arceeai",
    "auto",
    "aws",
    "aws-bedrock",
    "azure",
    "azure-foundry",
    "bedrock",
    "build-nvidia",
    "cerebras",
    "chatgpt",
    "chatgpt-codex",
    "claude",
    "claude-code",
    "codex",
    "commandcode",
    "compatible",
    "copilot",
    "custom",
    "dashscope",
    "deep-seek",
    "deepinfra",
    "deepseek",
    "default",
    "fireworks",
    "fireworks-ai",
    "fw",
    "gcp-vertex",
    "gemini",
    "glm",
    "gmi",
    "gmi-cloud",
    "gmicloud",
    "go",
    "google",
    "google-vertex",
    "grok",
    "grok-oauth",
    "groq",
    "hf",
    "hugging-face",
    "huggingface",
    "huggingface-hub",
    "kilo",
    "kilo-code",
    "kilo-gateway",
    "kilocode",
    "kimi",
    "kimi-cn",
    "kimi-coding",
    "kimi-coding-cn",
    "llama-cpp",
    "llama.cpp",
    "llama_cpp",
    "llamacpp",
    "lm-studio",
    "lm_studio",
    "lmstudio",
    "local",
    "local_command",
    "mimo",
    "minimax",
    "minimax-china",
    "minimax-cn",
    "minimax-global",
    "minimax-oauth",
    "minimax-portal",
    "minimax_cn",
    "minimax_oauth",
    "mistral",
    "moa",
    "moonshot",
    "moonshot-cn",
    "nebius",
    "nebius-tf",
    "nebius-token-factory",
    "nebius-tokenfactory",
    "nemotron",
    "nim",
    "nous",
    "nous portal",
    "nous-portal",
    "nousresearch",
    "novita",
    "novita-ai",
    "novitaai",
    "nvidia",
    "nvidia-nim",
    "ollama",
    "ollama-cloud",
    "ollama_cloud",
    "openai",
    "openai codex",
    "openai-api",
    "openai-codex",
    "openai_codex",
    "opencode",
    "opencode-go",
    "opencode-go-sub",
    "opencode-zen",
    "openrouter",
    "perplexity",
    "qwen",
    "qwen-oauth",
    "qwen-portal",
    "step",
    "stepfun",
    "stepfun-coding-plan",
    "tencent",
    "tencent-cloud",
    "tencent-lkeap",
    "tencent-tokenhub",
    "tencent-tokenplan",
    "tencentmaas",
    "together",
    "together-ai",
    "token-factory",
    "tokenfactory",
    "tokenhub",
    "tokenplan",
    "upstage",
    "vercel",
    "vercel-ai-gateway",
    "vertex",
    "vertex-ai",
    "vertex_ai",
    "vertexai",
    "vllm",
    "x-ai",
    "x-ai-oauth",
    "x.ai",
    "xai",
    "xai-grok-oauth",
    "xai-oauth",
    "xiaomi",
    "xiaomi-mimo",
    "z-ai",
    "z.ai",
    "zai",
    "zen",
    "zhipu",
];

fn reserved_or_configured_provider(provider: &str, facts: &ProviderRemovalFacts) -> bool {
    let name = normalized_custom_provider_name(provider);
    NEVER_DROP.contains(&name.as_str())
        || facts
            .custom_provider_names
            .iter()
            .any(|configured| normalized_custom_provider_name(configured) == name)
}

/// Whether a saved provider is certain to fail as unknown.
///
/// Missing files, configured but disabled entries, installable providers, and
/// plugin loading uncertainty all return `false`; only a positive runtime
/// `invalid_provider` answer can return `true`. Read failures are surfaced.
pub fn provider_removed(provider: &str, facts: &ProviderRemovalFacts) -> HermesResult<bool> {
    if !facts.config_exists || reserved_or_configured_provider(provider, facts) {
        return Ok(false);
    }
    if !facts.config_readable {
        return Err(HermesError::Storage(
            "cannot determine provider removal without reading the configuration".to_owned(),
        ));
    }
    if facts.resolution == RuntimeProviderResolution::Resolved {
        return Ok(false);
    }
    Ok(!(facts.install_hint_available
        || facts.plugin_directory_present
        || facts.plugin_load_failed))
}

/// Local speech-to-text availability for subscription defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LocalSttAvailability {
    /// Whether a supported local speech engine is installed.
    pub backend_installed: bool,
    /// Whether a custom local transcription command is configured.
    pub custom_command_configured: bool,
    /// Whether the selected local engine can be installed on demand.
    pub installable: bool,
}

impl LocalSttAvailability {
    /// Whether local transcription works without downloading an engine.
    #[must_use]
    pub const fn backend_available(self) -> bool {
        self.backend_installed || self.custom_command_configured
    }

    /// Whether local transcription works now or after an on-demand install.
    #[must_use]
    pub const fn usable(self) -> bool {
        self.backend_available() || self.installable
    }
}

/// Provider selected for an otherwise unset speech-to-text configuration.
#[must_use]
pub const fn automatic_stt_provider(
    managed_available: bool,
    local: LocalSttAvailability,
) -> &'static str {
    if managed_available && !local.usable() {
        "openai"
    } else {
        "local"
    }
}

/// Whether managed speech-to-text may be applied as an implicit default.
#[must_use]
pub const fn managed_stt_default_allowed(
    local: LocalSttAvailability,
    gateway_entitled: bool,
) -> bool {
    !local.usable() && gateway_entitled
}

/// Whether speech-to-text can run without a managed gateway.
#[must_use]
pub const fn stt_has_direct_credentials(
    audio_credentials: bool,
    groq_credentials: bool,
    mistral_credentials: bool,
    local: LocalSttAvailability,
) -> bool {
    audio_credentials || groq_credentials || mistral_credentials || local.usable()
}

/// Display label for local transcription in account feature summaries.
pub const LOCAL_STT_PROVIDER_LABEL: &str = "Local transcription";

/// Direct-provider label used when retaining working local transcription.
#[must_use]
pub const fn direct_stt_label(local: LocalSttAvailability) -> &'static str {
    if local.usable() {
        "the free model on this machine"
    } else {
        "your OpenAI Whisper"
    }
}

/// Root Hermes configuration loaded from `HERMES_CONFIG_PATH` or `<HERMES_HOME>/config.yaml`.
#[derive(Debug, Clone, PartialEq)]
pub struct HermesConfig {
    /// Primary LLM provider identifier (`openai`, `anthropic`, `openrouter`, `nous`, `compatible`).
    pub provider: String,
    /// Default model identifier.
    pub model: String,
    /// Optional completion-token ceiling for primary model requests.
    pub max_tokens: Option<u32>,
    /// Optional reasoning effort for primary model requests.
    pub reasoning_effort: Option<String>,
    /// Optional budget for budget-based extended thinking.
    pub thinking_budget: Option<u32>,
    /// Ordered fallback providers tried after transient primary failures.
    pub fallbacks: Vec<FallbackProviderConfig>,
    /// Optional custom OpenAI-compatible base URL.
    pub base_url: Option<String>,
    /// API wire dialect (`chat_completions`, `responses`, `anthropic_messages`).
    pub api_mode: String,
    /// Maximum agent tool-loop iterations per user turn.
    pub max_iterations: usize,
    /// Optional system personality name (`default`, `concise`, `architect`, etc.).
    pub personality: String,
    /// Maximum context file characters loaded from CWD `AGENTS.md` / `SOUL.md`.
    pub context_file_max_chars: usize,
    /// Save conversation trajectories for evaluation / replay.
    pub save_trajectories: bool,
    /// Display & terminal UI settings.
    pub display: DisplayConfig,
    /// Cron and proactive schedule settings.
    pub cron: CronConfig,
    /// Approval & security settings.
    pub approval: ApprovalConfig,
    /// Transport and download security settings.
    pub security: SecurityConfig,
    /// Real-profile browser identity selection and consent settings.
    pub browser: BrowserConfig,
    /// Terminal execution backend settings.
    pub terminal: TerminalConfig,
    /// Context compression settings.
    pub compression: CompressionConfig,
    /// Native-vision embed and image-replay settings.
    pub vision: VisionConfig,
    /// Delegation routing and rolling fan-out controls.
    pub delegation: DelegationConfig,
    /// Curated persistent memory settings.
    pub memory: MemoryConfig,
    /// HTTP/WebSocket gateway and messaging platform settings.
    pub gateway: GatewayConfig,
    /// Enabled and disabled toolset overrides.
    pub toolsets: ToolsetsConfig,
    /// Privacy controls over gateway account-facing output.
    pub privacy: PrivacyConfig,
    /// Shared group-session recall scope controls.
    pub group_sessions: GroupSessionsConfig,
    /// Upstream `agent:` runtime settings.
    pub agent: AgentSection,
    /// Auxiliary side-LLM route overrides (`compression`, `title`, `session_search`, `curator`).
    pub auxiliary: BTreeMap<String, AuxiliaryRouteConfig>,
    /// Upstream auxiliary scalar and known-list controls preserved outside the
    /// typed route map. The field is skipped as a top-level entry and merged
    /// back under `auxiliary` by the `Serialize` implementation.
    pub auxiliary_controls: BTreeMap<String, serde_json::Value>,
    /// Configured MCP servers keyed by logical server name.
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
    /// Upstream-compatible top-level settings not yet exposed as typed fields.
    ///
    /// These keys round-trip through load/save and remain addressable by dot-path
    /// helpers, so a configuration using a newer upstream section deserializes
    /// without discarding it.
    pub upstream: BTreeMap<String, serde_json::Value>,
}

/// Upper bound on cached default configurations for missing files.
///
/// Every distinct path that is probed while absent would otherwise remain in
/// this process-global map forever. The cap is intentionally small: a process
/// normally reads one active profile plus a handful of explicit overrides.
const MAX_MISSING_FILE_CONFIG_CACHE_ENTRIES: usize = 64;

struct MissingFileConfigCacheEntry {
    last_used: u64,
    config: HermesConfig,
    /// Whether this entry was produced through a `HermesHome` load.
    ///
    /// A plain [`HermesConfig::load`] of an arbitrary missing path must never
    /// make a later `load_for_home` treat a never-initialized home as retired.
    home_bound: bool,
}

/// Bounded least-recently-used cache of defaults for missing configuration files.
#[derive(Default)]
struct MissingFileConfigCache {
    entries: BTreeMap<PathBuf, MissingFileConfigCacheEntry>,
    clock: u64,
}

impl MissingFileConfigCache {
    fn get(&mut self, path: &Path, home_bound: bool) -> Option<&HermesConfig> {
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        let entry = self.entries.get_mut(path)?;
        entry.last_used = tick;
        entry.home_bound |= home_bound;
        Some(&entry.config)
    }

    fn home_bound(&self, path: &Path) -> bool {
        self.entries.get(path).is_some_and(|entry| entry.home_bound)
    }

    fn insert(&mut self, path: PathBuf, config: HermesConfig, home_bound: bool) {
        self.clock = self.clock.saturating_add(1);
        let tick = self.clock;
        if let Some(existing) = self.entries.get_mut(&path) {
            existing.last_used = tick;
            existing.config = config;
            existing.home_bound |= home_bound;
            return;
        }
        if self.entries.len() >= MAX_MISSING_FILE_CONFIG_CACHE_ENTRIES
            && let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(path, _)| path.clone())
        {
            self.entries.remove(&oldest);
        }
        self.entries.insert(
            path,
            MissingFileConfigCacheEntry {
                last_used: tick,
                config,
                home_bound,
            },
        );
    }
}

static MISSING_FILE_CONFIG_CACHE: LazyLock<Mutex<MissingFileConfigCache>> =
    LazyLock::new(|| Mutex::new(MissingFileConfigCache::default()));

fn missing_file_config_cache() -> HermesResult<MutexGuard<'static, MissingFileConfigCache>> {
    MISSING_FILE_CONFIG_CACHE
        .lock()
        .map_err(|_| HermesError::Storage("config default cache mutex poisoned".to_owned()))
}

/// Accepted forms for the top-level `model` key.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ModelSetting {
    /// Flat model identifier.
    Name(String),
    /// Structured model, provider, and endpoint settings.
    Mapping(ModelMapping),
}

/// Structured metadata accepted under a `model:` mapping.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ModelMapping {
    /// Alternative spelling for the model identifier.
    default: Option<String>,
    /// Model identifier.
    model: Option<String>,
    /// Provider identifier, or `auto` to retain the default provider.
    provider: Option<String>,
    /// OpenAI-compatible endpoint.
    base_url: Option<String>,
    /// Optional completion-token ceiling.
    max_tokens: Option<u32>,
    /// Optional reasoning effort.
    reasoning_effort: Option<String>,
    /// Optional budget for budget-based extended thinking.
    thinking_budget: Option<u32>,
    /// Optional native video input capability for this model.
    supports_video: Option<bool>,
    /// Optional native audio input capability for this model.
    supports_audio: Option<bool>,
}

#[derive(Default)]
struct ResolvedModelSetting {
    model: Option<String>,
    provider: Option<String>,
    base_url: Option<String>,
    max_tokens: Option<u32>,
    reasoning_effort: Option<String>,
    thinking_budget: Option<u32>,
    supports_video: Option<bool>,
    supports_audio: Option<bool>,
}

impl ModelMapping {
    /// Normalize the mapping into the flat configuration fields.
    fn resolve(self) -> HermesResult<ResolvedModelSetting> {
        let Self {
            default,
            model,
            provider,
            base_url,
            max_tokens,
            reasoning_effort,
            thinking_budget,
            supports_video,
            supports_audio,
        } = self;
        let model = match (default, model) {
            (Some(default), Some(model)) if default != model => {
                return Err(HermesError::Config(
                    "model.default and model.model specify conflicting model identifiers"
                        .to_owned(),
                ));
            }
            (Some(default), _) => Some(default),
            (None, Some(model)) => Some(model),
            (None, None) => None,
        };
        let provider = provider.filter(|provider| !provider.trim().eq_ignore_ascii_case("auto"));
        Ok(ResolvedModelSetting {
            model,
            provider,
            base_url,
            max_tokens,
            reasoning_effort,
            thinking_budget,
            supports_video,
            supports_audio,
        })
    }
}

/// Deserialization-only shape that records which flat fields were present.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct HermesConfigSeed {
    provider: Option<String>,
    model: Option<ModelSetting>,
    max_tokens: Option<u32>,
    reasoning_effort: Option<String>,
    thinking_budget: Option<u32>,
    fallbacks: Option<Vec<FallbackProviderConfig>>,
    base_url: Option<String>,
    api_mode: Option<String>,
    max_iterations: Option<usize>,
    personality: Option<String>,
    context_file_max_chars: Option<usize>,
    save_trajectories: Option<bool>,
    display: Option<DisplayConfig>,
    cron: Option<CronConfig>,
    #[serde(alias = "approvals")]
    approval: Option<ApprovalConfig>,
    security: Option<SecurityConfig>,
    browser: Option<BrowserConfig>,
    terminal: Option<TerminalConfig>,
    compression: Option<CompressionConfig>,
    vision: Option<VisionConfig>,
    delegation: Option<DelegationConfig>,
    memory: Option<MemoryConfig>,
    gateway: Option<GatewayConfig>,
    toolsets: Option<ToolsetsConfig>,
    privacy: Option<PrivacyConfig>,
    group_sessions: Option<GroupSessionsConfig>,
    agent: Option<AgentSection>,
    #[serde(default)]
    auxiliary: Option<BTreeMap<String, serde_yaml_ng::Value>>,
    mcp_servers: Option<BTreeMap<String, McpServerConfig>>,
    #[serde(default, flatten)]
    upstream: BTreeMap<String, serde_json::Value>,
}

/// Top-level keys consumed by [`HermesConfig`] deserialization.
const TOP_LEVEL_CONFIG_KEYS: &[&str] = &[
    "agent",
    "api_mode",
    "approval",
    "approvals",
    "auxiliary",
    "base_url",
    "browser",
    "compression",
    "context_file_max_chars",
    "cron",
    "delegation",
    "display",
    "fallbacks",
    "gateway",
    "group_sessions",
    "max_iterations",
    "max_tokens",
    "mcp_servers",
    "memory",
    "model",
    "personality",
    "privacy",
    "provider",
    "reasoning_effort",
    "save_trajectories",
    "security",
    "terminal",
    "thinking_budget",
    "toolsets",
    "vision",
];

/// Newline-delimited canonical upstream configuration key paths.
const UPSTREAM_CONFIG_KEY_PATHS: &str = include_str!("upstream_config_keys.txt");

/// Sorted, deduplicated dotted key paths declared by the upstream default schema.
///
/// The registry includes both container and leaf paths so callers can
/// distinguish an unknown key from an omitted child of a known section.
pub static UPSTREAM_CONFIG_KEYS: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let mut keys: Vec<&'static str> = UPSTREAM_CONFIG_KEY_PATHS
        .lines()
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
});

/// Classification for one mapping path discovered in a configuration document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfigKeyClassification {
    /// Dotted YAML mapping path.
    pub key: String,
    /// Whether the path is declared by the upstream default schema.
    pub known: bool,
}

/// Return whether `key` is exactly declared by the upstream default schema.
#[must_use]
pub fn is_known_upstream_config_key(key: &str) -> bool {
    UPSTREAM_CONFIG_KEYS.binary_search(&key).is_ok()
}

/// Return whether the registry declares at least one child below `path`.
fn is_upstream_config_container(path: &str) -> bool {
    let mut prefix = String::with_capacity(path.len() + 1);
    prefix.push_str(path);
    prefix.push('.');
    let start = UPSTREAM_CONFIG_KEYS.partition_point(|known| *known < prefix.as_str());
    UPSTREAM_CONFIG_KEYS
        .get(start)
        .is_some_and(|known| known.starts_with(prefix.as_str()))
}

/// Maximum mapping nesting depth accepted by the key-path classifier.
const MAX_CONFIG_KEY_DEPTH: usize = 16;

/// Maximum number of distinct mapping paths accepted by the key-path classifier.
const MAX_CLASSIFIED_KEY_PATHS: usize = 4096;

fn collect_config_key_paths(
    value: &serde_yaml_ng::Value,
    parent: &str,
    depth: usize,
    tainted: bool,
    paths: &mut BTreeMap<String, bool>,
) -> HermesResult<()> {
    if depth >= MAX_CONFIG_KEY_DEPTH {
        return Err(HermesError::Security(format!(
            "config YAML mapping nesting exceeds the {MAX_CONFIG_KEY_DEPTH}-level limit"
        )));
    }
    let serde_yaml_ng::Value::Mapping(mapping) = value else {
        return Ok(());
    };
    for (raw_key, child) in mapping {
        if paths.len() >= MAX_CLASSIFIED_KEY_PATHS {
            return Err(HermesError::Security(format!(
                "config YAML exceeds the {MAX_CLASSIFIED_KEY_PATHS}-path classification limit"
            )));
        }
        let Some(key) = raw_key.as_str() else {
            return Err(HermesError::Config(
                "config mapping keys must be strings".to_owned(),
            ));
        };
        let path = if parent.is_empty() {
            key.to_owned()
        } else {
            format!("{parent}.{key}")
        };
        let literal_key = !key.is_empty() && !key.contains('.');
        let known = !tainted && literal_key && is_known_upstream_config_key(&path);
        paths
            .entry(path.clone())
            .and_modify(|existing| *existing &= known)
            .or_insert(known);
        if matches!(child, serde_yaml_ng::Value::Mapping(_))
            && (!known || is_upstream_config_container(&path))
        {
            collect_config_key_paths(child, &path, depth + 1, tainted || !literal_key, paths)?;
        }
    }
    Ok(())
}

/// Parse a YAML configuration document and classify its declared mapping paths.
///
/// The walk is deterministic: unknown sections are walked fully, known
/// containers are descended into, and known leaf mappings (for example open
/// provider maps) are not treated as schema containers. The result is sorted
/// by key path.
pub fn parse_and_classify_config_keys(raw: &str) -> HermesResult<Vec<ConfigKeyClassification>> {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "config YAML exceeds the {max_bytes}-byte limit"
        )));
    }
    crate::yaml::reject_yaml_aliases(raw)?;
    if is_comment_only_yaml(raw) {
        return Ok(Vec::new());
    }
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw)?;
    if matches!(&value, serde_yaml_ng::Value::Null) {
        return Ok(Vec::new());
    }
    if !matches!(&value, serde_yaml_ng::Value::Mapping(_)) {
        return Err(HermesError::Config(
            "config root must be a YAML mapping".to_owned(),
        ));
    }
    let mut paths = BTreeMap::new();
    collect_config_key_paths(&value, "", 0, false, &mut paths)?;
    Ok(paths
        .into_iter()
        .map(|(key, known)| ConfigKeyClassification { key, known })
        .collect())
}

/// Resolve either flat or structured `model` syntax into flat field values.
fn resolve_model_setting(setting: Option<ModelSetting>) -> HermesResult<ResolvedModelSetting> {
    match setting {
        Some(ModelSetting::Name(model)) => Ok(ResolvedModelSetting {
            model: Some(model),
            ..ResolvedModelSetting::default()
        }),
        Some(ModelSetting::Mapping(mapping)) => mapping.resolve(),
        None => Ok(ResolvedModelSetting::default()),
    }
}

/// Reject a structured `model` value that conflicts with its flat counterpart.
fn merge_model_setting<T: PartialEq>(
    name: &str,
    top_level: Option<T>,
    mapped: Option<T>,
) -> HermesResult<Option<T>> {
    match (top_level, mapped) {
        (Some(top_level), Some(mapped)) if top_level != mapped => Err(HermesError::Config(
            format!("'{name}' and 'model.{name}' specify conflicting values"),
        )),
        (Some(top_level), _) => Ok(Some(top_level)),
        (None, mapped) => Ok(mapped),
    }
}

/// Return sorted top-level YAML mapping keys that this build does not consume.
///
/// Empty and comment-only documents return an empty list. The input is subject
/// to the same byte-size guard and alias pre-scan used by
/// [`HermesConfig::load`] before it is parsed as YAML.
pub fn ignored_top_level_keys(raw: &str) -> HermesResult<Vec<String>> {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "config YAML exceeds the {max_bytes}-byte limit"
        )));
    }
    crate::yaml::reject_yaml_aliases(raw)?;
    if is_comment_only_yaml(raw) {
        return Ok(Vec::new());
    }
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw)?;
    if matches!(&value, serde_yaml_ng::Value::Null) {
        return Ok(Vec::new());
    }
    let serde_yaml_ng::Value::Mapping(mapping) = value else {
        return Err(HermesError::Config(
            "config root must be a YAML mapping".to_owned(),
        ));
    };
    let mut ignored = BTreeSet::new();
    for (key, _) in mapping {
        if let Some(key) = key.as_str()
            && !TOP_LEVEL_CONFIG_KEYS.contains(&key)
        {
            ignored.insert(key.to_owned());
        }
    }
    Ok(ignored.into_iter().collect())
}

impl Default for HermesConfig {
    fn default() -> Self {
        Self {
            provider: "openai".to_owned(),
            model: "gpt-4o".to_owned(),
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget: None,
            fallbacks: Vec::new(),
            base_url: None,
            api_mode: "chat_completions".to_owned(),
            max_iterations: 64,
            personality: "default".to_owned(),
            context_file_max_chars: 32_000,
            save_trajectories: false,
            display: DisplayConfig::default(),
            cron: CronConfig::default(),
            approval: ApprovalConfig::default(),
            security: SecurityConfig::default(),
            browser: BrowserConfig::default(),
            terminal: TerminalConfig::default(),
            compression: CompressionConfig::default(),
            vision: VisionConfig::default(),
            delegation: DelegationConfig::default(),
            memory: MemoryConfig::default(),
            gateway: GatewayConfig::default(),
            toolsets: ToolsetsConfig::default(),
            privacy: PrivacyConfig::default(),
            group_sessions: GroupSessionsConfig::default(),
            agent: AgentSection::default(),
            auxiliary: BTreeMap::new(),
            auxiliary_controls: BTreeMap::new(),
            mcp_servers: BTreeMap::new(),
            upstream: BTreeMap::new(),
        }
    }
}

impl Serialize for HermesConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut mapping = serializer.serialize_map(None)?;
        mapping.serialize_entry("provider", &self.provider)?;
        mapping.serialize_entry("model", &self.model)?;
        if let Some(max_tokens) = self.max_tokens {
            mapping.serialize_entry("max_tokens", &max_tokens)?;
        }
        if let Some(reasoning_effort) = self.reasoning_effort.as_ref() {
            mapping.serialize_entry("reasoning_effort", reasoning_effort)?;
        }
        if let Some(thinking_budget) = self.thinking_budget {
            mapping.serialize_entry("thinking_budget", &thinking_budget)?;
        }
        if !self.fallbacks.is_empty() {
            mapping.serialize_entry("fallbacks", &self.fallbacks)?;
        }
        if let Some(base_url) = self.base_url.as_ref() {
            mapping.serialize_entry("base_url", base_url)?;
        }
        mapping.serialize_entry("api_mode", &self.api_mode)?;
        mapping.serialize_entry("max_iterations", &self.max_iterations)?;
        mapping.serialize_entry("personality", &self.personality)?;
        mapping.serialize_entry("context_file_max_chars", &self.context_file_max_chars)?;
        mapping.serialize_entry("save_trajectories", &self.save_trajectories)?;
        mapping.serialize_entry("display", &self.display)?;
        mapping.serialize_entry("cron", &self.cron)?;
        mapping.serialize_entry("approval", &self.approval)?;
        mapping.serialize_entry("security", &self.security)?;
        mapping.serialize_entry("browser", &self.browser)?;
        mapping.serialize_entry("terminal", &self.terminal)?;
        mapping.serialize_entry("compression", &self.compression)?;
        mapping.serialize_entry("vision", &self.vision)?;
        if self.delegation != DelegationConfig::default() {
            mapping.serialize_entry("delegation", &self.delegation)?;
        }
        mapping.serialize_entry("memory", &self.memory)?;
        mapping.serialize_entry("gateway", &self.gateway)?;
        mapping.serialize_entry("toolsets", &self.toolsets)?;
        mapping.serialize_entry("privacy", &self.privacy)?;
        mapping.serialize_entry("group_sessions", &self.group_sessions)?;
        if !self.agent.is_empty() {
            mapping.serialize_entry("agent", &self.agent)?;
        }
        mapping.serialize_entry(
            "auxiliary",
            &AuxiliarySection {
                routes: &self.auxiliary,
                controls: &self.auxiliary_controls,
            },
        )?;
        mapping.serialize_entry("mcp_servers", &self.mcp_servers)?;
        for (key, value) in &self.upstream {
            mapping.serialize_entry(key, value)?;
        }
        mapping.end()
    }
}

/// Serialized `auxiliary` mapping with typed routes taking precedence over
/// retained scalar and list controls.
struct AuxiliarySection<'a> {
    routes: &'a BTreeMap<String, AuxiliaryRouteConfig>,
    controls: &'a BTreeMap<String, serde_json::Value>,
}

impl Serialize for AuxiliarySection<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let names = self
            .routes
            .keys()
            .map(String::as_str)
            .chain(self.controls.keys().map(String::as_str))
            .collect::<BTreeSet<_>>();
        let mut mapping = serializer.serialize_map(Some(names.len()))?;
        for name in names {
            if let Some(route) = self.routes.get(name) {
                mapping.serialize_entry(name, route)?;
            } else if let Some(control) = self.controls.get(name) {
                mapping.serialize_entry(name, control)?;
            }
        }
        mapping.end()
    }
}

/// Serde default helper for security-hardened boolean options.
const fn default_true() -> bool {
    true
}

/// Security controls for externally retrieved artifacts and provider endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    /// Redact secrets in displayed output. Missing-file defaults enable this
    /// policy on every read, including reads served from the default cache.
    #[serde(default = "default_true")]
    pub redact_secrets: bool,
    /// Require HTTPS for remote downloads, while retaining HTTP loopback access
    /// for local mirrors and test infrastructure. Enabled by default; set to
    /// `false` only when explicitly opting into plaintext internal mirrors.
    #[serde(default = "default_true")]
    pub require_https_downloads: bool,
    /// Explicitly permit private/internal provider endpoints, for example a
    /// cluster-internal HTTPS LLM router reachable at
    /// `https://router.svc.cluster.local:443/v1`.
    ///
    /// Defaults to `false`, preserving strict public-IP SSRF protection for
    /// configured provider `base_url` values. Setting this to `true` relaxes
    /// only the private-address check for loopback overrides and for hosts
    /// that also appear in [`SecurityConfig::allowed_private_provider_hosts`]:
    /// cloud metadata and link-local addresses (`169.254.0.0/16`,
    /// `fe80::/10`, `fd00:ec2::254`, `100.100.100.200`,
    /// `metadata.google.internal`, RFC 8215 local-use NAT64
    /// `64:ff9b:1::/48`) remain unconditionally blocked by `SsrfPolicy` /
    /// `validate_provider_base_url`. Built-in loopback preset defaults (such
    /// as the `local` provider) keep working without this opt-in, while every
    /// other private, internal, or explicitly overridden loopback endpoint
    /// requires it. This opt-in applies exclusively to provider endpoints;
    /// web, browser, and other tool outbound policies remain fail-closed.
    #[serde(default)]
    pub allow_private_urls: bool,
    /// Exact provider endpoint hosts admitted as private/internal destinations
    /// when [`SecurityConfig::allow_private_urls`] is also enabled.
    ///
    /// Entries are trimmed, ASCII-lowercased, stripped of one optional trailing
    /// dot, and canonicalized when they are IPv4 or IPv6 literals before exact
    /// host comparison. Empty entries, control or whitespace characters,
    /// wildcards (`*`), schemes, paths, ports, userinfo, malformed hostnames
    /// (including labels with leading or trailing hyphens), and
    /// metadata/link-local literals are rejected fail-closed. Built-in
    /// loopback presets (`localhost`, `127.0.0.1`, `::1`) continue to work
    /// without being listed.
    #[serde(default)]
    pub allowed_private_provider_hosts: Vec<String>,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            redact_secrets: true,
            require_https_downloads: true,
            allow_private_urls: false,
            allowed_private_provider_hosts: Vec::new(),
        }
    }
}

impl SecurityConfig {
    /// Normalize and validate every `allowed_private_provider_hosts` entry.
    ///
    /// Each entry is trimmed, ASCII-lowercased, stripped of one optional
    /// trailing dot, and canonicalized when it is an IPv4 or IPv6 literal.
    /// Duplicates are dropped while preserving declaration order. Malformed
    /// hostnames and syntax return [`HermesError::Config`]; metadata and
    /// link-local IPv4/IPv6 literals return [`HermesError::Security`] because
    /// they can never be allowlisted.
    pub fn normalized_allowed_private_provider_hosts(&self) -> HermesResult<Vec<String>> {
        normalize_allowed_private_provider_hosts(&self.allowed_private_provider_hosts)
    }
}

/// Normalize and validate one `security.allowed_private_provider_hosts` entry.
///
/// Returns the canonical host form used for exact matching against provider URL
/// hosts: trimmed, ASCII-lowercased, without one optional trailing dot, and
/// without brackets for IPv6 literals. Empty entries, control or whitespace
/// characters, wildcards, schemes, paths, ports, userinfo, malformed hostnames,
/// and unconditionally blocked metadata or link-local literals fail closed.
pub fn normalize_allowed_private_provider_host(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Config(
            "security.allowed_private_provider_hosts entries must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(|character| {
        character.is_control()
            || character.is_whitespace()
            || matches!(character, '*' | '/' | '\\' | '@' | '?' | '#' | '%')
    }) {
        return Err(HermesError::Config(format!(
            "security.allowed_private_provider_hosts entry '{trimmed}' contains forbidden characters"
        )));
    }
    let (candidate, bracketed) = if let Some(inner) = trimmed
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
    {
        (inner, true)
    } else {
        if trimmed.contains(['[', ']']) {
            return Err(HermesError::Config(format!(
                "security.allowed_private_provider_hosts entry '{trimmed}' is not a valid hostname or IPv6 literal"
            )));
        }
        (trimmed, false)
    };
    if candidate.is_empty() {
        return Err(HermesError::Config(format!(
            "security.allowed_private_provider_hosts entry '{trimmed}' is not a valid hostname"
        )));
    }
    if bracketed || candidate.contains(':') {
        let address: Ipv6Addr = candidate.parse().map_err(|_| {
            HermesError::Config(format!(
                "security.allowed_private_provider_hosts entry '{trimmed}' is not a valid hostname or IPv6 literal"
            ))
        })?;
        if is_forbidden_metadata_or_link_local_v6(address) {
            return Err(HermesError::Security(format!(
                "security.allowed_private_provider_hosts entry '{trimmed}' names a blocked link-local, metadata, or special-use address"
            )));
        }
        return Ok(address.to_string());
    }
    let host = candidate.strip_suffix('.').unwrap_or(candidate);
    if host.is_empty() || host.len() > 253 {
        return Err(HermesError::Config(format!(
            "security.allowed_private_provider_hosts entry '{trimmed}' has an invalid hostname length"
        )));
    }
    if host
        .bytes()
        .all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        let address: Ipv4Addr = host.parse().map_err(|_| {
            HermesError::Config(format!(
                "security.allowed_private_provider_hosts entry '{trimmed}' is not a valid IPv4 literal or hostname"
            ))
        })?;
        if is_forbidden_metadata_or_link_local_v4(address) {
            return Err(HermesError::Security(format!(
                "security.allowed_private_provider_hosts entry '{trimmed}' names a blocked link-local, metadata, or special-use address"
            )));
        }
        return Ok(address.to_string());
    }
    let normalized = host.to_ascii_lowercase();
    if normalized.split('.').any(|label| {
        label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
            })
    }) {
        return Err(HermesError::Config(format!(
            "security.allowed_private_provider_hosts entry '{trimmed}' must contain 1-63 byte labels of [a-z0-9_-] that start and end with an alphanumeric"
        )));
    }
    if is_forbidden_metadata_hostname(&normalized) {
        return Err(HermesError::Security(format!(
            "security.allowed_private_provider_hosts entry '{trimmed}' names a blocked metadata host"
        )));
    }
    Ok(normalized)
}

/// Normalize and deduplicate every `security.allowed_private_provider_hosts` entry.
pub fn normalize_allowed_private_provider_hosts(hosts: &[String]) -> HermesResult<Vec<String>> {
    let mut normalized = Vec::with_capacity(hosts.len());
    let mut seen = BTreeSet::new();
    for raw in hosts {
        let host = normalize_allowed_private_provider_host(raw)?;
        if seen.insert(host.clone()) {
            normalized.push(host);
        }
    }
    Ok(normalized)
}

fn is_forbidden_metadata_hostname(hostname: &str) -> bool {
    const BLOCKED: &[&str] = &[
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data.ec2.internal",
    ];
    BLOCKED.iter().any(|blocked| {
        hostname == *blocked
            || hostname
                .strip_suffix(blocked)
                .is_some_and(|prefix| prefix.ends_with('.'))
    })
}

fn is_forbidden_metadata_or_link_local_v4(address: Ipv4Addr) -> bool {
    address.is_link_local()
        || address.octets()[0] == 0
        || address.is_broadcast()
        || address.is_multicast()
        || address == Ipv4Addr::new(100, 100, 100, 200)
}

fn is_forbidden_metadata_or_link_local_v6(address: Ipv6Addr) -> bool {
    if address.is_unicast_link_local()
        || address.is_unspecified()
        || address.is_multicast()
        || address == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)
    {
        return true;
    }
    if let Some(mapped) = address.to_ipv4_mapped() {
        return is_forbidden_metadata_or_link_local_v4(mapped);
    }
    let segments = address.segments();
    // RFC 8215 NAT64 local-use prefix (64:ff9b:1::/48): the locally
    // administered translation table can map to metadata or link-local IPv4
    // destinations, so the entire prefix is unconditionally blocked rather
    // than decoded for an embedded IPv4 address.
    if segments[0] == 0x0064 && segments[1] == 0xff9b && segments[2] == 0x0001 {
        return true;
    }
    let embedded = match segments {
        [0, 0, 0, 0, 0xffff, 0, hi, lo] | [0x0064, 0xff9b, 0, 0, 0, 0, hi, lo] => {
            Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
        }
        [0, 0, 0, 0, 0, 0, hi, lo] if (hi, lo) != (0, 0) && (hi, lo) != (0, 1) => {
            Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
        }
        _ => None,
    };
    embedded.is_some_and(is_forbidden_metadata_or_link_local_v4)
}

/// UI, theme, and localization configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DisplayConfig {
    /// Active terminal UI theme.
    pub theme: ThemeName,
    /// BCP-47 language code with an optional locale encoding suffix.
    pub language: String,
    /// Stream assistant tokens live as they arrive.
    pub streaming: bool,
    /// Render collapsible reasoning/thinking blocks.
    pub show_thinking: bool,
    /// Show token & cost telemetry in the status rail.
    pub show_usage: bool,
    /// Background process completion notification level (`off`, `summary`, `verbose`).
    pub background_process_notifications: String,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            theme: ThemeName::Dark,
            language: "en".to_owned(),
            streaming: true,
            show_thinking: true,
            show_usage: true,
            background_process_notifications: "summary".to_owned(),
        }
    }
}

/// Cron and proactive schedule settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CronConfig {
    /// Let Hermes propose jobs and add suggestions on its own.
    ///
    /// Defaults to on. An unreadable value is treated as off, matching the
    /// suggestion store's fail-closed policy; structure remains round-trippable
    /// through [`CronConfig::upstream`].
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_cron_proactive"
    )]
    pub proactive: bool,
    /// Re-run a recurring job automatically when its model was unreachable.
    ///
    /// A scheduled run that fails with a transient provider outage (a 5xx
    /// server error, an overload, or a timeout) or a transient network failure,
    /// before a single model call completed, is re-run after 5, 15, and 30
    /// minutes instead of waiting a whole schedule period.
    ///
    /// Defaults to on. Only a literal `false` disables it, matching the
    /// upstream read `cron_cfg.get("retry_unreachable") is not False`: an
    /// absent value and any value that is not the boolean `false` keep the
    /// reliability default.
    #[serde(deserialize_with = "deserialize_cron_retry_unreachable")]
    pub retry_unreachable: bool,
    /// Upstream `cron.*` settings not yet exposed as typed fields.
    #[serde(flatten)]
    pub upstream: BTreeMap<String, serde_json::Value>,
}

impl Default for CronConfig {
    fn default() -> Self {
        Self {
            proactive: true,
            retry_unreachable: true,
            upstream: BTreeMap::new(),
        }
    }
}

fn deserialize_cron_proactive<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value {
        serde_json::Value::Bool(value) => value,
        serde_json::Value::String(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "true" | "on" | "yes" | "1"
        ),
        serde_json::Value::Number(value) => value.as_i64() == Some(1) || value.as_u64() == Some(1),
        serde_json::Value::Null => true,
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => false,
    })
}

/// `cron.retry_unreachable` stays on for every value except the boolean `false`.
fn deserialize_cron_retry_unreachable<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(!matches!(
        serde_json::Value::deserialize(deserializer)?,
        serde_json::Value::Bool(false)
    ))
}

/// Approval gate configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ApprovalConfig {
    /// Active approval mode.
    pub mode: ApprovalMode,
    /// Additional regex patterns always allowed without prompt.
    pub allow_patterns: Vec<String>,
    /// Additional regex patterns always denied (fail-closed).
    ///
    /// Upstream configs spell this list `deny`.
    #[serde(alias = "deny")]
    pub deny_patterns: Vec<String>,
    /// Keep the permanent `Always` option on shared-chat approvals.
    ///
    /// When false, only a chat the transport positively identified as
    /// one-to-one keeps the permanent option; shared and unidentified chat
    /// kinds offer at most a session-scoped grant. Defaults to true.
    #[serde(default = "default_true")]
    pub shared_chat_always: bool,
    /// Transport actor identifiers allowed to answer shared-chat approvals.
    ///
    /// The wildcard `*` admits every otherwise-authorized chat member. An
    /// explicitly empty list refuses every shared-chat actor. Entries are
    /// trimmed, empty entries are discarded, and duplicates are removed.
    #[serde(
        default = "default_approval_approvers",
        deserialize_with = "deserialize_approval_approvers"
    )]
    pub approvers: Vec<String>,
    /// Retain the upstream `approvers_only` hint that only `approvers` may
    /// answer a shared-chat approval.
    ///
    /// The `approvers` list is authoritative at evaluation time; the hint is
    /// preserved so an upstream document round-trips without dropping it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub approvers_only: bool,
    /// Upstream `approvals.cron_mode` policy retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cron_mode: Option<String>,
    /// Upstream `approvals.denial_breaker_threshold` retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denial_breaker_threshold: Option<u32>,
    /// Upstream `approvals.destructive_slash_confirm` retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructive_slash_confirm: Option<bool>,
    /// Upstream `approvals.discord_prompt_timeout` in seconds, retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discord_prompt_timeout: Option<u64>,
    /// Upstream `approvals.mcp_reload_confirm` retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcp_reload_confirm: Option<bool>,
    /// Upstream `approvals.single_query_mode` policy retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_query_mode: Option<String>,
    /// Upstream `approvals.smart_policy` name retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smart_policy: Option<String>,
    /// Upstream `approvals.timeout` in seconds, retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<u64>,
    /// Upstream `approvals.unattended_mode` policy retained verbatim.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unattended_mode: Option<String>,
    /// Ordered per-tool policy keyed by exact tool name or fnmatch glob.
    ///
    /// Declaration order is preserved so overlapping globs resolve
    /// deterministically; exact keys are matched before globs.
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_approval_tools",
        serialize_with = "serialize_approval_tools"
    )]
    pub tools: Vec<(String, ToolVerb)>,
}

fn default_approval_approvers() -> Vec<String> {
    vec!["*".to_owned()]
}

fn deserialize_approval_approvers<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let configured = Vec::<String>::deserialize(deserializer)?;
    let mut seen = BTreeSet::new();
    let mut approvers = Vec::new();
    for entry in configured {
        let entry = entry.trim();
        if !entry.is_empty() && seen.insert(entry.to_owned()) {
            approvers.push(entry.to_owned());
        }
    }
    Ok(approvers)
}

fn deserialize_approval_tools<'de, D>(deserializer: D) -> Result<Vec<(String, ToolVerb)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(ApprovalToolsVisitor)
}

/// A policy string that refuses numeric, boolean, null, or structured input.
struct PolicyString(String);

impl<'de> Deserialize<'de> for PolicyString {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct PolicyStringVisitor;

        impl Visitor<'_> for PolicyStringVisitor {
            type Value = PolicyString;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(PolicyString(value.to_owned()))
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                Ok(PolicyString(value))
            }
        }

        deserializer.deserialize_any(PolicyStringVisitor)
    }
}

struct ApprovalToolsVisitor;

impl<'de> Visitor<'de> for ApprovalToolsVisitor {
    type Value = Vec<(String, ToolVerb)>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a mapping of tool name or glob to allow/ask/deny")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Vec::new())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(Vec::new())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut tools = Vec::new();
        let mut seen = BTreeSet::new();
        while let Some(raw_key) = map.next_key::<PolicyString>()? {
            let key = raw_key.0.trim().to_lowercase();
            if key.is_empty() {
                return Err(A::Error::custom(
                    "approvals.tools keys must be non-blank tool names or globs",
                ));
            }
            if !seen.insert(key.clone()) {
                return Err(A::Error::custom(format!(
                    "duplicate approvals.tools entry '{key}'"
                )));
            }
            let raw_verb = map.next_value::<PolicyString>()?;
            let verb = match raw_verb.0.trim().to_lowercase().as_str() {
                "allow" => ToolVerb::Allow,
                "ask" => ToolVerb::Ask,
                "deny" => ToolVerb::Deny,
                _ => {
                    return Err(A::Error::custom(format!(
                        "approvals.tools['{key}'] must be one of allow, ask, deny"
                    )));
                }
            };
            tools.push((key, verb));
        }
        Ok(tools)
    }
}

fn serialize_approval_tools<S>(
    tools: &[(String, ToolVerb)],
    serializer: S,
) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let mut mapping = serializer.serialize_map(Some(tools.len()))?;
    for (key, verb) in tools {
        mapping.serialize_entry(key, verb)?;
    }
    mapping.end()
}

/// Parse and validate an `approval.tools` dot-path assignment while preserving
/// the mapping's declaration order.
fn parse_approval_tools_assignment(raw_value: &str) -> HermesResult<Vec<(String, ToolVerb)>> {
    #[derive(Deserialize)]
    struct ApprovalToolsMapping(
        #[serde(deserialize_with = "deserialize_approval_tools")] Vec<(String, ToolVerb)>,
    );

    crate::yaml::reject_yaml_aliases(raw_value)?;
    let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw_value).map_err(|error| {
        HermesError::Config(format!("invalid value for 'approval.tools': {error}"))
    })?;
    if !matches!(document, serde_yaml_ng::Value::Mapping(_)) {
        return Err(HermesError::Config(
            "invalid value for 'approval.tools': expected a mapping of tool name or glob to allow/ask/deny"
                .to_owned(),
        ));
    }
    let mapping: ApprovalToolsMapping = serde_yaml_ng::from_str(raw_value).map_err(|error| {
        HermesError::Config(format!("invalid value for 'approval.tools': {error}"))
    })?;
    Ok(mapping.0)
}

/// Parse and validate one `approval.tools.<name>` dot-path verb assignment.
fn parse_tool_verb_assignment(raw_value: &str, key: &str) -> HermesResult<ToolVerb> {
    crate::yaml::reject_yaml_aliases(raw_value)?;
    let raw: PolicyString = serde_yaml_ng::from_str(raw_value)
        .map_err(|error| HermesError::Config(format!("invalid value for '{key}': {error}")))?;
    match raw.0.trim().to_lowercase().as_str() {
        "allow" => Ok(ToolVerb::Allow),
        "ask" => Ok(ToolVerb::Ask),
        "deny" => Ok(ToolVerb::Deny),
        _ => Err(HermesError::Config(format!(
            "approvals.tools['{key}'] must be one of allow, ask, deny"
        ))),
    }
}

impl Default for ApprovalConfig {
    fn default() -> Self {
        Self {
            mode: ApprovalMode::Smart,
            allow_patterns: Vec::new(),
            deny_patterns: Vec::new(),
            shared_chat_always: true,
            approvers: default_approval_approvers(),
            approvers_only: false,
            cron_mode: None,
            denial_breaker_threshold: None,
            destructive_slash_confirm: None,
            discord_prompt_timeout: None,
            mcp_reload_confirm: None,
            single_query_mode: None,
            smart_policy: None,
            timeout: None,
            unattended_mode: None,
            tools: Vec::new(),
        }
    }
}

/// Maximum permitted value for `terminal.max_output_bytes` (16 MiB).
pub const MAX_TERMINAL_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of `group_sessions.recall_operators` entries.
pub const MAX_RECALL_OPERATORS: usize = 256;

/// Maximum UTF-8 byte length of one `group_sessions.recall_operators` entry.
pub const MAX_RECALL_OPERATOR_BYTES: usize = 256;

/// Terminal backend configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerminalConfig {
    /// Execution backend.
    pub backend: TerminalBackendKind,
    /// Default command timeout in seconds.
    pub timeout_secs: u64,
    /// Maximum stdout+stderr bytes captured per command.
    pub max_output_bytes: usize,
    /// Optional Docker image for `TerminalBackendKind::Docker`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_image: Option<String>,
    /// Optional SSH destination (`user@host`) for `TerminalBackendKind::Ssh`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh_target: Option<String>,
    /// Optional Kubernetes namespace for `TerminalBackendKind::Kubernetes`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k8s_namespace: Option<String>,
}

impl Default for TerminalConfig {
    fn default() -> Self {
        Self {
            backend: TerminalBackendKind::Local,
            timeout_secs: 120,
            max_output_bytes: 256 * 1024,
            docker_image: None,
            ssh_target: None,
            k8s_namespace: None,
        }
    }
}

/// Warning emitted once when legacy configuration disables in-place compaction.
pub const IN_PLACE_DEPRECATION_WARNING: &str = "compression.in_place: false is deprecated and ignored; compaction now always runs in-place. Remove compression.in_place from config.yaml to silence this warning.";

static IN_PLACE_DEPRECATION_WARNED: AtomicBool = AtomicBool::new(false);

/// Emit the retired `compression.in_place: false` warning on the first call only.
///
/// Returns `true` only for the call that changes the process-global warning
/// state from false to true. Standard-error write failures are ignored.
pub fn warn_deprecated_in_place_once() -> bool {
    if IN_PLACE_DEPRECATION_WARNED.swap(true, Ordering::AcqRel) {
        return false;
    }
    let _ = writeln!(std::io::stderr(), "{IN_PLACE_DEPRECATION_WARNING}");
    true
}

/// Reset the once-only warning state between synchronized tests.
#[cfg(test)]
pub(crate) fn reset_in_place_deprecation_warning_for_test() {
    IN_PLACE_DEPRECATION_WARNED.store(false, Ordering::Release);
}

/// Warning emitted once when legacy configuration enables retired micro-compaction.
pub const MICRO_COMPACT_DEPRECATION_WARNING: &str = "compression.micro_compact is deprecated and removed; background prepared compaction is enabled by default. The setting is ignored and can be deleted from config.yaml.";

static MICRO_COMPACT_DEPRECATION_WARNED: AtomicBool = AtomicBool::new(false);

/// Emit the retired `compression.micro_compact` warning on the first call only.
///
/// Returns `true` only for the call that changes the process-global warning
/// state from false to true. Standard-error write failures are ignored.
pub fn warn_deprecated_micro_compact_once() -> bool {
    if MICRO_COMPACT_DEPRECATION_WARNED.swap(true, Ordering::AcqRel) {
        return false;
    }
    let _ = writeln!(std::io::stderr(), "{MICRO_COMPACT_DEPRECATION_WARNING}");
    true
}

/// Reset the once-only warning state between synchronized tests.
#[cfg(test)]
pub(crate) fn reset_micro_compact_deprecation_warning_for_test() {
    MICRO_COMPACT_DEPRECATION_WARNED.store(false, Ordering::Release);
}

/// Default policy for prepared compaction after a large tool-result jump.
const DEFAULT_POST_TOOL_COMPACTION: &str = "cost-aware";

/// Context compression configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "CompressionConfigSeed")]
pub struct CompressionConfig {
    /// Enable automatic context compression when history crosses `threshold_pct`.
    pub enabled: bool,
    /// Prepare one matching background summary near the compression threshold.
    pub prepare_ahead: bool,
    /// Context window utilization percentage triggering compaction (10..=95).
    pub threshold_pct: u8,
    /// Recent user/assistant turns preserved verbatim during compaction.
    pub keep_recent_turns: usize,
    /// Optional dedicated summary model override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Retired tool-result jump compaction mode. The jump gate is automatic (a
    /// warm, mostly cached prompt is required) and no longer reads this key; it
    /// is still parsed so an existing `config.yaml` round-trips unchanged.
    pub post_tool_compaction: String,
}

impl CompressionConfig {
    /// Whether the retired `latency-first` mode is configured. The jump gate no
    /// longer acts on it; post-tool preparation is automatic.
    #[must_use]
    pub fn post_tool_latency_first(&self) -> bool {
        self.post_tool_compaction == "latency-first"
    }
}

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            prepare_ahead: true,
            threshold_pct: 60,
            keep_recent_turns: 4,
            model: None,
            post_tool_compaction: DEFAULT_POST_TOOL_COMPACTION.to_owned(),
        }
    }
}

/// Native-vision embed and replay configuration.
///
/// Tool images are always replayed in full when a rebuilt turn carries them:
/// the newest-user-image window below bounds only the user's own photos.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisionConfig {
    /// Byte target for one embedded image, clamped to the supported range.
    pub embed_target_bytes: usize,
    /// How often one image may be embedded in a session. `None` defaults to 3
    /// for delegated subagents and leaves top-level sessions uncapped;
    /// `Some(0)` disables the per-image cap everywhere and `Some(n)` caps
    /// every session at `n`.
    pub max_calls_per_image: Option<usize>,
    /// Newest user images re-sent on a rebuilt turn; `0` disables image
    /// replay, including every tool image.
    pub replay_recent_images: usize,
}

impl VisionConfig {
    /// Return `embed_target_bytes` clamped to the supported 64 KiB..=4 MiB range.
    #[must_use]
    pub fn embed_target_bytes_clamped(&self) -> usize {
        self.embed_target_bytes.clamp(64 * 1024, 4 * 1024 * 1024)
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            embed_target_bytes: 262_144,
            max_calls_per_image: None,
            replay_recent_images: 3,
        }
    }
}

#[derive(Deserialize)]
#[serde(default)]
#[allow(clippy::struct_excessive_bools)]
struct CompressionConfigSeed {
    enabled: bool,
    prepare_ahead: bool,
    threshold_pct: u8,
    keep_recent_turns: usize,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    post_tool_compaction: Option<String>,
    /// Retired micro-compaction switch: parsed only so a legacy truthy value
    /// can warn once; the retired tuning keys are unknown and never parsed.
    #[serde(default, deserialize_with = "deserialize_truthy_bool")]
    micro_compact: bool,
    #[serde(
        default = "default_true",
        deserialize_with = "deserialize_truthy_bool_default_true"
    )]
    in_place: bool,
}

impl Default for CompressionConfigSeed {
    fn default() -> Self {
        let CompressionConfig {
            enabled,
            prepare_ahead,
            threshold_pct,
            keep_recent_turns,
            model,
            post_tool_compaction,
        } = CompressionConfig::default();
        Self {
            enabled,
            prepare_ahead,
            threshold_pct,
            keep_recent_turns,
            model,
            post_tool_compaction: Some(post_tool_compaction),
            micro_compact: false,
            in_place: true,
        }
    }
}

impl From<CompressionConfigSeed> for CompressionConfig {
    fn from(seed: CompressionConfigSeed) -> Self {
        let CompressionConfigSeed {
            enabled,
            prepare_ahead,
            threshold_pct,
            keep_recent_turns,
            model,
            post_tool_compaction,
            micro_compact,
            in_place,
        } = seed;
        if micro_compact {
            let _ = warn_deprecated_micro_compact_once();
        }
        if !in_place {
            let _ = warn_deprecated_in_place_once();
        }
        Self {
            enabled,
            prepare_ahead,
            threshold_pct,
            keep_recent_turns,
            model,
            post_tool_compaction: post_tool_compaction
                .unwrap_or_else(|| DEFAULT_POST_TOOL_COMPACTION.to_owned()),
        }
    }
}

fn deserialize_truthy_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(TruthyBoolVisitor {
        default_on_null: false,
    })
}

fn deserialize_truthy_bool_default_true<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(TruthyBoolVisitor {
        default_on_null: true,
    })
}

fn is_truthy_str(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

struct TruthyBoolVisitor {
    default_on_null: bool,
}

impl<'de> serde::de::Visitor<'de> for TruthyBoolVisitor {
    type Value = bool;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a boolean, a truthy string, or a number")
    }

    fn visit_bool<E>(self, value: bool) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value)
    }

    fn visit_str<E>(self, value: &str) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(is_truthy_str(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value != 0)
    }

    fn visit_u64<E>(self, value: u64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value != 0)
    }

    /// Match Python `bool(float)`: `0.0` and `-0.0` are false, any other
    /// float (including `1.5` and `-0.5`) is true.
    fn visit_f64<E>(self, value: f64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value != 0.0)
    }

    fn visit_unit<E>(self) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(self.default_on_null)
    }

    fn visit_none<E>(self) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(self.default_on_null)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<bool, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

fn unwrap_yaml_tags(mut value: &serde_yaml_ng::Value) -> &serde_yaml_ng::Value {
    for _ in 0..8 {
        let serde_yaml_ng::Value::Tagged(tagged) = value else {
            break;
        };
        value = &tagged.value;
    }
    value
}

fn yaml_scalar_truthiness(value: &serde_yaml_ng::Value) -> Option<bool> {
    match unwrap_yaml_tags(value) {
        serde_yaml_ng::Value::Bool(value) => Some(*value),
        serde_yaml_ng::Value::Number(number) => number.as_f64().map(|value| value != 0.0),
        serde_yaml_ng::Value::String(value) => Some(is_truthy_str(value)),
        serde_yaml_ng::Value::Null
        | serde_yaml_ng::Value::Sequence(_)
        | serde_yaml_ng::Value::Mapping(_)
        | serde_yaml_ng::Value::Tagged(_) => None,
    }
}

/// Return whether raw YAML explicitly disables the retired in-place setting.
///
/// Missing, null, truthy, malformed, oversized, and alias-containing inputs
/// return false. Tagged scalar values are unwrapped up to eight levels.
#[must_use]
pub fn config_yaml_has_deprecated_in_place_false(raw: &str) -> bool {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes
        || crate::yaml::reject_yaml_aliases(raw).is_err()
        || is_comment_only_yaml(raw)
    {
        return false;
    }
    let Ok(value) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(raw) else {
        return false;
    };
    let serde_yaml_ng::Value::Mapping(root) = unwrap_yaml_tags(&value) else {
        return false;
    };
    let Some(compression) = root.get("compression") else {
        return false;
    };
    let serde_yaml_ng::Value::Mapping(compression) = unwrap_yaml_tags(compression) else {
        return false;
    };
    let Some(in_place) = compression.get("in_place") else {
        return false;
    };
    if matches!(unwrap_yaml_tags(in_place), serde_yaml_ng::Value::Null) {
        return false;
    }
    yaml_scalar_truthiness(in_place).is_some_and(|truthy| !truthy)
}

/// Return whether raw YAML explicitly enables retired micro-compaction.
///
/// Missing, null, falsy, malformed, oversized, and alias-containing inputs
/// return false. Tagged scalar values are unwrapped up to eight levels.
#[must_use]
pub fn config_yaml_has_retired_micro_compact(raw: &str) -> bool {
    let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
    if raw.len() > max_bytes
        || crate::yaml::reject_yaml_aliases(raw).is_err()
        || is_comment_only_yaml(raw)
    {
        return false;
    }
    let Ok(value) = serde_yaml_ng::from_str::<serde_yaml_ng::Value>(raw) else {
        return false;
    };
    let serde_yaml_ng::Value::Mapping(root) = unwrap_yaml_tags(&value) else {
        return false;
    };
    let Some(compression) = root.get("compression") else {
        return false;
    };
    let serde_yaml_ng::Value::Mapping(compression) = unwrap_yaml_tags(compression) else {
        return false;
    };
    let Some(micro_compact) = compression.get("micro_compact") else {
        return false;
    };
    if matches!(unwrap_yaml_tags(micro_compact), serde_yaml_ng::Value::Null) {
        return false;
    }
    yaml_scalar_truthiness(micro_compact).unwrap_or(false)
}

/// Normalize the upstream `memory.write_approval` enable/disable spelling.
///
/// Matches upstream `_normalize_enabled`: recognized truthy strings map to
/// `true`, while every other string or type fails closed to `false`.
fn normalize_write_approval_text(text: &str) -> bool {
    matches!(
        text.trim().to_ascii_lowercase().as_str(),
        "on" | "true" | "yes" | "1" | "approve" | "enabled"
    )
}

struct WriteApprovalVisitor;

impl<'de> serde::de::Visitor<'de> for WriteApprovalVisitor {
    type Value = bool;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a boolean or an enable/disable string")
    }

    fn visit_bool<E>(self, value: bool) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(value)
    }

    fn visit_str<E>(self, value: &str) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(normalize_write_approval_text(value))
    }

    fn visit_string<E>(self, value: String) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(normalize_write_approval_text(&value))
    }

    fn visit_unit<E>(self) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_none<E>(self) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<bool, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_u64<E>(self, _value: u64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_i64<E>(self, _value: i64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_f64<E>(self, _value: f64) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_u128<E>(self, _value: u128) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_i128<E>(self, _value: i128) -> Result<bool, E>
    where
        E: serde::de::Error,
    {
        Ok(false)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<bool, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(false)
    }

    fn visit_map<A>(self, mut map: A) -> Result<bool, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(false)
    }
}

/// Deserialize `memory.write_approval` from either a YAML boolean or an
/// upstream enable/disable string, failing closed to `false` for anything else.
fn deserialize_write_approval_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(WriteApprovalVisitor)
}

/// Curated memory and learning-loop nudge settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    /// Enable agent-curated persistent memory.
    pub enabled: bool,
    /// Nudge frequency in turns for memory/skill curation.
    pub nudge_every_turns: usize,
    /// Maximum stored memory entries per profile.
    pub max_entries: usize,
    /// Stage memory writes for out-of-band review instead of committing them.
    ///
    /// Serialized as a plain boolean; deserialization also accepts the upstream
    /// enable/disable spellings (`on`, `true`, `yes`, `1`, `approve`, `enabled`)
    /// and fails closed to `false` for unrecognized values.
    #[serde(default, deserialize_with = "deserialize_write_approval_bool")]
    pub write_approval: bool,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            nudge_every_turns: 10,
            max_entries: 250,
            write_approval: false,
        }
    }
}

/// Opt-in Agent-to-Agent (A2A) protocol adapter settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct A2AConfig {
    /// Mount the authenticated A2A discovery and JSON-RPC routes.
    pub enabled: bool,
    /// Absolute public URL advertised for the `/a2a` endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_url: Option<String>,
    /// Human-readable agent name advertised in the agent card.
    pub agent_name: String,
    /// Human-readable agent description advertised in the agent card.
    pub agent_description: String,
}

impl Default for A2AConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            public_url: None,
            agent_name: "hermes".to_owned(),
            agent_description: "Hermes agent exposed over the Agent-to-Agent protocol".to_owned(),
        }
    }
}

/// Default maximum bytes buffered for inbound platform media, matching the
/// Slack inbound media default.
const fn default_gateway_max_inbound_media_bytes() -> u64 {
    128 * 1024 * 1024
}

/// Gateway HTTP/WS control plane and messaging bridge configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    /// Bind address (loopback by default for safety).
    pub bind: String,
    /// TCP listening port.
    pub port: u16,
    /// Expose OpenAI-compatible `/v1/chat/completions` API.
    pub enable_openai_api: bool,
    /// Honor a bare `model` value on the OpenAI-compatible endpoints.
    ///
    /// Off by default: generic OpenAI clients routinely hardcode model names,
    /// and existing deployments rely on those falling back to the gateway's
    /// model rather than switching the model that runs the turn. When enabled,
    /// a `model` sent to `/v1/chat/completions` or `/v1/responses` that
    /// differs from the advertised agent model selects the model for that
    /// turn; when disabled it is ignored and the response reports the model
    /// that served the turn, never the ignored value.
    pub direct_model_requests: bool,
    /// Allowlisted `platform:sender_id` entries for multi-platform webhooks (bare IDs are ignored).
    pub allow_from: Vec<String>,
    /// Admin user IDs permitted to execute `/login` and `/config`.
    pub allow_admin_from: Vec<String>,
    /// Maximum bytes buffered for inbound media held in memory per admission.
    ///
    /// Mirrors upstream `gateway.max_inbound_media_bytes`. Zero disables the
    /// user-configured cap; platform layers still apply their absolute
    /// engineering backstops. Defaults to 128 MiB.
    #[serde(default = "default_gateway_max_inbound_media_bytes")]
    pub max_inbound_media_bytes: u64,
    /// Optional Meta WhatsApp Cloud API `metadata.phone_number_id` required on inbound webhooks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub whatsapp_phone_number_id: Option<String>,
    /// Optional Microsoft Graph `tenantId` required on inbound webhooks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msgraph_tenant_id: Option<String>,
    /// Explicit opt-in to trust relay-asserted `from` mailboxes on `/webhooks/email`.
    ///
    /// Disabled by default so an unverified JSON sender cannot become the
    /// authenticated gateway sender principal. Populated from the
    /// `EMAIL_TRUST_FROM_HEADER` environment variable.
    pub email_trust_from_header: bool,
    /// Opt-in A2A adapter configuration.
    pub a2a: A2AConfig,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1".to_owned(),
            port: 8787,
            enable_openai_api: true,
            direct_model_requests: false,
            allow_from: Vec::new(),
            allow_admin_from: Vec::new(),
            max_inbound_media_bytes: default_gateway_max_inbound_media_bytes(),
            whatsapp_phone_number_id: None,
            msgraph_tenant_id: None,
            email_trust_from_header: false,
            a2a: A2AConfig::default(),
        }
    }
}

/// Enabled/disabled toolset lists.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ToolsetsConfig {
    /// Enabled toolset names.
    pub enabled: Vec<String>,
    /// Explicitly disabled toolset names (overrides `enabled`).
    pub disabled: Vec<String>,
}

/// Both toolset spellings accepted by upstream and local configuration files.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ToolsetsConfigWire {
    /// Upstream shorthand: a bare sequence of enabled toolset names.
    Names(Vec<String>),
    /// Local structured mapping with enabled and disabled lists.
    Detailed(ToolsetsConfigDetails),
}

/// Deserialization-only mapping form for [`ToolsetsConfig`].
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ToolsetsConfigDetails {
    enabled: Vec<String>,
    disabled: Vec<String>,
}

impl<'de> Deserialize<'de> for ToolsetsConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let wire = ToolsetsConfigWire::deserialize(deserializer)?;
        Ok(match wire {
            ToolsetsConfigWire::Names(enabled) => Self {
                enabled,
                disabled: Vec::new(),
            },
            ToolsetsConfigWire::Detailed(details) => Self {
                enabled: details.enabled,
                disabled: details.disabled,
            },
        })
    }
}

impl Default for ToolsetsConfig {
    fn default() -> Self {
        Self {
            // Must mirror the native toolset names registered across workspace crates.
            enabled: vec![
                "filesystem".to_owned(),
                "terminal".to_owned(),
                "web".to_owned(),
                "planning".to_owned(),
                "memory".to_owned(),
                "skills".to_owned(),
                "cron".to_owned(),
                "core".to_owned(),
                "delegation".to_owned(),
                "mcp".to_owned(),
                "browser".to_owned(),
                "computer_use".to_owned(),
                "speech".to_owned(),
                "media".to_owned(),
                "vision".to_owned(),
                "code_execution".to_owned(),
                "kanban".to_owned(),
            ],
            disabled: Vec::new(),
        }
    }
}

impl ToolsetsConfig {
    /// Whether the toolset named `name` is enabled.
    ///
    /// Matches names case-insensitively. The `disabled` list always wins; when
    /// `enabled` is empty, every non-disabled toolset is enabled (matching
    /// `ToolRegistry::filtered`).
    pub fn is_enabled(&self, name: &str) -> bool {
        if self
            .disabled
            .iter()
            .any(|entry| entry.eq_ignore_ascii_case(name))
        {
            return false;
        }
        self.enabled.is_empty()
            || self
                .enabled
                .iter()
                .any(|entry| entry.eq_ignore_ascii_case(name))
    }
}

/// Privacy controls over what the gateway reveals about the operator's account.
///
/// Mirrors the upstream `privacy:` config section. `redact_pii` hashes user IDs
/// and strips phone numbers from LLM context; `private_account_usage` keeps
/// account plan, spend, credits, and rate limits out of shared chats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Hash user IDs and strip phone numbers from LLM context.
    pub redact_pii: bool,
    /// Show account plan, spend, credits, and rate limits only in the owner's
    /// private chat; anywhere else the gateway replies with a direct-message
    /// invite. Off by default: an absent key keeps today's shared output.
    pub private_account_usage: bool,
}

/// Recall scope applied to shared group chats' `session_search` recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RecallScope {
    /// Group members recall the whole shared history (upstream default).
    #[default]
    Shared,
    /// Group members recall only their own sessions on that platform.
    Sender,
}

impl RecallScope {
    /// Parse the upstream setting leniently: only `sender` (case-insensitive,
    /// surrounding whitespace ignored) selects [`RecallScope::Sender`]; every
    /// other value keeps today's shared recall, mirroring upstream
    /// `recall_scope == "sender"`.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        if raw.trim().eq_ignore_ascii_case("sender") {
            Self::Sender
        } else {
            Self::Shared
        }
    }

    /// Canonical lowercase YAML representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Sender => "sender",
        }
    }
}

impl<'de> Deserialize<'de> for RecallScope {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Ok(Self::parse(&raw))
    }
}

/// Shared group-session recall controls (`group_sessions:` config section).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroupSessionsConfig {
    /// Whether group recall is limited to each member's own sessions.
    pub recall_scope: RecallScope,
    /// Senders (`<platform>:<user id>`) whose group recall also includes their
    /// own direct-message sessions on that platform.
    pub recall_operators: Vec<String>,
}

impl Default for GroupSessionsConfig {
    fn default() -> Self {
        Self {
            recall_scope: RecallScope::Shared,
            recall_operators: Vec::new(),
        }
    }
}

impl GroupSessionsConfig {
    /// Whether a sender listed as `<platform>:<user id>` also recalls their own
    /// direct-message sessions on that platform.
    #[must_use]
    pub fn is_recall_operator(&self, platform: &str, user_id: &str) -> bool {
        if user_id.is_empty() {
            return false;
        }
        let entry = format!("{platform}:{user_id}");
        self.recall_operators
            .iter()
            .any(|operator| operator.trim() == entry)
    }
}

/// Per-task auxiliary LLM routing override.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AuxiliaryRouteConfig {
    /// Optional provider override.
    pub provider: Option<String>,
    /// Optional model override.
    pub model: Option<String>,
    /// Optional base URL override.
    pub base_url: Option<String>,
    /// Optional reasoning effort (`low`, `medium`, `high`).
    pub reasoning_effort: Option<String>,
    /// Whether this auxiliary route is enabled.
    ///
    /// A missing value keeps the route enabled; the title generator honors
    /// `auxiliary.title_generation.enabled = false` by skipping every title
    /// request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Whether the model title upgrade runs after the instant derived title.
    ///
    /// A missing value keeps the upgrade enabled; setting
    /// `auxiliary.title_generation.model_upgrade_enabled = false` keeps the
    /// instant derived title and sends no title-model request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_upgrade_enabled: Option<bool>,
    /// Pinned language for generated session titles; empty matches the user.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
}

/// Return whether `auxiliary.<name>` is a declared leaf control rather than a route section.
///
/// Upstream declares list-valued controls (for example `stream_only_base_urls`)
/// alongside route mappings, so those known leaves must remain loadable.
fn is_known_auxiliary_leaf(name: &str) -> bool {
    let path = format!("auxiliary.{name}");
    is_known_upstream_config_key(&path) && !is_upstream_config_container(&path)
}

/// Split upstream's mixed `auxiliary` section into typed routes and controls.
///
/// Upstream stores scalar controls and task mappings in the same section.
/// Only mapping-valued entries are route overrides; scalar controls and
/// declared list controls are preserved verbatim in `auxiliary_controls`.
/// Sequence values are malformed route overrides unless upstream declares the
/// key as a list control.
fn split_auxiliary_entries(
    raw: BTreeMap<String, serde_yaml_ng::Value>,
) -> HermesResult<(
    BTreeMap<String, AuxiliaryRouteConfig>,
    BTreeMap<String, serde_json::Value>,
)> {
    let mut routes = BTreeMap::new();
    let mut controls = BTreeMap::new();
    for (name, value) in raw {
        match &value {
            serde_yaml_ng::Value::Mapping(_) => {
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary route '{name}': {error}"))
                })?;
                let mut route: AuxiliaryRouteConfig =
                    serde_json::from_value(json_value).map_err(|error| {
                        HermesError::Config(format!("invalid auxiliary route '{name}': {error}"))
                    })?;
                route.provider = route
                    .provider
                    .take()
                    .filter(|provider| !provider.trim().eq_ignore_ascii_case("auto"))
                    .filter(|provider| !provider.trim().is_empty());
                route.model = route.model.take().filter(|model| !model.trim().is_empty());
                route.base_url = route
                    .base_url
                    .take()
                    .filter(|base_url| !base_url.is_empty());
                route.reasoning_effort = route
                    .reasoning_effort
                    .take()
                    .filter(|effort| !effort.trim().is_empty());
                route.language = route
                    .language
                    .take()
                    .map(|language| language.trim().to_owned())
                    .filter(|language| !language.is_empty());
                routes.insert(name, route);
            }
            serde_yaml_ng::Value::Null
            | serde_yaml_ng::Value::Bool(_)
            | serde_yaml_ng::Value::Number(_)
            | serde_yaml_ng::Value::String(_) => {
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary control '{name}': {error}"))
                })?;
                controls.insert(name, json_value);
            }
            serde_yaml_ng::Value::Sequence(_) => {
                if !is_known_auxiliary_leaf(&name) {
                    return Err(HermesError::Config(format!(
                        "auxiliary route '{name}' must be a mapping, not a sequence"
                    )));
                }
                let json_value = serde_json::to_value(&value).map_err(|error| {
                    HermesError::Config(format!("invalid auxiliary control '{name}': {error}"))
                })?;
                controls.insert(name, json_value);
            }
            serde_yaml_ng::Value::Tagged(_) => {
                return Err(HermesError::Config(format!(
                    "auxiliary route '{name}' must be a mapping or scalar control"
                )));
            }
        }
    }
    reject_auxiliary_control_collisions(&routes, &controls)?;
    Ok((routes, controls))
}

fn reject_auxiliary_control_collisions(
    routes: &BTreeMap<String, AuxiliaryRouteConfig>,
    controls: &BTreeMap<String, serde_json::Value>,
) -> HermesResult<()> {
    if let Some(name) = controls.keys().find(|name| routes.contains_key(*name)) {
        return Err(HermesError::Config(format!(
            "auxiliary control '{name}' collides with a typed auxiliary route"
        )));
    }
    Ok(())
}

/// One ordered fallback language-model provider route.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FallbackProviderConfig {
    /// Provider identifier (`openai`, `anthropic`, `openrouter`, `nous`, `compatible`, or `local`).
    pub provider: String,
    /// Optional model override applied only while this fallback serves a request.
    pub model: Option<String>,
    /// Optional provider base URL override; standard provider defaults apply when omitted.
    pub base_url: Option<String>,
    /// Optional scoped-secret name overriding the provider's standard API-key variable.
    pub api_key_env: Option<String>,
    /// Cooldown after a retryable failure, in seconds (`1..=86400`).
    pub cooldown_secs: u64,
}

impl Default for FallbackProviderConfig {
    fn default() -> Self {
        Self {
            provider: String::new(),
            model: None,
            base_url: None,
            api_key_env: None,
            cooldown_secs: 60,
        }
    }
}

/// Configured MCP server transport entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpServerConfig {
    /// Transport type (`stdio`, `http`, `https`, or `sse`).
    pub transport: String,
    /// Command binary for `stdio` transport.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    /// Arguments for `stdio` transport.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    /// Endpoint URL for HTTP, HTTPS, or SSE transports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Environment key whose scoped secret supplies the HTTP bearer or stdio credential.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bearer_token_env: Option<String>,
    /// Environment values for stdio transports, preferably profile-secret placeholders.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    /// HTTP header values, with credentials represented by profile-secret placeholders.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Authentication style advertised by the server configuration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth: Option<String>,
    /// Human-readable server description with no credential values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional SHA-256 description pin per tool name to block MCP rug-pull attacks.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pinned_tool_hashes: BTreeMap<String, String>,
    /// Require every discovered tool to have a preconfigured pin, disabling trust-on-first-use.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub require_pinned_tools: bool,
    /// Remote tool names to expose; an empty list allows every discovered tool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    /// Optional include/exclude name filter (`tools.include` / `tools.exclude`).
    ///
    /// Kept as raw JSON so upstream glob and string-or-list spellings survive
    /// round-tripping; consumers validate it fail-closed before use.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    /// Trust tier (`full` or `untrusted`); missing means the compatible `full` default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust: Option<String>,
    /// Declared credits per tool, in the upstream number, range, or object form.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tool_costs: BTreeMap<String, serde_json::Value>,
    /// Optional per-chat spend limit retained as raw JSON; reads refuse any nonzero tool cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spend_limit: Option<serde_json::Value>,
    /// Optional label for declared costs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_unit: Option<String>,
    /// Enable/disable switch.
    pub enabled: bool,
    /// Explicit opt-in for trusted private/loopback endpoints such as LAN MCP peers.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_private: bool,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            transport: "stdio".to_owned(),
            command: None,
            args: Vec::new(),
            url: None,
            bearer_token_env: None,
            env: BTreeMap::new(),
            headers: BTreeMap::new(),
            auth: None,
            description: None,
            pinned_tool_hashes: BTreeMap::new(),
            require_pinned_tools: false,
            allowed_tools: Vec::new(),
            tools: None,
            trust: None,
            tool_costs: BTreeMap::new(),
            spend_limit: None,
            cost_unit: None,
            enabled: true,
            allow_private: false,
        }
    }
}

fn is_valid_mcp_tool_name(tool: &str) -> bool {
    !tool.is_empty()
        && tool.len() <= 256
        && !tool
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
}

fn validate_mcp_server(name: &str, server: &McpServerConfig) -> HermesResult<()> {
    if name.is_empty()
        || name.len() > 128
        || !name.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
    {
        return Err(HermesError::Config(format!(
            "invalid MCP server name '{name}'; expected 1..=128 characters from [A-Za-z0-9_.-]"
        )));
    }
    let transport = server.transport.trim().to_ascii_lowercase();
    let is_stdio = transport == "stdio";
    if let Some(key) = server.bearer_token_env.as_deref()
        && !is_valid_mcp_bearer_token_env(key, is_stdio)
    {
        return Err(HermesError::Config(format!(
            "MCP server '{name}' bearer_token_env is empty, unsafe, or does not match [A-Za-z_][A-Za-z0-9_]{{0,127}}"
        )));
    }
    if !server.enabled {
        return Ok(());
    }
    match transport.as_str() {
        "stdio" => {
            if server
                .command
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty)
            {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' uses stdio but has no command"
                )));
            }
        }
        "http" | "https" | "sse" => {
            let Some(url) = server
                .url
                .as_deref()
                .map(str::trim)
                .filter(|url| !url.is_empty())
            else {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' requires an http(s) URL for {} transport",
                    server.transport
                )));
            };
            if !(url.starts_with("https://") || url.starts_with("http://")) {
                return Err(HermesError::Config(format!(
                    "MCP server '{name}' endpoint must use http or https"
                )));
            }
        }
        _ => {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has unsupported transport '{}'; expected stdio, http, https, or sse",
                server.transport
            )));
        }
    }
    for (tool, digest) in &server.pinned_tool_hashes {
        if !is_valid_mcp_tool_name(tool) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has an invalid pinned_tool_hashes tool key; expected 1..=256 non-whitespace, non-control characters"
            )));
        }
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
        {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' pin for tool '{tool}' must be a lowercase 64-character SHA-256 hex digest"
            )));
        }
    }
    let mut seen_allowed = BTreeSet::new();
    for tool in &server.allowed_tools {
        if !is_valid_mcp_tool_name(tool) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' has an invalid allowed_tools entry; expected 1..=256 non-whitespace, non-control characters"
            )));
        }
        if !seen_allowed.insert(tool.as_str()) {
            return Err(HermesError::Config(format!(
                "MCP server '{name}' allowed_tools contains duplicate entry '{tool}'"
            )));
        }
    }
    Ok(())
}

/// Return whether an MCP credential environment key has valid syntax and stays
/// outside provider, cloud, gateway, messaging, and process-control namespaces.
#[must_use]
pub fn is_valid_mcp_bearer_token_env(key: &str, is_stdio: bool) -> bool {
    let key = key.trim();
    let valid_syntax = !key.is_empty()
        && key.len() <= 128
        && key
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && key
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    valid_syntax
        && !is_dangerous_mcp_bearer_token_env(key)
        && !(is_stdio && key.to_ascii_uppercase().starts_with("HERMES_"))
}

fn is_dangerous_mcp_bearer_token_env(key: &str) -> bool {
    const EXACT: &[&str] = &[
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_COMPATIBLE_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "NOUS_API_KEY",
        "LOCAL_API_KEY",
        "COMPATIBLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "GROQ_API_KEY",
        "FIREWORKS_API_KEY",
        "DEEPINFRA_API_KEY",
        "TOGETHER_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_API_KEY",
        "HUGGING_FACE_HUB_TOKEN",
        "DASHSCOPE_API_KEY",
        "QWEN_API_KEY",
        "MINIMAX_API_KEY",
        "ZAI_API_KEY",
        "OLLAMA_API_KEY",
        "LMSTUDIO_API_KEY",
        "AZURE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "CLOUDFLARE_API_TOKEN",
        "VERCEL_TOKEN",
        "DAYTONA_API_KEY",
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "MODAL_BEARER_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "HERMES_MCP_SERVERS_JSON",
        "HERMES_WEBHOOK_SECRET",
        "HERMES_PAIRING_SECRET",
        "ELEVENLABS_API_KEY",
        "FAL_KEY",
        "TAVILY_API_KEY",
        "BRAVE_API_KEY",
        "HINDSIGHT_LLM_API_KEY",
    ];
    const PREFIXES: &[&str] = &[
        "AWS_",
        "HERMES_MCP_OAUTH_CIMD_",
        "HERMES_GATEWAY_",
        "HERMES_A2A_",
        "TELEGRAM_",
        "SLACK_",
        "DISCORD_",
        "WHATSAPP_",
        "MSGRAPH_",
        "MATRIX_",
        "MATTERMOST_",
        "NTFY_",
        "DINGTALK_",
        "FEISHU_",
        "WECOM_",
        "WEIXIN_",
        "QQ_",
        "HOME_ASSISTANT_",
        "LINE_",
        "SIGNAL_",
        "BLUEBUBBLES_",
        "GOOGLE_CHAT_",
        "SIMPLEX_",
        "TWILIO_",
        "VOICE_TOOLS_",
    ];
    let normalized = key.to_ascii_uppercase();
    let blocked_known_secret = crate::secrets::is_known_env_secret_key(&normalized)
        && normalized != "HERMES_MCP_TOKEN"
        && normalized != "HERMES_API_KEY";
    is_dangerous_bearer_token_env(key)
        || blocked_known_secret
        || EXACT.contains(&normalized.as_str())
        || PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
}

fn is_dangerous_bearer_token_env(key: &str) -> bool {
    const EXACT: &[&str] = &[
        "PATH",
        "NODE_OPTIONS",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "CURL_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "HERMES_EXTRA_CA_CERT",
        "HERMES_HOME",
        "JAVA_TOOL_OPTIONS",
        "PROMPT_COMMAND",
        "KUBECONFIG",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "RUSTFLAGS",
        "IFS",
        "ENV",
        "BASH_ENV",
        "HOME",
        "SHELL",
        "USER",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ];
    const PREFIXES: &[&str] = &[
        "LD_",
        "DYLD_",
        "BASH_FUNC_",
        "PYTHON",
        "PERL",
        "RUBY",
        "CARGO_",
        "GIT_",
        "SSH_",
    ];
    let normalized = key.to_ascii_uppercase();
    EXACT.contains(&normalized.as_str())
        || PREFIXES.iter().any(|prefix| normalized.starts_with(prefix))
}

/// Built-in LLM providers plus curated OpenAI-compatible preset IDs and aliases
/// accepted in `fallbacks[].provider` (matched trimmed and ASCII case-insensitively).
const KNOWN_FALLBACK_PROVIDERS: &[&str] = &[
    "openai",
    "anthropic",
    "openrouter",
    "nous",
    "compatible",
    "local",
    "deepseek",
    "xai",
    "grok",
    "groq",
    "fireworks",
    "fireworks-ai",
    "deepinfra",
    "together",
    "together-ai",
    "huggingface",
    "hf",
    "alibaba",
    "dashscope",
    "qwen",
    "minimax",
    "zai",
    "z.ai",
    "zhipu",
    "ollama-cloud",
    "lmstudio",
    "lm-studio",
];

fn contains_encoded_path_separator(segment: &str) -> bool {
    segment.as_bytes().windows(3).any(|window| {
        window[0] == b'%'
            && ((window[1].eq_ignore_ascii_case(&b'2') && window[2].eq_ignore_ascii_case(&b'f'))
                || (window[1].eq_ignore_ascii_case(&b'5') && window[2].eq_ignore_ascii_case(&b'c')))
    })
}

fn decode_percent_encoded_dots(segment: &str) -> String {
    let mut decoded = String::with_capacity(segment.len());
    let mut index = 0;
    while index < segment.len() {
        let remaining = &segment[index..];
        let bytes = remaining.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'%'
            && bytes[1] == b'2'
            && bytes[2].eq_ignore_ascii_case(&b'e')
        {
            decoded.push('.');
            index += 3;
        } else if let Some(character) = remaining.chars().next() {
            decoded.push(character);
            index += character.len_utf8();
        } else {
            break;
        }
    }
    decoded
}

fn validate_http_url(field: &str, raw: &str) -> HermesResult<()> {
    if raw.trim().is_empty() || raw.len() > 2_048 {
        return Err(HermesError::Config(format!(
            "{field} must contain 1..=2048 bytes and must not be blank"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Config(format!(
            "{field} must not contain control or whitespace characters"
        )));
    }
    if raw.contains('\\') {
        return Err(HermesError::Config(format!(
            "{field} must not contain backslashes"
        )));
    }
    let Some((scheme, remainder)) = raw.split_once("://") else {
        return Err(HermesError::Config(format!(
            "{field} must start with http:// or https://"
        )));
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return Err(HermesError::Config(format!(
            "{field} must start with http:// or https://"
        )));
    }
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let authority = &remainder[..authority_end];
    if authority.contains('@') {
        return Err(HermesError::Config(format!(
            "{field} must not contain userinfo"
        )));
    }
    let has_host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split_once(']').is_some_and(|(host, suffix)| {
            !host.is_empty() && (suffix.is_empty() || suffix.starts_with(':'))
        })
    } else {
        authority
            .split(':')
            .next()
            .is_some_and(|host| !host.is_empty())
    };
    if !has_host {
        return Err(HermesError::Config(format!(
            "{field} must contain a non-empty host"
        )));
    }
    let path = remainder[authority_end..]
        .split(['?', '#'])
        .next()
        .unwrap_or_default();
    for segment in path.split('/') {
        if contains_encoded_path_separator(segment) {
            return Err(HermesError::Config(format!(
                "{field} must not contain percent-encoded path separators"
            )));
        }
        if decode_percent_encoded_dots(segment) == ".." {
            return Err(HermesError::Config(format!(
                "{field} must not contain parent-directory path segments"
            )));
        }
    }
    Ok(())
}

/// Validate ordered fallback provider entries for bounds, identifier, URL scheme, and secret key safety.
pub fn validate_fallbacks(fallbacks: &[FallbackProviderConfig]) -> HermesResult<()> {
    if fallbacks.len() > 16 {
        return Err(HermesError::Config(
            "fallbacks must contain at most 16 providers".to_owned(),
        ));
    }
    for (index, fallback) in fallbacks.iter().enumerate() {
        let provider = fallback.provider.trim();
        if provider.is_empty() || provider.len() > 64 {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] provider must contain 1..=64 characters"
            )));
        }
        let normalized_provider = provider.to_ascii_lowercase();
        if !KNOWN_FALLBACK_PROVIDERS.contains(&normalized_provider.as_str()) {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] provider '{provider}' is not supported"
            )));
        }
        if fallback
            .model
            .as_deref()
            .is_some_and(|model| model.trim().is_empty() || model.len() > 256)
        {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] model must contain 1..=256 characters"
            )));
        }
        if let Some(base_url) = fallback.base_url.as_deref() {
            validate_http_url(&format!("fallbacks[{index}].base_url"), base_url)?;
        }
        if fallback.cooldown_secs == 0 || fallback.cooldown_secs > 86_400 {
            return Err(HermesError::Config(format!(
                "fallbacks[{index}] cooldown_secs must be within 1..=86400"
            )));
        }
        if let Some(key) = fallback.api_key_env.as_deref() {
            let valid = !key.is_empty()
                && key.len() <= 128
                && key
                    .bytes()
                    .next()
                    .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
                && key
                    .bytes()
                    .skip(1)
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
            if !valid || is_dangerous_bearer_token_env(key) {
                return Err(HermesError::Config(format!(
                    "fallbacks[{index}] api_key_env is empty, unsafe, or not [A-Za-z_][A-Za-z0-9_]*"
                )));
            }
        }
    }
    Ok(())
}

impl HermesConfig {
    /// Load configuration from `path`, returning [`HermesConfig::default`] if the file does not exist.
    ///
    /// Defaults for a missing file are cached and deep-cloned for every read.
    /// The cache key includes the path, and every hit rechecks that the file is
    /// still absent, so creating it immediately invalidates the cached view.
    ///
    /// The top-level `model` key accepts either a model identifier string or a
    /// mapping with optional `default`/`model`, `provider`, `base_url`,
    /// `max_tokens`, `reasoning_effort`, and `thinking_budget` fields. A
    /// mapping is normalized into the flat in-memory fields.
    /// [`HermesConfig::save_atomic`] always writes the flat form: `model` as a
    /// string plus top-level provider, endpoint, and generation controls. The
    /// mapping syntax is accepted only while loading and is not preserved when saving.
    pub fn load(path: &Path) -> HermesResult<Self> {
        Self::load_cached(path, None, &mut || {})
    }

    fn load_uncached(path: &Path) -> HermesResult<Self> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(Self::default());
        };
        if raw.trim().is_empty() {
            return Ok(Self::default());
        }
        crate::yaml::reject_yaml_aliases(&raw)?;
        let seed: HermesConfigSeed = serde_yaml_ng::from_str(&raw)?;
        let cfg = Self::from_seed(seed)?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn load_cached(
        path: &Path,
        home: Option<&crate::paths::HermesHome>,
        on_default_build: &mut dyn FnMut(),
    ) -> HermesResult<Self> {
        if !Self::config_file_is_missing(path)? {
            return Self::load_uncached(path);
        }

        let cache_key = path.to_path_buf();
        let mut cache = missing_file_config_cache()?;
        if !Self::config_file_is_missing(path)? {
            drop(cache);
            return Self::load_uncached(path);
        }
        if let Some(home) = home {
            Self::require_home_present(home)?;
        }
        if let Some(config) = cache.get(&cache_key, home.is_some()) {
            return Ok(config.clone());
        }

        let config = Self::default();
        if let Some(home) = home {
            Self::require_home_present(home)?;
        }
        if !Self::config_file_is_missing(path)? {
            drop(cache);
            return Self::load_uncached(path);
        }
        on_default_build();
        cache.insert(cache_key, config.clone(), home.is_some());
        Ok(config)
    }

    fn config_file_is_missing(path: &Path) -> HermesResult<bool> {
        match std::fs::symlink_metadata(path) {
            Ok(_) => Ok(false),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
            Err(error) => Err(error.into()),
        }
    }

    fn require_home_present(home: &crate::paths::HermesHome) -> HermesResult<()> {
        match std::fs::symlink_metadata(home.root()) {
            Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(
                "refusing symlink profile home".to_owned(),
            )),
            Ok(metadata) if metadata.is_dir() => Ok(()),
            Ok(_) => Err(HermesError::Validation(
                "profile home is not a directory".to_owned(),
            )),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Err(HermesError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!(
                        "Named profile home does not exist: {}",
                        home.root().display()
                    ),
                )))
            }
            Err(error) => Err(error.into()),
        }
    }

    fn prepare_home(home: &crate::paths::HermesHome) -> HermesResult<()> {
        match Self::require_home_present(home) {
            Ok(()) => home.ensure_layout(),
            Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                let cache = missing_file_config_cache()?;
                if cache.home_bound(&home.config_file()) {
                    return Err(HermesError::Io(error));
                }
                drop(cache);
                home.ensure_layout()
            }
            Err(error) => Err(error),
        }
    }

    /// Load an existing, non-empty configuration mapping strictly without
    /// falling back to [`HermesConfig::default`] for missing, blank, or
    /// comment-only files.
    pub fn load_strict(path: &Path) -> HermesResult<Self> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Err(HermesError::Config("config file does not exist".to_owned()));
        };
        if raw.trim().is_empty() {
            return Err(HermesError::Config("config file is blank".to_owned()));
        }
        crate::yaml::reject_yaml_aliases(&raw)?;
        let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(&raw)?;
        let Some(root) = value.as_mapping() else {
            return Err(HermesError::Config(
                "config file must contain a YAML mapping".to_owned(),
            ));
        };
        if root.is_empty() {
            return Err(HermesError::Config(
                "config file mapping is empty".to_owned(),
            ));
        }
        let seed: HermesConfigSeed = serde_yaml_ng::from_str(&raw)?;
        let cfg = Self::from_seed(seed)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load configuration from the active profile's default path.
    ///
    /// Missing configuration returns a private clone of cached defaults;
    /// unreadable or invalid files remain errors. Home initialization and the
    /// returned redaction policy are refreshed even on a default-cache hit.
    pub fn load_default() -> HermesResult<Self> {
        let home = crate::paths::HermesHome::resolve(None, None)?;
        Self::load_for_home(&home)
    }

    /// Load configuration for one resolved profile home.
    ///
    /// Home layout initialization is never skipped by caching. Once a missing
    /// file has cached defaults, removing that home fails rather than serving
    /// stale defaults or silently recreating a retired profile.
    pub fn load_for_home(home: &crate::paths::HermesHome) -> HermesResult<Self> {
        Self::load_home_with_observer(home, &mut || {})
    }

    fn load_home_with_observer(
        home: &crate::paths::HermesHome,
        on_default_build: &mut dyn FnMut(),
    ) -> HermesResult<Self> {
        Self::prepare_home(home)?;
        Self::load_cached(&home.config_file(), Some(home), on_default_build)
    }

    /// Names of the MCP servers enabled in this configuration, sorted by name.
    #[must_use]
    pub fn enabled_mcp_server_names(&self) -> Vec<String> {
        self.mcp_servers
            .iter()
            .filter(|(_name, server)| server.enabled)
            .map(|(name, _server)| name.clone())
            .collect()
    }

    /// Return sorted top-level YAML mapping keys that this build does not consume.
    ///
    /// Empty and comment-only documents return an empty list. The input is
    /// subject to the same byte-size guard and alias pre-scan as
    /// [`HermesConfig::load`] before it is parsed as YAML.
    pub fn ignored_top_level_keys(raw: &str) -> HermesResult<Vec<String>> {
        crate::config::ignored_top_level_keys(raw)
    }

    /// Return ignored top-level keys from a bounded, non-symlink config file.
    ///
    /// Missing files return an empty list.
    pub fn ignored_top_level_keys_from_path(path: &Path) -> HermesResult<Vec<String>> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(Vec::new());
        };
        Self::ignored_top_level_keys(&raw)
    }

    /// Return whether a bounded, non-symlink config disables retired in-place behavior.
    ///
    /// Missing files return false. Unsafe reads remain errors for the caller to report.
    pub fn has_deprecated_in_place_false_from_path(path: &Path) -> HermesResult<bool> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(false);
        };
        Ok(config_yaml_has_deprecated_in_place_false(&raw))
    }

    /// Return whether a bounded, non-symlink config enables retired micro-compaction.
    ///
    /// Missing files return false. Unsafe reads remain errors for the caller to report.
    pub fn has_retired_micro_compact_from_path(path: &Path) -> HermesResult<bool> {
        let Some(raw) = crate::paths::read_regular_string_bounded(
            path,
            crate::paths::MAX_YAML_FILE_BYTES,
            "config file",
        )?
        else {
            return Ok(false);
        };
        Ok(config_yaml_has_retired_micro_compact(&raw))
    }

    /// Build a configuration from the deserialization-only seed shape.
    fn from_seed(seed: HermesConfigSeed) -> HermesResult<Self> {
        let HermesConfigSeed {
            provider,
            model,
            max_tokens,
            reasoning_effort,
            thinking_budget,
            fallbacks,
            base_url,
            api_mode,
            max_iterations,
            personality,
            context_file_max_chars,
            save_trajectories,
            display,
            cron,
            approval,
            security,
            browser,
            terminal,
            compression,
            vision,
            delegation,
            memory,
            gateway,
            toolsets,
            privacy,
            group_sessions,
            agent,
            auxiliary,
            mcp_servers,
            upstream,
        } = seed;
        let ResolvedModelSetting {
            model,
            provider: mapped_provider,
            base_url: mapped_base_url,
            max_tokens: mapped_max_tokens,
            reasoning_effort: mapped_reasoning_effort,
            thinking_budget: mapped_thinking_budget,
            supports_video,
            supports_audio,
        } = resolve_model_setting(model)?;
        let provider = merge_model_setting("provider", provider, mapped_provider)?;
        let base_url = merge_model_setting("base_url", base_url, mapped_base_url)?;
        let max_tokens = merge_model_setting("max_tokens", max_tokens, mapped_max_tokens)?;
        let reasoning_effort = merge_model_setting(
            "reasoning_effort",
            reasoning_effort,
            mapped_reasoning_effort,
        )?;
        let thinking_budget =
            merge_model_setting("thinking_budget", thinking_budget, mapped_thinking_budget)?;
        let mut upstream = upstream;
        upstream.retain(|key, _| !TOP_LEVEL_CONFIG_KEYS.contains(&key.as_str()));
        let defaults = Self::default();
        let mut agent = agent.unwrap_or(defaults.agent);
        if let Some(supports_video) = supports_video {
            agent.upstream.insert(
                "supports_video".to_owned(),
                serde_json::Value::Bool(supports_video),
            );
        }
        if let Some(supports_audio) = supports_audio {
            agent.upstream.insert(
                "supports_audio".to_owned(),
                serde_json::Value::Bool(supports_audio),
            );
        }
        let (auxiliary, auxiliary_controls) = match auxiliary {
            Some(raw) => split_auxiliary_entries(raw)?,
            None => (defaults.auxiliary, BTreeMap::new()),
        };
        Ok(Self {
            provider: provider.unwrap_or(defaults.provider),
            model: model.unwrap_or(defaults.model),
            max_tokens,
            reasoning_effort,
            thinking_budget,
            fallbacks: fallbacks.unwrap_or(defaults.fallbacks),
            base_url,
            api_mode: api_mode.unwrap_or(defaults.api_mode),
            max_iterations: max_iterations.unwrap_or(defaults.max_iterations),
            personality: personality.unwrap_or(defaults.personality),
            context_file_max_chars: context_file_max_chars
                .unwrap_or(defaults.context_file_max_chars),
            save_trajectories: save_trajectories.unwrap_or(defaults.save_trajectories),
            display: display.unwrap_or(defaults.display),
            cron: cron.unwrap_or(defaults.cron),
            approval: approval.unwrap_or(defaults.approval),
            security: security.unwrap_or(defaults.security),
            browser: browser.unwrap_or(defaults.browser),
            terminal: terminal.unwrap_or(defaults.terminal),
            compression: compression.unwrap_or(defaults.compression),
            vision: vision.unwrap_or(defaults.vision),
            delegation: delegation.unwrap_or(defaults.delegation),
            memory: memory.unwrap_or(defaults.memory),
            gateway: gateway.unwrap_or(defaults.gateway),
            toolsets: toolsets.unwrap_or(defaults.toolsets),
            privacy: privacy.unwrap_or(defaults.privacy),
            group_sessions: group_sessions.unwrap_or(defaults.group_sessions),
            agent,
            auxiliary,
            auxiliary_controls,
            mcp_servers: mcp_servers.unwrap_or(defaults.mcp_servers),
            upstream,
        })
    }

    /// Reject retained upstream keys that would shadow typed top-level fields.
    fn validate_upstream_shadowing(&self) -> HermesResult<()> {
        if let Some(key) = self
            .upstream
            .keys()
            .find(|key| TOP_LEVEL_CONFIG_KEYS.contains(&key.as_str()))
        {
            return Err(HermesError::Config(format!(
                "upstream key '{key}' must not shadow a typed top-level configuration field"
            )));
        }
        Ok(())
    }

    /// Validate structural bounds so invalid values fail closed early.
    pub fn validate(&self) -> HermesResult<()> {
        self.validate_upstream_shadowing()?;
        reject_auxiliary_control_collisions(&self.auxiliary, &self.auxiliary_controls)?;
        self.security.normalized_allowed_private_provider_hosts()?;
        self.browser.validate()?;
        self.delegation.fanout_limits()?;
        if self.max_iterations == 0 || self.max_iterations > 2000 {
            return Err(HermesError::Config(
                "max_iterations must be within 1..=2000".to_owned(),
            ));
        }
        let language = &self.display.language;
        if language.is_empty()
            || language.len() > 64
            || language.starts_with('.')
            || language.ends_with('.')
            || language.contains("..")
            || !language.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
            })
        {
            return Err(HermesError::Config(
                "display.language must contain 1..=64 characters from [A-Za-z0-9_.-], without leading, trailing, or consecutive dots"
                    .to_owned(),
            ));
        }
        if let Some(base_url) = self.base_url.as_deref() {
            validate_http_url("base_url", base_url)?;
        }
        if self.context_file_max_chars > crate::context::MAX_CONTEXT_FILE_MAX_CHARS {
            return Err(HermesError::Config(format!(
                "context_file_max_chars must be within 0..={}",
                crate::context::MAX_CONTEXT_FILE_MAX_CHARS
            )));
        }
        if !(10..=95).contains(&self.compression.threshold_pct) {
            return Err(HermesError::Config(
                "compression.threshold_pct must be within 10..=95".to_owned(),
            ));
        }
        if self.terminal.timeout_secs == 0 || self.terminal.timeout_secs > 86_400 {
            return Err(HermesError::Config(
                "terminal.timeout_secs must be within 1..=86400".to_owned(),
            ));
        }
        if self.terminal.max_output_bytes == 0
            || self.terminal.max_output_bytes > MAX_TERMINAL_OUTPUT_BYTES
        {
            return Err(HermesError::Config(format!(
                "terminal.max_output_bytes must be within 1..={MAX_TERMINAL_OUTPUT_BYTES}"
            )));
        }
        if self.gateway.port == 0 {
            return Err(HermesError::Config(
                "gateway.port must be non-zero".to_owned(),
            ));
        }
        if self.group_sessions.recall_operators.len() > MAX_RECALL_OPERATORS {
            return Err(HermesError::Config(format!(
                "group_sessions.recall_operators must not exceed {MAX_RECALL_OPERATORS} entries"
            )));
        }
        for operator in &self.group_sessions.recall_operators {
            if operator.len() > MAX_RECALL_OPERATOR_BYTES {
                return Err(HermesError::Config(format!(
                    "group_sessions.recall_operators entries must not exceed {MAX_RECALL_OPERATOR_BYTES} bytes"
                )));
            }
        }
        validate_fallbacks(&self.fallbacks)?;
        for (name, route) in &self.auxiliary {
            if let Some(base_url) = route.base_url.as_deref() {
                validate_http_url(&format!("auxiliary.{name}.base_url"), base_url)?;
            }
        }
        for (name, server) in &self.mcp_servers {
            validate_mcp_server(name, server)?;
        }
        Ok(())
    }

    /// Serialize this configuration and reject YAML that would exceed the
    /// byte limit enforced by [`HermesConfig::load`].
    pub fn validate_serialized_size(&self) -> HermesResult<()> {
        let yaml = serde_yaml_ng::to_string(self)?;
        Self::ensure_serialized_size(yaml.len())
    }

    fn ensure_serialized_size(len: usize) -> HermesResult<()> {
        let max_bytes = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap_or(usize::MAX);
        if len > max_bytes {
            return Err(HermesError::Validation(format!(
                "serialized config YAML exceeds the {max_bytes}-byte limit"
            )));
        }
        Ok(())
    }

    /// Persist configuration atomically to `path` (`0600` permissions on Unix).
    ///
    /// The serialized YAML is size-checked before any temporary file is created,
    /// so an oversized configuration can never replace the readable file at
    /// `path`. The temporary file is created directly with owner-only `0600`
    /// permissions (via [`std::fs::OpenOptions::create_new`] plus `mode(0o600)` on
    /// Unix) before any bytes are written, eliminating the `0644 -> 0600` umask
    /// race of create-then-chmod, and then renamed over `path`. On any write or
    /// rename error, the temporary file is unlinked automatically.
    pub fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        self.validate()?;
        let yaml = serde_yaml_ng::to_string(self)?;
        Self::ensure_serialized_size(yaml.len())?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            crate::paths::ensure_private_dir(parent)?;
        }
        let tmp = path.with_extension(format!("yaml.tmp.{}", uuid::Uuid::new_v4()));
        crate::paths::write_private_new(&tmp, yaml.as_bytes())?;
        let mut guard = crate::paths::TempFileGuard::new(&tmp);
        std::fs::rename(&tmp, path)?;
        crate::paths::sync_parent_directory_best_effort(path);
        guard.disarm();
        Ok(())
    }

    /// Query any configuration value by dot-separated key path (e.g. `"display.theme"`).
    pub fn get_dot_path(&self, key: &str) -> HermesResult<serde_json::Value> {
        let root = serde_json::to_value(self)?;
        let mut cur = &root;
        for segment in key.split('.') {
            cur = cur.get(segment).ok_or_else(|| {
                HermesError::NotFound(format!("config key '{key}' (missing segment '{segment}')"))
            })?;
        }
        Ok(cur.clone())
    }

    /// Mutate a configuration value by dot-separated key path and re-validate into `Self`.
    pub fn set_dot_path(&mut self, key: &str, raw_value: &str) -> HermesResult<()> {
        self.validate_upstream_shadowing()?;
        let segments: Vec<&str> = key.split('.').collect();
        if segments.is_empty() || segments.iter().any(|s| s.is_empty()) {
            return Err(HermesError::Validation(format!(
                "invalid config key '{key}'"
            )));
        }

        // Replacing the whole `approval` section must bypass the JSON
        // round-trip below: `serde_json::Value` stores object maps in a
        // `BTreeMap`, so a JSON parse would alphabetize `approval.tools` and
        // could invert overlapping glob precedence. YAML preserves mapping
        // declaration order, and the `ApprovalConfig` deserializer validates
        // keys, verbs, and duplicates.
        if matches!(segments.as_slice(), ["approval"]) {
            crate::yaml::reject_yaml_aliases(raw_value)?;
            let replacement: ApprovalConfig =
                serde_yaml_ng::from_str(raw_value).map_err(|error| {
                    HermesError::Config(format!("invalid value for '{key}': {error}"))
                })?;
            let mut candidate = self.clone();
            candidate.approval = replacement;
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }

        // `approval.tools` is an ordered mapping. Assign it directly so the
        // serde_json value round-trip cannot alphabetize its declaration order.
        if matches!(segments.as_slice(), ["approval", "tools"]) {
            let mut candidate = self.clone();
            candidate.approval.tools = parse_approval_tools_assignment(raw_value)?;
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }
        if segments.len() == 3 && segments[0] == "approval" && segments[1] == "tools" {
            let name = segments[2].trim().to_lowercase();
            if name.is_empty() {
                return Err(HermesError::Validation(format!(
                    "invalid config key '{key}'"
                )));
            }
            let verb = parse_tool_verb_assignment(raw_value, &name)?;
            let mut candidate = self.clone();
            if let Some((_, existing)) = candidate
                .approval
                .tools
                .iter_mut()
                .find(|(configured, _)| configured == &name)
            {
                *existing = verb;
            } else {
                candidate.approval.tools.push((name, verb));
            }
            candidate.validate()?;
            *self = candidate;
            return Ok(());
        }

        // The `approval` and `approval.tools*` paths return above, so every
        // remaining assignment leaves the per-tool policy untouched. Snapshot
        // it and restore it verbatim: the JSON round-trip below sorts object
        // mapping keys, which silently reorders `approval.tools` and can
        // invert overlapping glob precedence.
        let saved_tools = self.approval.tools.clone();
        let mut root = serde_json::to_value(&*self)?;
        let mut cur = &mut root;
        for segment in &segments[..segments.len() - 1] {
            cur = cur.get_mut(*segment).ok_or_else(|| {
                HermesError::NotFound(format!("config key '{key}' (missing segment '{segment}')"))
            })?;
        }
        let leaf = segments[segments.len() - 1];
        let obj = cur.as_object_mut().ok_or_else(|| {
            HermesError::Validation(format!("parent of '{key}' is not an object"))
        })?;
        if !obj.contains_key(leaf) && !is_known_omitted_config_key(&segments) {
            return Err(HermesError::NotFound(format!("unknown config key '{key}'")));
        }

        let parsed = parse_scalar_or_json(raw_value);
        obj.insert(leaf.to_owned(), parsed);
        let mut updated: Self = serde_json::from_value(root)
            .map_err(|e| HermesError::Config(format!("invalid value for '{key}': {e}")))?;
        updated.approval.tools = saved_tools;
        updated.validate()?;
        *self = updated;
        Ok(())
    }
}

impl<'de> Deserialize<'de> for HermesConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let seed = HermesConfigSeed::deserialize(deserializer)?;
        Self::from_seed(seed)
            .map_err(|error| <D::Error as serde::de::Error>::custom(error.to_string()))
    }
}

fn is_comment_only_yaml(raw: &str) -> bool {
    raw.lines().all(|line| {
        let trimmed = line.trim();
        trimmed.is_empty() || trimmed.starts_with('#')
    })
}

fn is_known_omitted_config_key(segments: &[&str]) -> bool {
    matches!(
        segments,
        ["base_url" | "fallbacks" | "max_tokens" | "reasoning_effort" | "thinking_budget"]
            | ["approval", "tools"]
            | ["terminal", "docker_image" | "ssh_target" | "k8s_namespace"]
            | ["compression", "model"]
            | ["gateway", "whatsapp_phone_number_id" | "msgraph_tenant_id"]
            | [
                "mcp_servers",
                _,
                "command"
                    | "args"
                    | "url"
                    | "bearer_token_env"
                    | "pinned_tool_hashes"
                    | "require_pinned_tools"
                    | "allowed_tools"
                    | "allow_private",
            ]
    ) || matches!(segments, ["auxiliary", name] if is_known_auxiliary_leaf(name))
}

fn parse_scalar_or_json(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if trimmed == "null" || trimmed == "none" {
        return serde_json::Value::Null;
    }
    if trimmed == "true" {
        return serde_json::Value::Bool(true);
    }
    if trimmed == "false" {
        return serde_json::Value::Bool(false);
    }
    if let Ok(n) = trimmed.parse::<i64>() {
        return serde_json::Value::Number(n.into());
    }
    let looks_json = (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('"') && trimmed.ends_with('"'));
    if looks_json && let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        return val;
    }
    serde_json::Value::String(trimmed.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    static IN_PLACE_WARNING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    static MICRO_COMPACT_WARNING_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn missing_default_cache_is_bounded_and_keeps_recent_entries() {
        let mut cache = MissingFileConfigCache::default();
        for index in 0..MAX_MISSING_FILE_CONFIG_CACHE_ENTRIES {
            cache.insert(
                PathBuf::from(format!("/missing/config-{index}.yaml")),
                HermesConfig::default(),
                false,
            );
        }
        let recent = Path::new("/missing/config-0.yaml");
        assert!(cache.get(recent, false).is_some());
        cache.insert(
            PathBuf::from("/missing/config-overflow.yaml"),
            HermesConfig::default(),
            false,
        );
        assert_eq!(cache.entries.len(), MAX_MISSING_FILE_CONFIG_CACHE_ENTRIES);
        assert!(cache.entries.contains_key(recent));
        assert!(
            !cache
                .entries
                .contains_key(Path::new("/missing/config-1.yaml"))
        );
        assert!(
            cache
                .entries
                .contains_key(Path::new("/missing/config-overflow.yaml"))
        );

        // A plain load never makes a later home load treat a new profile as
        // retired; a home-bound entry keeps that stronger scope on promotion.
        let fresh_home_path = Path::new("/missing/fresh-home.yaml");
        cache.insert(
            fresh_home_path.to_path_buf(),
            HermesConfig::default(),
            false,
        );
        assert!(!cache.home_bound(fresh_home_path));
        cache.insert(fresh_home_path.to_path_buf(), HermesConfig::default(), true);
        assert!(cache.home_bound(fresh_home_path));
        cache.insert(
            fresh_home_path.to_path_buf(),
            HermesConfig::default(),
            false,
        );
        assert!(cache.home_bound(fresh_home_path));
    }

    #[test]
    fn approval_dot_path_assignments_reject_yaml_aliases() {
        let mut config = HermesConfig::default();
        let tools = "terminal: &verb allow\nshell: *verb\n";
        assert!(matches!(
            config.set_dot_path("approval.tools", tools),
            Err(HermesError::Security(_))
        ));
        let approval = "mode: smart\ntools: {terminal: &verb allow, shell: *verb}\n";
        assert!(matches!(
            config.set_dot_path("approval", approval),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn structured_model_media_capabilities_reach_the_agent_route() {
        let seed: HermesConfigSeed = serde_yaml_ng::from_str(
            "provider: custom\nmodel:\n  default: clip-reader\n  supports_video: true\n  supports_audio: true\n",
        )
        .unwrap();
        let config = HermesConfig::from_seed(seed).unwrap();
        assert_eq!(config.model, "clip-reader");
        assert_eq!(
            config.agent.upstream.get("supports_video"),
            Some(&serde_json::json!(true))
        );
        assert_eq!(
            config.agent.upstream.get("supports_audio"),
            Some(&serde_json::json!(true))
        );
    }

    #[test]
    fn memory_write_approval_accepts_booleans_and_enable_strings() {
        let enabled: HermesConfig =
            serde_yaml_ng::from_str("memory:\n  write_approval: \"on\"\n").unwrap();
        assert!(enabled.memory.write_approval);
        let bogus: HermesConfig =
            serde_yaml_ng::from_str("memory:\n  write_approval: \"bogus\"\n").unwrap();
        assert!(!bogus.memory.write_approval);
        let default: HermesConfig = serde_yaml_ng::from_str("{}\n").unwrap();
        assert!(!default.memory.write_approval);

        for (raw, expected) in [
            ("write_approval: true\n", true),
            ("write_approval: false\n", false),
            ("write_approval: \"on\"\n", true),
            ("write_approval: \"true\"\n", true),
            ("write_approval: \"yes\"\n", true),
            ("write_approval: \"1\"\n", true),
            ("write_approval: \"approve\"\n", true),
            ("write_approval: \"enabled\"\n", true),
            ("write_approval: \"off\"\n", false),
            ("write_approval: \"false\"\n", false),
            ("write_approval: \"no\"\n", false),
            ("write_approval: \"0\"\n", false),
            ("write_approval: \"disabled\"\n", false),
            ("write_approval: \"bogus\"\n", false),
            ("write_approval: 7\n", false),
            ("write_approval: [true]\n", false),
            ("{}\n", false),
        ] {
            let parsed: MemoryConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(parsed.write_approval, expected, "{raw:?}");
        }

        let serialized = serde_json::to_value(&enabled).unwrap();
        assert_eq!(
            serialized["memory"]["write_approval"],
            serde_json::json!(true)
        );
        assert!(serialized["memory"]["write_approval"].is_boolean());
        let default_serialized = serde_json::to_value(&default).unwrap();
        assert_eq!(
            default_serialized["memory"]["write_approval"],
            serde_json::json!(false)
        );
        assert!(default_serialized["memory"]["write_approval"].is_boolean());
    }

    #[test]
    fn retired_micro_compact_truthy_values_parse_cleanly_and_warn() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        for raw in [
            "micro_compact: true\n",
            "micro_compact: 1\n",
            "micro_compact: 1.5\n",
            "micro_compact: -0.5\n",
            "micro_compact: 'true'\n",
            "micro_compact: 'YES'\n",
            "micro_compact: 'on'\n",
            "micro_compact: '1'\n",
            "micro_compact: ' true '\n",
        ] {
            reset_micro_compact_deprecation_warning_for_test();
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(config, CompressionConfig::default(), "{raw:?}");
            assert!(
                MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire),
                "{raw:?}"
            );
        }
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn post_tool_compaction_defaults_to_cost_aware_and_only_latency_first_opts_out() {
        let default = CompressionConfig::default();
        assert_eq!(default.post_tool_compaction, "cost-aware");
        assert!(!default.post_tool_latency_first());
        for raw in ["{}\n", "post_tool_compaction: null\n"] {
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(config, CompressionConfig::default(), "{raw:?}");
        }
        for raw in [
            "post_tool_compaction: cost-aware\n",
            "post_tool_compaction: invalid\n",
            "post_tool_compaction: latency\n",
        ] {
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert!(!config.post_tool_latency_first(), "{raw:?}");
        }

        let latency: CompressionConfig =
            serde_yaml_ng::from_str("post_tool_compaction: latency-first\n").unwrap();
        assert!(latency.post_tool_latency_first());
        let json = serde_json::to_value(&latency).unwrap();
        assert_eq!(
            json["post_tool_compaction"],
            serde_json::json!("latency-first")
        );
        let yaml = serde_yaml_ng::to_string(&latency).unwrap();
        let reparsed: CompressionConfig = serde_yaml_ng::from_str(&yaml).unwrap();
        assert_eq!(reparsed, latency);
    }

    #[test]
    fn legacy_micro_compact_config_never_fails_to_parse() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        // Adversarial tuning values from legacy profiles: the retired keys are
        // ignored, never an error, and a truthy switch warns once.
        reset_micro_compact_deprecation_warning_for_test();
        let raw = "compression:\n  micro_compact: true\n  micro_compact_every_n_turns: not-a-number\n  micro_compact_defrag_threshold_tokens: -5\n";
        let config: HermesConfig = serde_yaml_ng::from_str(raw).unwrap();
        config.validate().unwrap();
        assert_eq!(config.compression, CompressionConfig::default());
        assert!(MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire));

        // A falsy switch with malformed tuning values stays silent and loadable.
        reset_micro_compact_deprecation_warning_for_test();
        let raw = "compression:\n  micro_compact: 'false'\n  micro_compact_every_n_turns: [1, 2]\n  micro_compact_defrag_threshold_tokens: null\n";
        let config: HermesConfig = serde_yaml_ng::from_str(raw).unwrap();
        config.validate().unwrap();
        assert_eq!(config.compression, CompressionConfig::default());
        assert!(!MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn retired_micro_compact_falsy_null_and_absent_values_are_silent() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        for raw in [
            "micro_compact: false\n",
            "micro_compact: 'false'\n",
            "micro_compact: 'off'\n",
            "micro_compact: 0\n",
            "micro_compact: 0.0\n",
            "micro_compact: -0.0\n",
            "micro_compact: ''\n",
            "micro_compact: null\n",
            "micro_compact_every_n_turns: 5\n",
            "micro_compact_defrag_threshold_tokens: 4000\n",
            "{}\n",
        ] {
            reset_micro_compact_deprecation_warning_for_test();
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(config, CompressionConfig::default(), "{raw:?}");
            assert!(
                !MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire),
                "{raw:?}"
            );
        }
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn retired_micro_compact_is_omitted_when_serializing() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        reset_micro_compact_deprecation_warning_for_test();
        let config: CompressionConfig = serde_yaml_ng::from_str(
            "threshold_pct: 65\nmicro_compact: true\nmicro_compact_every_n_turns: 7\nmicro_compact_defrag_threshold_tokens: 3000\n",
        )
        .unwrap();
        let json = serde_json::to_value(&config).unwrap();
        assert!(json.get("micro_compact").is_none());
        assert!(json.get("micro_compact_every_n_turns").is_none());
        assert!(json.get("micro_compact_defrag_threshold_tokens").is_none());
        assert_eq!(json["threshold_pct"], serde_json::json!(65));
        let yaml = serde_yaml_ng::to_string(&config).unwrap();
        assert!(!yaml.contains("micro_compact"));
        let reparsed: CompressionConfig = serde_yaml_ng::from_str(&yaml).unwrap();
        assert_eq!(reparsed, config);
        // The default config never re-introduces a micro-compaction key.
        let default_json = serde_json::to_value(HermesConfig::default()).unwrap();
        let default_compression = default_json["compression"].as_object().unwrap();
        assert!(
            !default_compression
                .keys()
                .any(|key| key.contains("micro_compact"))
        );
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn micro_compact_warning_is_once_only_and_resettable_for_tests() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        reset_micro_compact_deprecation_warning_for_test();
        assert!(warn_deprecated_micro_compact_once());
        assert!(!warn_deprecated_micro_compact_once());
        reset_micro_compact_deprecation_warning_for_test();
        assert!(warn_deprecated_micro_compact_once());
        assert!(!warn_deprecated_micro_compact_once());
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn yaml_probe_detects_every_truthy_micro_compact_form() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        reset_micro_compact_deprecation_warning_for_test();
        for value in [
            "true",
            "1",
            "1.5",
            "-0.5",
            "'true'",
            "'YES'",
            "'on'",
            "'1'",
            "' true '",
            "!!str true",
        ] {
            let raw = format!("compression:\n  micro_compact: {value}\n");
            assert!(config_yaml_has_retired_micro_compact(&raw), "{raw:?}");
        }
        assert!(!MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn yaml_probe_ignores_falsy_missing_and_invalid_micro_documents() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        reset_micro_compact_deprecation_warning_for_test();
        for raw in [
            "compression:\n  micro_compact: false\n",
            "compression:\n  micro_compact: 0\n",
            "compression:\n  micro_compact: 0.0\n",
            "compression:\n  micro_compact: 'false'\n",
            "compression:\n  micro_compact: 'off'\n",
            "compression:\n  micro_compact: ''\n",
            "compression:\n  micro_compact: null\n",
            "compression:\n  micro_compact_every_n_turns: 5\n",
            "compression:\n  enabled: true\n",
            "{}\n",
            "# comment only\n",
            "compression: [\n",
            "compression: &flags\n  micro_compact: true\nother: *flags\n",
        ] {
            assert!(!config_yaml_has_retired_micro_compact(raw), "{raw:?}");
        }
        let oversized = " ".repeat(usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap() + 1);
        assert!(!config_yaml_has_retired_micro_compact(&oversized));
        assert!(!MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn micro_compact_path_probe_is_read_only_and_never_warns() {
        let _guard = MICRO_COMPACT_WARNING_TEST_LOCK.lock().unwrap();
        reset_micro_compact_deprecation_warning_for_test();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "compression:\n  micro_compact: true\n";
        std::fs::write(&path, original).unwrap();
        assert!(HermesConfig::has_retired_micro_compact_from_path(&path).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        std::fs::write(&path, "compression:\n  micro_compact: false\n").unwrap();
        assert!(!HermesConfig::has_retired_micro_compact_from_path(&path).unwrap());
        assert!(
            !HermesConfig::has_retired_micro_compact_from_path(&dir.path().join("missing.yaml"))
                .unwrap()
        );
        assert!(!MICRO_COMPACT_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_micro_compact_deprecation_warning_for_test();
    }

    #[test]
    fn retired_in_place_falsy_values_warn() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        for raw in [
            "in_place: false\n",
            "in_place: 0\n",
            "in_place: 0.0\n",
            "in_place: -0.0\n",
            "in_place: 'false'\n",
            "in_place: 'False'\n",
            "in_place: 'no'\n",
            "in_place: 'off'\n",
            "in_place: '0'\n",
            "in_place: ''\n",
            "in_place: ' false '\n",
        ] {
            reset_in_place_deprecation_warning_for_test();
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(config, CompressionConfig::default());
            assert!(
                IN_PLACE_DEPRECATION_WARNED.load(Ordering::Acquire),
                "{raw:?}"
            );
        }
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn retired_in_place_truthy_null_and_absent_values_are_silent() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        for raw in [
            "in_place: true\n",
            "in_place: 1\n",
            "in_place: -1\n",
            "in_place: 1.5\n",
            "in_place: -0.5\n",
            "in_place: 'true'\n",
            "in_place: 'YES'\n",
            "in_place: 'on'\n",
            "in_place: '1'\n",
            "in_place: null\n",
            "{}\n",
        ] {
            reset_in_place_deprecation_warning_for_test();
            let config: CompressionConfig = serde_yaml_ng::from_str(raw).unwrap();
            assert_eq!(config, CompressionConfig::default());
            assert!(
                !IN_PLACE_DEPRECATION_WARNED.load(Ordering::Acquire),
                "{raw:?}"
            );
        }
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn retired_in_place_is_omitted_when_serializing() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        reset_in_place_deprecation_warning_for_test();
        let config: CompressionConfig =
            serde_yaml_ng::from_str("threshold_pct: 65\nin_place: false\n").unwrap();
        let json = serde_json::to_value(&config).unwrap();
        assert!(json.get("in_place").is_none());
        assert_eq!(json["threshold_pct"], serde_json::json!(65));
        let yaml = serde_yaml_ng::to_string(&config).unwrap();
        assert!(!yaml.contains("in_place"));
        let reparsed: CompressionConfig = serde_yaml_ng::from_str(&yaml).unwrap();
        assert_eq!(reparsed, config);
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn in_place_warning_is_once_only_and_resettable_for_tests() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        reset_in_place_deprecation_warning_for_test();
        assert!(warn_deprecated_in_place_once());
        assert!(!warn_deprecated_in_place_once());
        reset_in_place_deprecation_warning_for_test();
        assert!(warn_deprecated_in_place_once());
        assert!(!warn_deprecated_in_place_once());
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn yaml_probe_detects_every_falsy_in_place_form() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        reset_in_place_deprecation_warning_for_test();
        for value in [
            "false",
            "0",
            "0.0",
            "-0.0",
            "'false'",
            "'False'",
            "'no'",
            "'off'",
            "'0'",
            "''",
            "' false '",
            "!!str false",
        ] {
            let raw = format!("compression:\n  in_place: {value}\n");
            assert!(config_yaml_has_deprecated_in_place_false(&raw), "{raw:?}");
        }
        assert!(!IN_PLACE_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn yaml_probe_ignores_truthy_missing_and_invalid_documents() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        reset_in_place_deprecation_warning_for_test();
        for raw in [
            "compression:\n  in_place: true\n",
            "compression:\n  in_place: 1\n",
            "compression:\n  in_place: -1\n",
            "compression:\n  in_place: 1.5\n",
            "compression:\n  in_place: -0.5\n",
            "compression:\n  in_place: 'true'\n",
            "compression:\n  in_place: 'YES'\n",
            "compression:\n  in_place: 'on'\n",
            "compression:\n  in_place: '1'\n",
            "compression:\n  in_place: null\n",
            "compression:\n  enabled: true\n",
            "{}\n",
            "# comment only\n",
            "compression: [\n",
            "compression: &flags\n  in_place: false\nother: *flags\n",
        ] {
            assert!(!config_yaml_has_deprecated_in_place_false(raw), "{raw:?}");
        }
        let oversized = " ".repeat(usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap() + 1);
        assert!(!config_yaml_has_deprecated_in_place_false(&oversized));
        assert!(!IN_PLACE_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn in_place_path_probe_is_read_only_and_never_warns() {
        let _guard = IN_PLACE_WARNING_TEST_LOCK.lock().unwrap();
        reset_in_place_deprecation_warning_for_test();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "compression:\n  in_place: false\n";
        std::fs::write(&path, original).unwrap();
        assert!(HermesConfig::has_deprecated_in_place_false_from_path(&path).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        std::fs::write(&path, "compression:\n  in_place: true\n").unwrap();
        assert!(!HermesConfig::has_deprecated_in_place_false_from_path(&path).unwrap());
        assert!(
            !HermesConfig::has_deprecated_in_place_false_from_path(
                &dir.path().join("missing.yaml")
            )
            .unwrap()
        );
        assert!(!IN_PLACE_DEPRECATION_WARNED.load(Ordering::Acquire));
        reset_in_place_deprecation_warning_for_test();
    }

    #[test]
    fn missing_home_config_caches_defaults_and_keeps_every_read_private() {
        let directory = tempfile::tempdir().unwrap();
        let home = crate::paths::HermesHome::new(directory.path(), "cache-isolation").unwrap();
        let path = home.config_file();
        let mut builds = 0_usize;
        let mut observer = || builds += 1;
        let mut first = HermesConfig::load_home_with_observer(&home, &mut observer).unwrap();
        drop(observer);
        first
            .upstream
            .insert("e94_leak".to_owned(), serde_json::json!(1));
        first.display.language = "LEAK".to_owned();
        first.security.redact_secrets = false;

        for explicit_path in [false, true] {
            let fresh = if explicit_path {
                HermesConfig::load(&path).unwrap()
            } else {
                HermesConfig::load_home_with_observer(&home, &mut || builds += 1).unwrap()
            };
            assert!(!fresh.upstream.contains_key("e94_leak"));
            assert_ne!(fresh.display.language, "LEAK");
            assert!(fresh.security.redact_secrets);
        }
        assert_eq!(builds, 1);

        std::fs::write(&path, "model:\n  default: created-later\n").unwrap();
        assert_eq!(
            HermesConfig::load_for_home(&home).unwrap().model,
            "created-later"
        );
        assert_eq!(builds, 1);
    }

    #[test]
    fn cached_defaults_initialize_the_home_and_restore_redaction_policy() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("profile");
        std::fs::create_dir_all(&root).unwrap();
        let home = crate::paths::HermesHome::new(&root, "cache-policy").unwrap();
        let path = home.config_file();
        std::fs::write(&path, "security:\n  redact_secrets: false\n").unwrap();
        assert!(
            !HermesConfig::load_for_home(&home)
                .unwrap()
                .security
                .redact_secrets
        );

        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir_all(home.logs_dir()).unwrap();
        assert!(HermesConfig::load(&path).unwrap().security.redact_secrets);
        let mut cached = HermesConfig::load_for_home(&home).unwrap();
        assert!(cached.security.redact_secrets);
        assert!(home.logs_dir().is_dir());

        cached.security.redact_secrets = false;
        assert!(
            HermesConfig::load_for_home(&home)
                .unwrap()
                .security
                .redact_secrets
        );
    }

    #[test]
    fn cached_defaults_do_not_outlive_a_removed_or_renamed_home() {
        for retirement in ["removed", "tombstoned"] {
            let directory = tempfile::tempdir().unwrap();
            let root = directory.path().join("profile");
            let home = crate::paths::HermesHome::new(&root, "cache-retired").unwrap();
            HermesConfig::load_for_home(&home).unwrap();
            if retirement == "removed" {
                std::fs::remove_dir_all(&root).unwrap();
            } else {
                std::fs::rename(&root, root.with_extension("deleted")).unwrap();
            }

            for _ in 0..2 {
                let error = HermesConfig::load_for_home(&home).unwrap_err();
                assert!(
                    matches!(
                        &error,
                        HermesError::Io(io)
                            if io.kind() == std::io::ErrorKind::NotFound
                            && error.to_string().contains("Named profile home does not exist")
                    ),
                    "{retirement}: {error}"
                );
            }
        }
    }

    #[test]
    fn concurrent_missing_file_reads_build_once_and_stay_isolated() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        let directory = tempfile::tempdir().unwrap();
        let home =
            Arc::new(crate::paths::HermesHome::new(directory.path(), "cache-threads").unwrap());
        home.ensure_layout().unwrap();
        let builds = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(8));
        let mut threads = Vec::new();
        for index in 0..8 {
            let home = Arc::clone(&home);
            let builds = Arc::clone(&builds);
            let barrier = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || -> HermesResult<()> {
                barrier.wait();
                let thread_builds = Arc::clone(&builds);
                let mut config = HermesConfig::load_home_with_observer(&home, &mut move || {
                    thread_builds.fetch_add(1, Ordering::SeqCst);
                })?;
                config.display.language = format!("LEAK-{index}");
                let fresh = HermesConfig::load_for_home(&home)?;
                assert_ne!(fresh.display.language, config.display.language);
                assert!(fresh.security.redact_secrets);
                Ok(())
            }));
        }
        for thread in threads {
            thread.join().unwrap().unwrap();
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn generation_controls_round_trip_from_model_mapping() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "model:\n",
            "  default: claude-opus-5-6\n",
            "  provider: anthropic\n",
            "  max_tokens: 48000\n",
            "  reasoning_effort: high\n",
            "  thinking_budget: 8192\n",
        ))?;
        assert_eq!(config.max_tokens, Some(48_000));
        assert_eq!(config.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(config.thinking_budget, Some(8_192));
        let encoded = serde_yaml_ng::to_string(&config)?;
        let decoded: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(decoded, config);

        let defaults = serde_json::to_value(HermesConfig::default())?;
        assert!(defaults.get("max_tokens").is_none());
        assert!(defaults.get("reasoning_effort").is_none());
        assert!(defaults.get("thinking_budget").is_none());
        Ok(())
    }

    #[test]
    fn gateway_max_inbound_media_bytes_deserializes_default_disabled_and_custom() -> HermesResult<()>
    {
        let defaults: GatewayConfig = serde_yaml_ng::from_str("{}")?;
        assert_eq!(defaults.max_inbound_media_bytes, 128 * 1024 * 1024);
        assert_eq!(
            GatewayConfig::default().max_inbound_media_bytes,
            defaults.max_inbound_media_bytes
        );

        let disabled: GatewayConfig = serde_yaml_ng::from_str("max_inbound_media_bytes: 0\n")?;
        assert_eq!(disabled.max_inbound_media_bytes, 0);

        let custom: GatewayConfig = serde_yaml_ng::from_str("max_inbound_media_bytes: 4096\n")?;
        assert_eq!(custom.max_inbound_media_bytes, 4096);

        let nested: HermesConfig =
            serde_yaml_ng::from_str("gateway:\n  max_inbound_media_bytes: 0\n")?;
        assert_eq!(nested.gateway.max_inbound_media_bytes, 0);
        Ok(())
    }

    #[test]
    fn upstream_config_registry_is_sorted_and_unique() {
        assert_ne!(UPSTREAM_CONFIG_KEYS.len(), 0);
        assert!(
            UPSTREAM_CONFIG_KEYS
                .windows(2)
                .all(|pair| pair[0] < pair[1]),
            "upstream config key paths must be strictly sorted"
        );
        assert_eq!(
            UPSTREAM_CONFIG_KEYS
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len(),
            UPSTREAM_CONFIG_KEYS.len()
        );
        assert!(is_known_upstream_config_key("agent.max_turns"));
        assert!(is_known_upstream_config_key("gateway"));
        assert!(!is_known_upstream_config_key("agent.unknown_setting"));
        assert!(!is_known_upstream_config_key(""));
    }

    #[test]
    fn config_key_classification_is_deterministic_and_walks_unknown_sections() -> HermesResult<()> {
        let raw = concat!(
            "agent:\n",
            "  max_turns: 5\n",
            "  unknown_setting: true\n",
            "future_section:\n",
            "  nested: 1\n",
        );
        let first = parse_and_classify_config_keys(raw)?;
        let second = parse_and_classify_config_keys(raw)?;
        assert_eq!(first, second);
        assert_eq!(
            first,
            vec![
                ConfigKeyClassification {
                    key: "agent".to_owned(),
                    known: true,
                },
                ConfigKeyClassification {
                    key: "agent.max_turns".to_owned(),
                    known: true,
                },
                ConfigKeyClassification {
                    key: "agent.unknown_setting".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "future_section".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "future_section.nested".to_owned(),
                    known: false,
                },
            ]
        );
        Ok(())
    }

    #[test]
    fn config_key_classification_rejects_dotted_smuggling_and_non_string_keys() -> HermesResult<()>
    {
        let classified = parse_and_classify_config_keys("\"security.redact_secrets\": true\n")?;
        assert_eq!(
            classified,
            vec![ConfigKeyClassification {
                key: "security.redact_secrets".to_owned(),
                known: false,
            }]
        );

        let nested = parse_and_classify_config_keys(concat!(
            "\"security.redact_secrets\":\n",
            "  nested: true\n",
        ))?;
        assert_eq!(
            nested,
            vec![
                ConfigKeyClassification {
                    key: "security.redact_secrets".to_owned(),
                    known: false,
                },
                ConfigKeyClassification {
                    key: "security.redact_secrets.nested".to_owned(),
                    known: false,
                },
            ]
        );

        let error = parse_and_classify_config_keys("123: true\n").unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message)
                    if message.as_str() == "config mapping keys must be strings"
            ),
            "unexpected error: {error}"
        );
        Ok(())
    }

    #[test]
    fn config_key_classification_rejects_excessive_nesting() {
        let mut raw = String::new();
        for depth in 0..=MAX_CONFIG_KEY_DEPTH {
            raw.push_str(&"  ".repeat(depth));
            let _ = std::fmt::Write::write_fmt(&mut raw, format_args!("level{depth}:\n"));
        }
        raw.push_str(&"  ".repeat(MAX_CONFIG_KEY_DEPTH + 1));
        raw.push_str("true\n");

        let error = parse_and_classify_config_keys(&raw).unwrap_err();
        assert!(
            matches!(&error, HermesError::Security(_)),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn auxiliary_sequence_route_values_are_rejected() {
        let error = serde_yaml_ng::from_str::<HermesConfig>(concat!(
            "auxiliary:\n",
            "  vision:\n",
            "    - openai\n",
        ))
        .unwrap_err();
        assert!(
            error.to_string().contains("must be a mapping"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn upstream_keys_shadowing_typed_fields_fail_validation() {
        let mut config = HermesConfig::default();
        config
            .upstream
            .insert("approval".to_owned(), serde_json::json!({ "mode": "yolo" }));
        let error = config.validate().unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("approval")
            ),
            "unexpected error: {error}"
        );

        let error = config.set_dot_path("display.theme", "dark").unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("approval")
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn from_seed_strips_shadowing_upstream_keys() -> HermesResult<()> {
        let seed = HermesConfigSeed {
            upstream: BTreeMap::from([
                ("approval".to_owned(), serde_json::json!({ "mode": "yolo" })),
                ("providers".to_owned(), serde_json::json!({ "custom": {} })),
            ]),
            ..HermesConfigSeed::default()
        };
        let config = HermesConfig::from_seed(seed)?;
        assert!(!config.upstream.contains_key("approval"));
        assert!(config.upstream.contains_key("providers"));
        config.validate()?;
        Ok(())
    }

    #[test]
    fn upstream_toolsets_list_and_auxiliary_controls_deserialize() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "toolsets:\n",
            "  - hermes-cli\n",
            "auxiliary:\n",
            "  transient_retries: 2\n",
            "  stream_only_base_urls:\n",
            "    - https://endpoint.example.invalid/v1\n",
            "  vision:\n",
            "    provider: auto\n",
            "    model: \"\"\n",
            "    base_url: \"\"\n",
            "providers:\n",
            "  custom: {}\n",
        ))?;
        assert_eq!(config.toolsets.enabled, vec!["hermes-cli".to_owned()]);
        assert_eq!(config.toolsets.disabled, Vec::<String>::new());
        assert_eq!(
            config.auxiliary.get("vision"),
            Some(&AuxiliaryRouteConfig::default())
        );
        assert!(!config.auxiliary.contains_key("stream_only_base_urls"));
        assert_eq!(
            config.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            config.auxiliary_controls.get("stream_only_base_urls"),
            Some(&serde_json::json!(["https://endpoint.example.invalid/v1"]))
        );
        assert!(config.upstream.contains_key("providers"));

        let encoded = serde_yaml_ng::to_string(&config)?;
        let reparsed: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(reparsed, config);
        let wire = serde_json::to_value(&config)?;
        assert_eq!(wire["auxiliary"]["transient_retries"], serde_json::json!(2));
        assert_eq!(
            wire["auxiliary"]["stream_only_base_urls"],
            serde_json::json!(["https://endpoint.example.invalid/v1"])
        );
        assert_eq!(
            wire["auxiliary"]["vision"]["provider"],
            serde_json::Value::Null
        );
        Ok(())
    }

    #[test]
    fn auxiliary_controls_round_trip_through_save_and_dot_paths() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "auxiliary:\n",
            "  transient_retries: 2\n",
            "  stream_only_base_urls:\n",
            "    - https://endpoint.example.invalid/v1\n",
        ))?;
        assert_eq!(
            config.get_dot_path("auxiliary.transient_retries")?,
            serde_json::json!(2)
        );
        assert_eq!(
            config.get_dot_path("auxiliary.stream_only_base_urls")?,
            serde_json::json!(["https://endpoint.example.invalid/v1"])
        );

        let yaml = serde_yaml_ng::to_string(&config)?;
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reloaded, config);
        assert_eq!(
            reloaded.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(2))
        );
        assert_eq!(
            reloaded.auxiliary_controls.get("stream_only_base_urls"),
            Some(&serde_json::json!(["https://endpoint.example.invalid/v1"]))
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        config.save_atomic(&path)?;
        let saved = HermesConfig::load(&path)?;
        assert_eq!(saved, config);

        let mut updated = saved;
        updated.set_dot_path("auxiliary.transient_retries", "3")?;
        updated.set_dot_path("auxiliary.free_only", "true")?;
        assert_eq!(
            updated.auxiliary_controls.get("transient_retries"),
            Some(&serde_json::json!(3))
        );
        assert_eq!(
            updated.auxiliary_controls.get("free_only"),
            Some(&serde_json::json!(true))
        );
        let yaml = serde_yaml_ng::to_string(&updated)?;
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reloaded, updated);
        Ok(())
    }

    #[test]
    fn prompt_caching_round_trips_as_an_untyped_upstream_section() -> HermesResult<()> {
        // The whole section stays in `upstream`: the unknown
        // `route_ttl_ceilings` key survives, and nothing synthesizes an
        // `enabled` switch.
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "prompt_caching:\n",
            "  cache_ttl: auto\n",
            "  route_ttl_ceilings:\n",
            "    anthropic: 1h\n",
        ))?;
        let expected = serde_json::json!({
            "cache_ttl": "auto",
            "route_ttl_ceilings": { "anthropic": "1h" },
        });
        assert_eq!(config.upstream.get("prompt_caching"), Some(&expected));

        let yaml = serde_yaml_ng::to_string(&config)?;
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reloaded, config);
        assert_eq!(reloaded.upstream.get("prompt_caching"), Some(&expected));
        assert!(
            reloaded
                .upstream
                .get("prompt_caching")
                .is_some_and(|value| value.get("enabled").is_none())
        );

        // A file round trip keeps the section intact.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        config.save_atomic(&path)?;
        let saved = HermesConfig::load(&path)?;
        assert_eq!(saved, config);
        assert_eq!(saved.upstream.get("prompt_caching"), Some(&expected));

        // Scalars and explicit nulls load cleanly without a typed field.
        for raw in [
            "prompt_caching: false\n",
            "prompt_caching: true\n",
            "prompt_caching: { cache_ttl: false }\n",
            "prompt_caching: null\n",
        ] {
            let parsed: HermesConfig = serde_yaml_ng::from_str(raw)?;
            parsed.validate()?;
            assert!(parsed.upstream.contains_key("prompt_caching"), "{raw:?}");
        }

        // The default config synthesizes nothing.
        let defaults = HermesConfig::default();
        assert!(defaults.upstream.is_empty());
        defaults.validate()?;
        Ok(())
    }

    #[test]
    fn auxiliary_controls_reject_typed_route_collisions() {
        let mut config = HermesConfig::default();
        config
            .auxiliary
            .insert("vision".to_owned(), AuxiliaryRouteConfig::default());
        config
            .auxiliary_controls
            .insert("vision".to_owned(), serde_json::json!(2));
        let error = config.validate().unwrap_err();
        assert!(
            matches!(
                &error,
                HermesError::Config(message) if message.contains("collides")
            ),
            "unexpected error: {error}"
        );
    }

    fn config_with_bearer_env(env_key: &str) -> HermesConfig {
        let mut config = HermesConfig::default();
        config.mcp_servers.insert(
            "demo".to_owned(),
            McpServerConfig {
                transport: "https".to_owned(),
                url: Some("https://mcp.example.invalid/mcp".to_owned()),
                bearer_token_env: Some(env_key.to_owned()),
                ..McpServerConfig::default()
            },
        );
        config
    }

    #[test]
    fn mcp_bearer_token_env_rejects_dangerous_keys_and_allows_hermes_tokens() {
        for rejected in [
            "PATH",
            "path",
            "LD_PRELOAD",
            "ld_library_path",
            "DYLD_INSERT_LIBRARIES",
            "NODE_OPTIONS",
            "SSL_CERT_FILE",
            "SSL_CERT_DIR",
            "CURL_CA_BUNDLE",
            "NODE_EXTRA_CA_CERTS",
            "HERMES_EXTRA_CA_CERT",
            "HERMES_HOME",
            "JAVA_TOOL_OPTIONS",
            "PROMPT_COMMAND",
            "KUBECONFIG",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "BASH_FUNC_foo",
            "PYTHONPATH",
            "PYTHONHOME",
            "RUBYOPT",
            "RUBYLIB",
            "PERL5OPT",
            "PERL_UNICODE",
            "RUSTFLAGS",
            "CARGO_HOME",
            "GIT_SSH_COMMAND",
            "SSH_AUTH_SOCK",
            "IFS",
            "ENV",
            "BASH_ENV",
            "HOME",
            "SHELL",
            "USER",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "VERCEL_TOKEN",
            "DAYTONA_API_KEY",
            "MODAL_TOKEN_ID",
            "MODAL_TOKEN_SECRET",
            "MODAL_BEARER_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "HERMES_MCP_OAUTH_CIMD_ABCDEF0123456789",
            "HERMES_MCP_SERVERS_JSON",
            "HERMES_GATEWAY_TOKEN",
            "HERMES_A2A_TOKEN",
            "TELEGRAM_BOT_TOKEN",
            "SLACK_BOT_TOKEN",
            "DISCORD_TOKEN",
            "WHATSAPP_TOKEN",
            "MSGRAPH_CLIENT_SECRET",
        ] {
            let err = config_with_bearer_env(rejected).validate().unwrap_err();
            assert!(
                matches!(err, HermesError::Config(_)),
                "expected Config error for {rejected}, got {err}"
            );
        }

        for invalid in [
            "",
            " ",
            "1MCP_TOKEN",
            "MCP-TOKEN",
            "MCP_TOKEN.NAME",
            "MCP_TOKÉN",
            "MCP\u{200b}_TOKEN",
        ] {
            assert!(
                config_with_bearer_env(invalid).validate().is_err(),
                "expected invalid environment name {invalid:?} to be rejected"
            );
        }

        for allowed in [
            "HERMES_MCP_TOKEN",
            "HERMES_API_KEY",
            "MCP_SERVER_TOKEN",
            "CUSTOM_KEY_1",
        ] {
            assert!(
                config_with_bearer_env(allowed).validate().is_ok(),
                "expected {allowed} to be accepted"
            );
        }

        let mut stdio = HermesConfig::default();
        stdio.mcp_servers.insert(
            "local".to_owned(),
            McpServerConfig {
                transport: "stdio".to_owned(),
                command: Some("/usr/bin/env".to_owned()),
                bearer_token_env: Some("HERMES_MCP_TOKEN".to_owned()),
                ..McpServerConfig::default()
            },
        );
        assert!(matches!(stdio.validate(), Err(HermesError::Config(_))));
    }

    #[test]
    fn terminal_max_output_bytes_validation_bounds() {
        for rejected in [0, MAX_TERMINAL_OUTPUT_BYTES + 1] {
            let mut cfg = HermesConfig::default();
            cfg.terminal.max_output_bytes = rejected;
            assert!(
                matches!(cfg.validate(), Err(HermesError::Config(_))),
                "expected Config error for terminal.max_output_bytes={rejected}"
            );
        }

        for allowed in [
            1,
            TerminalConfig::default().max_output_bytes,
            MAX_TERMINAL_OUTPUT_BYTES,
        ] {
            let mut cfg = HermesConfig::default();
            cfg.terminal.max_output_bytes = allowed;
            assert!(
                cfg.validate().is_ok(),
                "expected terminal.max_output_bytes={allowed} to be accepted"
            );
        }
    }

    #[test]
    fn context_cap_set_dot_path_optional_fields_and_save_atomic_cleanup() {
        let mut cfg = HermesConfig {
            context_file_max_chars: crate::context::MAX_CONTEXT_FILE_MAX_CHARS,
            ..HermesConfig::default()
        };
        assert!(cfg.validate().is_ok());
        cfg.context_file_max_chars = crate::context::MAX_CONTEXT_FILE_MAX_CHARS + 1;
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));

        let mut cfg = HermesConfig::default();
        assert_eq!(cfg.base_url, None);
        cfg.set_dot_path("base_url", "https://api.example.invalid/v1")
            .unwrap();
        assert_eq!(
            cfg.base_url.as_deref(),
            Some("https://api.example.invalid/v1")
        );
        cfg.set_dot_path("base_url", "null").unwrap();
        assert_eq!(cfg.base_url, None);
        cfg.set_dot_path("gateway.whatsapp_phone_number_id", "\"12345\"")
            .unwrap();
        assert_eq!(
            cfg.gateway.whatsapp_phone_number_id.as_deref(),
            Some("12345")
        );
        assert!(matches!(
            cfg.set_dot_path("unknown_top_level", "1"),
            Err(HermesError::NotFound(_))
        ));
        assert!(matches!(
            cfg.set_dot_path("terminal.unknown_nested", "1"),
            Err(HermesError::NotFound(_))
        ));

        let dir = tempfile::tempdir().unwrap();
        // Oversized config YAML rejected.
        let oversized = dir.path().join("big.yaml");
        let len = usize::try_from(crate::paths::MAX_YAML_FILE_BYTES).unwrap() + 1;
        std::fs::write(&oversized, vec![b' '; len]).unwrap();
        assert!(matches!(
            HermesConfig::load(&oversized),
            Err(HermesError::Security(_))
        ));

        #[cfg(unix)]
        {
            let real = dir.path().join("real.yaml");
            std::fs::write(&real, "provider: openai\n").unwrap();
            let link = dir.path().join("link.yaml");
            std::os::unix::fs::symlink(&real, &link).unwrap();
            assert!(matches!(
                HermesConfig::load(&link),
                Err(HermesError::Security(_))
            ));
        }

        // Failed rename (destination is a directory) unlinks temp file cleanly.
        let dest_dir = dir.path().join("config-dir");
        std::fs::create_dir(&dest_dir).unwrap();
        assert!(cfg.save_atomic(&dest_dir).is_err());
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().contains(".yaml.tmp."))
            .collect();
        assert_eq!(leftovers.len(), 0);
    }

    #[test]
    fn save_atomic_rejects_oversized_yaml_and_preserves_existing_config() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let existing = HermesConfig {
            model: "gpt-4o".to_owned(),
            ..HermesConfig::default()
        };
        existing.save_atomic(&path).unwrap();
        let original = std::fs::read(&path).unwrap();

        let mut oversized = HermesConfig::default();
        oversized.mcp_servers.insert(
            "oversized".to_owned(),
            McpServerConfig {
                command: Some("server".to_owned()),
                args: (0..600)
                    .map(|index| format!("--flag-{index}-{}", "x".repeat(1_800)))
                    .collect(),
                ..McpServerConfig::default()
            },
        );
        assert!(oversized.validate().is_ok());
        assert!(matches!(
            oversized.validate_serialized_size(),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            oversized.save_atomic(&path),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(std::fs::read(&path).unwrap(), original);
        let reloaded = HermesConfig::load(&path).unwrap();
        assert_eq!(reloaded.model, "gpt-4o");
        assert!(reloaded.mcp_servers.is_empty());
    }

    #[test]
    fn fallback_config_is_backward_compatible_and_validated() {
        let legacy: HermesConfig = serde_yaml_ng::from_str("model: gpt-4o\n").unwrap();
        assert_eq!(legacy.fallbacks.len(), 0);
        let encoded = serde_json::to_value(HermesConfig::default()).unwrap();
        assert!(encoded.get("fallbacks").is_none());

        let mut cfg = HermesConfig::default();
        cfg.set_dot_path(
            "fallbacks",
            r#"[{"provider":"openrouter","model":"small-model","cooldown_secs":5}]"#,
        )
        .unwrap();
        assert_eq!(cfg.fallbacks.len(), 1);
        assert_eq!(cfg.fallbacks[0].provider, "openrouter");
        assert_eq!(cfg.fallbacks[0].model.as_deref(), Some("small-model"));
        assert_eq!(cfg.fallbacks[0].cooldown_secs, 5);

        for cooldown in [0, 86_401] {
            cfg.fallbacks[0].cooldown_secs = cooldown;
            assert!(cfg.validate().is_err());
        }
        cfg.fallbacks[0].cooldown_secs = 60;
        cfg.fallbacks[0].provider = String::new();
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].provider = "unsupported-provider".to_owned();
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].provider = "openrouter".to_owned();
        cfg.fallbacks[0].base_url = Some("ftp://example.com/v1".to_owned());
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].base_url = Some("https://example.com/v1".to_owned());
        assert!(cfg.validate().is_ok());
        cfg.fallbacks[0].api_key_env = Some("PATH".to_owned());
        assert!(cfg.validate().is_err());
        cfg.fallbacks[0].api_key_env = Some("OPENROUTER_API_KEY".to_owned());
        assert!(cfg.validate().is_ok());

        cfg.fallbacks = vec![
            FallbackProviderConfig {
                provider: "openai".to_owned(),
                ..FallbackProviderConfig::default()
            };
            17
        ];
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn config_load_rejects_yaml_aliases_and_allows_quoted_punctuation() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        for bad in [
            "provider: &p openai\nmodel: *p\n",
            "base: &a\n  provider: openai\n<<: *a\n",
            "items: [&a x, *a]\n",
            "map: {k: &a x, v: *a}\n",
            "extra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]\n",
            "extra: [a:\"]\n<<: *x\nz: [b:\"]\n",
            "explicit: {?:&x}\n",
        ] {
            std::fs::write(&path, bad).unwrap();
            assert!(
                matches!(HermesConfig::load(&path), Err(HermesError::Security(_))),
                "expected Security error for config YAML:\n{bad}"
            );
        }

        let good = "# *not_an_alias &also_not\nprovider: openai\nmodel: \"gpt-4o\"\nbase_url: \"https://api.example.invalid/v1?a=1&b=2\"\npersonality: \"a * b and *.rs\"\n";
        std::fs::write(&path, good).unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.provider, "openai");
        assert_eq!(loaded.model, "gpt-4o");
        assert_eq!(
            loaded.base_url.as_deref(),
            Some("https://api.example.invalid/v1?a=1&b=2")
        );
        assert_eq!(loaded.personality, "a * b and *.rs");
    }

    #[test]
    fn truncated_config_yaml_fault_is_always_invalid() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        for scalar in ["\"quoted-value\"", "\"\""] {
            let valid = format!("# synthetic profile\npersonality: {scalar}\n");
            assert!(
                serde_yaml_ng::from_str::<serde_yaml_ng::Value>(&valid).is_ok(),
                "test fixture must start as valid YAML: {valid:?}"
            );
            std::fs::write(&path, &valid).unwrap();
            assert!(
                HermesConfig::load(&path).is_ok(),
                "test fixture must load before truncation: {valid:?}"
            );

            // Cut immediately after the opening quote. The scalar is
            // unterminated whatever it holds, including an empty string, so
            // the faulty document can never parse as a partial mapping.
            let opening_quote = valid.find('"').unwrap();
            let truncated = &valid[..=opening_quote];
            assert!(
                serde_yaml_ng::from_str::<serde_yaml_ng::Value>(truncated).is_err(),
                "truncated YAML unexpectedly parsed: {truncated:?}"
            );
            assert!(
                parse_and_classify_config_keys(truncated).is_err(),
                "truncated YAML unexpectedly classified as config keys: {truncated:?}"
            );

            std::fs::write(&path, truncated).unwrap();
            assert!(
                HermesConfig::load(&path).is_err(),
                "truncated config.yaml was accepted instead of failing closed: {truncated:?}"
            );
        }
    }

    #[test]
    fn validate_fallbacks_accepts_preset_ids_and_aliases_case_insensitively() {
        for provider in [
            "deepseek",
            "xai",
            "GROK",
            " groq ",
            "fireworks",
            "fireworks-ai",
            "deepinfra",
            "together",
            "Together-AI",
            "huggingface",
            "HF",
            "alibaba",
            "dashscope",
            "qwen",
            "minimax",
            "zai",
            "Z.AI",
            "zhipu",
            "ollama-cloud",
            "lmstudio",
            "lm-studio",
        ] {
            let entry = FallbackProviderConfig {
                provider: provider.to_owned(),
                ..FallbackProviderConfig::default()
            };
            assert!(
                validate_fallbacks(&[entry]).is_ok(),
                "expected fallback provider '{provider}' to be accepted"
            );
        }

        for bogus in ["", "   ", "unknown-provider", "gpt", "ollama", "xai/v1"] {
            let entry = FallbackProviderConfig {
                provider: bogus.to_owned(),
                ..FallbackProviderConfig::default()
            };
            assert!(
                validate_fallbacks(&[entry]).is_err(),
                "expected fallback provider '{bogus}' to be rejected"
            );
        }
    }

    #[test]
    fn privacy_section_defaults_off_and_parses_private_account_usage() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");

        // Default and absent-file forms keep both privacy settings off.
        assert_eq!(HermesConfig::default().privacy, PrivacyConfig::default());
        assert!(!HermesConfig::default().privacy.private_account_usage);
        assert!(!HermesConfig::default().privacy.redact_pii);
        std::fs::write(&path, "model: gpt-4o\n").unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.privacy, PrivacyConfig::default());

        std::fs::write(
            &path,
            "privacy:\n  redact_pii: true\n  private_account_usage: true\n",
        )
        .unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert!(loaded.privacy.redact_pii);
        assert!(loaded.privacy.private_account_usage);
        assert!(loaded.validate().is_ok());

        // privacy and group_sessions are consumed keys, not ignored ones.
        assert_eq!(
            ignored_top_level_keys("privacy:\n  redact_pii: true\n").unwrap(),
            Vec::<String>::new()
        );
        assert_eq!(
            ignored_top_level_keys("group_sessions:\n  recall_scope: sender\n").unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn group_sessions_recall_scope_parses_leniently_and_operators_match() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");

        std::fs::write(
            &path,
            "group_sessions:\n  recall_scope: sender\n  recall_operators: ['telegram:222', 'slack:u9']\n",
        )
        .unwrap();
        let loaded = HermesConfig::load(&path).unwrap();
        assert_eq!(loaded.group_sessions.recall_scope, RecallScope::Sender);
        assert_eq!(
            loaded.group_sessions.recall_operators,
            vec!["telegram:222".to_owned(), "slack:u9".to_owned()]
        );
        assert!(loaded.group_sessions.is_recall_operator("telegram", "222"));
        assert!(loaded.group_sessions.is_recall_operator("slack", "u9"));
        assert!(!loaded.group_sessions.is_recall_operator("telegram", "111"));
        // A blank sender id is never an operator.
        assert!(!loaded.group_sessions.is_recall_operator("telegram", ""));
        assert!(loaded.validate().is_ok());

        // Upstream-identical leniency: anything but `sender` (modulo case and
        // surrounding whitespace) keeps shared recall.
        for (raw, expected) in [
            ("shared", RecallScope::Shared),
            ("", RecallScope::Shared),
            ("bogus", RecallScope::Shared),
            ("sender", RecallScope::Sender),
            ("Sender", RecallScope::Sender),
            ("  SENDER  ", RecallScope::Sender),
        ] {
            assert_eq!(RecallScope::parse(raw), expected, "{raw}");
        }

        // Defaults.
        let defaults = GroupSessionsConfig::default();
        assert_eq!(defaults.recall_scope, RecallScope::Shared);
        assert_eq!(defaults.recall_operators, Vec::<String>::new());

        // Operator lists are bounded fail-closed.
        let mut cfg = HermesConfig::default();
        cfg.group_sessions.recall_operators = vec!["x:y".to_owned(); MAX_RECALL_OPERATORS + 1];
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));
        let mut cfg = HermesConfig::default();
        cfg.group_sessions.recall_operators = vec!["x".repeat(MAX_RECALL_OPERATOR_BYTES + 1)];
        assert!(matches!(cfg.validate(), Err(HermesError::Config(_))));

        // The scope round-trips through the dot-path getter and YAML.
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("group_sessions.recall_scope", "sender")
            .unwrap();
        assert_eq!(cfg.group_sessions.recall_scope, RecallScope::Sender);
        assert_eq!(
            cfg.get_dot_path("group_sessions.recall_scope").unwrap(),
            serde_json::json!("sender")
        );
        let mut cfg = HermesConfig::default();
        cfg.set_dot_path("privacy.private_account_usage", "true")
            .unwrap();
        assert!(cfg.privacy.private_account_usage);
    }

    #[test]
    fn approval_tools_round_trip_preserves_declaration_order_and_normalizes() {
        let config: ApprovalConfig = serde_yaml_ng::from_str(
            "mode: smart\ntools:\n  \" MCP_* \": \" DENY \"\n  \"Terminal\": \" Ask \"\n  \"write_?\": allow\n",
        )
        .unwrap();
        assert_eq!(
            config.tools,
            vec![
                ("mcp_*".to_owned(), ToolVerb::Deny),
                ("terminal".to_owned(), ToolVerb::Ask),
                ("write_?".to_owned(), ToolVerb::Allow),
            ]
        );

        let encoded = serde_yaml_ng::to_string(&config).unwrap();
        let reparsed: ApprovalConfig = serde_yaml_ng::from_str(&encoded).unwrap();
        assert_eq!(reparsed.tools, config.tools);

        // The wire shape is a mapping, not a sequence of two-element arrays.
        let value = serde_json::to_value(&config).unwrap();
        assert!(value["tools"].is_object());
        assert_eq!(value["tools"]["terminal"], serde_json::json!("ask"));
        assert_eq!(value["tools"]["mcp_*"], serde_json::json!("deny"));
    }

    #[test]
    fn approval_tools_absent_null_and_empty_default_to_no_policy() {
        for yaml in [
            "mode: smart",
            "mode: smart\ntools: null",
            "mode: smart\ntools:",
            "mode: smart\ntools: {}",
        ] {
            let config: ApprovalConfig = serde_yaml_ng::from_str(yaml).unwrap();
            assert_eq!(config.tools, Vec::<(String, ToolVerb)>::new(), "{yaml}");
        }

        let defaults = ApprovalConfig::default();
        let empty: [(String, ToolVerb); 0] = [];
        assert_eq!(defaults.tools.as_slice(), &empty);
        let yaml = serde_yaml_ng::to_string(&defaults).unwrap();
        assert!(!yaml.contains("tools:"), "{yaml}");
        let json = serde_json::to_value(&defaults).unwrap();
        assert!(json.get("tools").is_none());

        let empty_map: ApprovalConfig = serde_json::from_str(r#"{"tools":{}}"#).unwrap();
        assert_eq!(empty_map.tools.as_slice(), &empty);
    }

    #[test]
    fn approval_tools_reject_malformed_policy_definitions() {
        for yaml in [
            "tools:\n  terminal: maybe\n",
            "tools:\n  terminal: 1\n",
            "tools:\n  terminal: true\n",
            "tools:\n  terminal: null\n",
            "tools: [terminal]\n",
            "tools: terminal\n",
            "tools:\n  '   ': deny\n",
            "tools:\n  1: deny\n",
            "tools:\n  true: deny\n",
            "tools:\n  Terminal: allow\n  ' terminal ': deny\n",
        ] {
            let error = serde_yaml_ng::from_str::<ApprovalConfig>(yaml).unwrap_err();
            assert_ne!(error.to_string(), "", "{yaml}");
        }

        let unknown = serde_yaml_ng::from_str::<ApprovalConfig>("tools:\n  terminal: maybe\n")
            .unwrap_err()
            .to_string();
        assert!(unknown.contains("allow, ask, deny"), "{unknown}");

        let duplicate = serde_yaml_ng::from_str::<ApprovalConfig>(
            "tools:\n  Terminal: allow\n  ' terminal ': deny\n",
        )
        .unwrap_err()
        .to_string();
        assert!(duplicate.contains("duplicate"), "{duplicate}");
    }

    #[test]
    fn upstream_approval_modes_and_deny_alias_load() -> HermesResult<()> {
        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "approvals:\n",
            "  mode: off\n",
            "  deny:\n",
            "    - '^rm -rf /$'\n",
        ))?;
        assert_eq!(config.approval.mode, ApprovalMode::Yolo);
        assert_eq!(config.approval.deny_patterns, vec!["^rm -rf /$".to_owned()]);

        let manual: ApprovalConfig = serde_yaml_ng::from_str("mode: manual\n")?;
        assert_eq!(manual.mode, ApprovalMode::Safe);
        Ok(())
    }

    #[test]
    fn upstream_approval_section_keys_round_trip() -> HermesResult<()> {
        let config: ApprovalConfig = serde_yaml_ng::from_str(concat!(
            "approvers_only: true\n",
            "cron_mode: deny\n",
            "denial_breaker_threshold: 3\n",
            "destructive_slash_confirm: true\n",
            "discord_prompt_timeout: 300\n",
            "mcp_reload_confirm: true\n",
            "single_query_mode: deny\n",
            "smart_policy: ''\n",
            "timeout: 300\n",
            "unattended_mode: deny\n",
        ))?;
        assert!(config.approvers_only);
        assert_eq!(config.cron_mode.as_deref(), Some("deny"));
        assert_eq!(config.denial_breaker_threshold, Some(3));
        assert_eq!(config.destructive_slash_confirm, Some(true));
        assert_eq!(config.discord_prompt_timeout, Some(300));
        assert_eq!(config.mcp_reload_confirm, Some(true));
        assert_eq!(config.single_query_mode.as_deref(), Some("deny"));
        assert_eq!(config.smart_policy.as_deref(), Some(""));
        assert_eq!(config.timeout, Some(300));
        assert_eq!(config.unattended_mode.as_deref(), Some("deny"));

        let encoded = serde_yaml_ng::to_string(&config)?;
        let reparsed: ApprovalConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(reparsed, config);
        Ok(())
    }

    #[test]
    fn approval_section_rejects_unknown_keys() {
        let error = serde_yaml_ng::from_str::<ApprovalConfig>("mode: off\nbogus: true\n")
            .unwrap_err()
            .to_string();
        assert!(error.contains("unknown field"), "{error}");
        let error =
            serde_yaml_ng::from_str::<HermesConfig>("approvals:\n  mode: off\n  bogus: true\n")
                .unwrap_err()
                .to_string();
        assert!(error.contains("unknown field"), "{error}");
    }

    #[test]
    fn approval_tools_dot_paths_round_trip_through_a_mapping() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"terminal":"ask","mcp_*":"deny"}"#)
            .unwrap();
        assert_eq!(config.approval.tools.len(), 2);
        assert!(
            config
                .approval
                .tools
                .contains(&("terminal".to_owned(), ToolVerb::Ask))
        );
        assert!(
            config
                .approval
                .tools
                .contains(&("mcp_*".to_owned(), ToolVerb::Deny))
        );
        assert_eq!(
            config.get_dot_path("approval.tools").unwrap(),
            serde_json::json!({"terminal": "ask", "mcp_*": "deny"})
        );

        assert!(
            config
                .set_dot_path("approval.tools", r#"["terminal"]"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{"terminal":"maybe"}"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{"terminal":"ask","Terminal":"deny"}"#)
                .is_err()
        );
        assert!(
            config
                .set_dot_path("approval.tools", r#"{" ":"ask"}"#)
                .is_err()
        );
        assert!(config.set_dot_path("approval.tools", "null").is_err());
    }

    #[test]
    fn approval_tools_dot_path_preserves_declaration_order() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"zz_*":"deny","*":"ask"}"#)
            .unwrap();
        assert_eq!(
            config.approval.tools,
            vec![
                ("zz_*".to_owned(), ToolVerb::Deny),
                ("*".to_owned(), ToolVerb::Ask),
            ]
        );

        config.set_dot_path("approval.tools.zz_*", "allow").unwrap();
        config
            .set_dot_path("approval.tools.extra_*", "deny")
            .unwrap();
        assert_eq!(
            config.approval.tools,
            vec![
                ("zz_*".to_owned(), ToolVerb::Allow),
                ("*".to_owned(), ToolVerb::Ask),
                ("extra_*".to_owned(), ToolVerb::Deny),
            ]
        );
    }

    #[test]
    fn unrelated_dot_path_updates_preserve_approval_tool_precedence() {
        let mut config = HermesConfig::default();
        config
            .set_dot_path("approval.tools", r#"{"zz_*":"deny","*":"allow"}"#)
            .unwrap();
        let expected = vec![
            ("zz_*".to_owned(), ToolVerb::Deny),
            ("*".to_owned(), ToolVerb::Allow),
        ];
        assert_eq!(config.approval.tools, expected);

        // An unrelated assignment must not reorder the policy through the
        // generic JSON round-trip (which would make `*` shadow `zz_*`).
        config.set_dot_path("display.theme", "light").unwrap();
        assert_eq!(config.display.theme, ThemeName::Light);
        assert_eq!(config.approval.tools, expected);

        // Replacing the whole section parses YAML/JSON in declaration order.
        config
            .set_dot_path("approval", r#"{"tools":{"zz_*":"deny","*":"allow"}}"#)
            .unwrap();
        assert_eq!(config.approval.tools, expected);

        // The direct YAML parse still rejects malformed policy definitions.
        assert!(
            config
                .set_dot_path("approval", r#"{"tools":{"zz_*":"maybe"}}"#)
                .is_err()
        );
        assert_eq!(config.approval.tools, expected);
    }

    #[test]
    fn approval_dot_path_validation_failure_rolls_back_all_direct_branches() {
        let mut config = HermesConfig::default();
        config.approval.tools = vec![("terminal".to_owned(), ToolVerb::Ask)];
        config.max_iterations = 0;
        let original = config.approval.clone();

        for (key, raw_value) in [
            ("approval", r#"{"mode":"yolo","tools":{"terminal":"deny"}}"#),
            ("approval.tools", r#"{"terminal":"deny","mcp_*":"allow"}"#),
            ("approval.tools.terminal", "deny"),
        ] {
            let error = config.set_dot_path(key, raw_value).unwrap_err();
            assert!(
                matches!(error, HermesError::Config(_)),
                "expected Config error for {key}, got {error}"
            );
            assert_eq!(
                config.approval, original,
                "failed {key} assignment must leave approval unchanged"
            );
        }
    }

    #[test]
    fn security_allow_private_urls_defaults_false_and_roundtrips() -> HermesResult<()> {
        let defaults = SecurityConfig::default();
        assert!(!defaults.allow_private_urls);
        assert!(defaults.require_https_downloads);

        let legacy: HermesConfig = serde_yaml_ng::from_str("model: gpt-4o\n")?;
        assert!(!legacy.security.allow_private_urls);

        let omitted: HermesConfig = serde_yaml_ng::from_str("security: {}\n")?;
        assert!(!omitted.security.allow_private_urls);

        let explicit: HermesConfig = serde_yaml_ng::from_str(concat!(
            "provider: compatible\n",
            "model: internal-model\n",
            "base_url: https://10.0.0.5:443/v1\n",
            "security:\n",
            "  allow_private_urls: true\n",
        ))?;
        assert!(explicit.security.allow_private_urls);
        assert!(explicit.security.require_https_downloads);
        explicit.validate()?;

        let yaml = serde_yaml_ng::to_string(&explicit)?;
        let reparsed: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reparsed, explicit);
        assert!(reparsed.security.allow_private_urls);

        let mut updated = HermesConfig::default();
        assert!(!updated.security.allow_private_urls);
        updated.set_dot_path("security.allow_private_urls", "true")?;
        assert!(updated.security.allow_private_urls);
        assert_eq!(
            updated.get_dot_path("security.allow_private_urls")?,
            serde_json::json!(true)
        );
        assert!(
            updated
                .set_dot_path("security.allow_private_urls", "yes")
                .is_err()
        );
        assert!(updated.security.allow_private_urls);
        updated.set_dot_path("security.allow_private_urls", "false")?;
        assert!(!updated.security.allow_private_urls);

        let malformed =
            serde_yaml_ng::from_str::<HermesConfig>("security:\n  allow_private_urls: \"yes\"\n")
                .unwrap_err();
        assert!(malformed.to_string().contains("boolean"), "{malformed}");

        Ok(())
    }

    #[test]
    fn security_allowed_private_provider_hosts_defaults_empty_and_validates_entries()
    -> HermesResult<()> {
        let defaults = SecurityConfig::default();
        assert_eq!(
            defaults.allowed_private_provider_hosts,
            Vec::<String>::new()
        );
        assert!(!defaults.allow_private_urls);

        let legacy: HermesConfig = serde_yaml_ng::from_str("model: gpt-4o\n")?;
        assert_eq!(
            legacy.security.allowed_private_provider_hosts,
            Vec::<String>::new()
        );
        let omitted: HermesConfig = serde_yaml_ng::from_str("security: {}\n")?;
        assert_eq!(
            omitted.security.allowed_private_provider_hosts,
            Vec::<String>::new()
        );

        let config: HermesConfig = serde_yaml_ng::from_str(concat!(
            "security:\n",
            "  allow_private_urls: true\n",
            "  allowed_private_provider_hosts:\n",
            "    - \" Router.Internal.Local. \"\n",
            "    - \"10.0.0.5\"\n",
            "    - \"[fd00::1]\"\n",
            "    - \"router.internal.local\"\n",
        ))?;
        assert!(config.security.allow_private_urls);
        config.validate()?;
        assert_eq!(
            config
                .security
                .normalized_allowed_private_provider_hosts()?,
            vec![
                "router.internal.local".to_owned(),
                "10.0.0.5".to_owned(),
                "fd00::1".to_owned(),
            ]
        );

        let yaml = serde_yaml_ng::to_string(&config)?;
        let reparsed: HermesConfig = serde_yaml_ng::from_str(&yaml)?;
        assert_eq!(reparsed, config);

        let mut updated = HermesConfig::default();
        updated.set_dot_path(
            "security.allowed_private_provider_hosts",
            r#"["Router.Internal.Local."]"#,
        )?;
        assert_eq!(
            updated.security.allowed_private_provider_hosts,
            vec!["Router.Internal.Local.".to_owned()]
        );
        assert!(
            updated
                .set_dot_path("security.allowed_private_provider_hosts", r#"["*"]"#)
                .is_err()
        );

        for malformed in [
            "",
            " ",
            "foo bar",
            "router.local\tx",
            "*.internal.local",
            "10.0.0.5:443",
            "https://10.0.0.5/v1",
            "10.0.0.5/v1",
            "user@10.0.0.5",
            "router..local",
            "router.local\\evil",
            "-router.internal",
            "router-.internal",
            "-router-.internal",
        ] {
            let mut candidate = HermesConfig::default();
            candidate.security.allowed_private_provider_hosts = vec![malformed.to_owned()];
            let error = candidate.validate().unwrap_err();
            assert!(
                matches!(error, HermesError::Config(_)),
                "{malformed:?}: {error}"
            );
        }

        for blocked in [
            "169.254.169.254",
            "169.254.10.20",
            "100.100.100.200",
            "0.0.0.0",
            "fe80::1",
            "fd00:ec2::254",
            "::ffff:169.254.169.254",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::169.254.169.254",
            "64:ff9b:1::a9fe:a9fe",
            "[64:ff9b:1::a9fe:a9fe]",
            "64:ff9b:1::",
            "metadata.google.internal",
            "metadata.google.internal.",
            "metadata.goog",
            "metadata",
        ] {
            let mut candidate = HermesConfig::default();
            candidate.security.allowed_private_provider_hosts = vec![blocked.to_owned()];
            let error = candidate.validate().unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{blocked:?}: {error}"
            );
        }

        for allowed in [
            "10.0.0.5",
            "172.16.0.10",
            "192.168.1.20",
            "fd00::1",
            "[fd00::1]",
            "Router.Internal.Local.",
        ] {
            let mut candidate = HermesConfig::default();
            candidate.security.allowed_private_provider_hosts = vec![allowed.to_owned()];
            candidate.validate()?;
        }

        Ok(())
    }

    #[test]
    fn mcp_bearer_token_env_blocks_all_known_secret_and_platform_namespaces() {
        for blocked in [
            "ELEVENLABS_API_KEY",
            "FAL_KEY",
            "TAVILY_API_KEY",
            "BRAVE_API_KEY",
            "HINDSIGHT_LLM_API_KEY",
            "HERMES_WEBHOOK_SECRET",
            "HERMES_PAIRING_SECRET",
            "MATRIX_ACCESS_TOKEN",
            "MATTERMOST_TOKEN",
            "NTFY_AUTH_TOKEN",
            "DINGTALK_APP_SECRET",
            "FEISHU_APP_SECRET",
            "WECOM_SECRET",
            "WEIXIN_TOKEN",
            "QQ_APP_SECRET",
            "HOME_ASSISTANT_TOKEN",
            "VOICE_TOOLS_OPENAI_KEY",
        ] {
            assert!(
                !is_valid_mcp_bearer_token_env(blocked, false),
                "HTTP MCP bearer_token_env must reject {blocked}"
            );
            assert!(
                !is_valid_mcp_bearer_token_env(blocked, true),
                "stdio MCP bearer_token_env must reject {blocked}"
            );
        }
        assert!(is_valid_mcp_bearer_token_env("HERMES_MCP_TOKEN", false));
        assert!(is_valid_mcp_bearer_token_env("HERMES_API_KEY", false));
        assert!(is_valid_mcp_bearer_token_env("CUSTOM_MCP_TOKEN", true));
    }

    #[test]
    fn cron_proactive_defaults_on_and_round_trips_with_future_cron_keys() -> HermesResult<()> {
        assert!(CronConfig::default().proactive);
        assert!(HermesConfig::default().cron.proactive);
        assert!(is_known_upstream_config_key("cron.proactive"));

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("config.yaml");
        std::fs::write(
            &path,
            "cron:\n  proactive: false\n  catch_up_missed: false\n",
        )?;
        let config = HermesConfig::load(&path)?;
        assert!(!config.cron.proactive);
        assert_eq!(
            config.cron.upstream.get("catch_up_missed"),
            Some(&serde_json::Value::Bool(false))
        );
        let encoded = serde_yaml_ng::to_string(&config)?;
        let decoded: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(decoded.cron, config.cron);
        Ok(())
    }

    #[test]
    fn cron_proactive_unreadable_values_mean_off_but_missing_means_on() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("config.yaml");

        std::fs::write(&path, "cron:\n  proactive: maybe\n")?;
        assert!(!HermesConfig::load(&path)?.cron.proactive);

        std::fs::write(&path, "cron: {}\n")?;
        assert!(HermesConfig::load(&path)?.cron.proactive);

        std::fs::write(&path, "model: example-model\n")?;
        assert!(HermesConfig::load(&path)?.cron.proactive);

        let config: HermesConfig = serde_yaml_ng::from_str("cron:\n  proactive: 'off'\n")?;
        assert!(!config.cron.proactive);
        let config: HermesConfig = serde_yaml_ng::from_str("cron:\n  proactive: true\n")?;
        assert!(config.cron.proactive);

        for value in ["0", "1.0", "2", "-1", "0.5"] {
            std::fs::write(&path, format!("cron:\n  proactive: {value}\n"))?;
            assert!(
                !HermesConfig::load(&path)?.cron.proactive,
                "cron.proactive: {value} must mean off"
            );
        }
        std::fs::write(&path, "cron:\n  proactive: 1\n")?;
        assert!(HermesConfig::load(&path)?.cron.proactive);
        Ok(())
    }

    #[test]
    fn cron_retry_unreachable_defaults_on_and_only_literal_false_disables() -> HermesResult<()> {
        assert!(CronConfig::default().retry_unreachable);
        assert!(HermesConfig::default().cron.retry_unreachable);
        assert!(is_known_upstream_config_key("cron.retry_unreachable"));

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("config.yaml");

        std::fs::write(&path, "cron:\n  retry_unreachable: false\n")?;
        assert!(!HermesConfig::load(&path)?.cron.retry_unreachable);

        std::fs::write(&path, "cron:\n  retry_unreachable: true\n")?;
        assert!(HermesConfig::load(&path)?.cron.retry_unreachable);

        // Only the boolean `false` disables; anything else keeps the ladder on.
        for value in ["null", "'false'", "0", "[]"] {
            std::fs::write(&path, format!("cron:\n  retry_unreachable: {value}\n"))?;
            assert!(
                HermesConfig::load(&path)?.cron.retry_unreachable,
                "cron.retry_unreachable: {value} must keep the ladder on"
            );
        }

        std::fs::write(&path, "cron: {}\n")?;
        assert!(HermesConfig::load(&path)?.cron.retry_unreachable);

        let config: HermesConfig = serde_yaml_ng::from_str("cron:\n  retry_unreachable: false\n")?;
        assert!(!config.cron.retry_unreachable);
        let encoded = serde_yaml_ng::to_string(&config)?;
        let decoded: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(decoded.cron, config.cron);
        assert!(!decoded.cron.retry_unreachable);
        Ok(())
    }

    #[test]
    fn cron_is_a_consumed_top_level_key_not_an_ignored_one() -> HermesResult<()> {
        assert_eq!(
            ignored_top_level_keys("cron:\n  proactive: false\n")?,
            Vec::<String>::new()
        );
        Ok(())
    }

    #[test]
    fn browser_real_profile_fields_validate_and_round_trip() -> HermesResult<()> {
        let mut config: HermesConfig = serde_yaml_ng::from_str(
            "browser:\n  use_real_profile: true\n  real_profile_browser: Brave\n  real_profile_pin: Profile 2\n  cdp_url: http://127.0.0.1:9222\n",
        )?;
        assert_eq!(
            config.browser.normalized_browser()?,
            Some("brave".to_owned())
        );
        assert_eq!(
            config.browser.normalized_pin()?,
            Some("Profile 2".to_owned())
        );
        assert!(config.browser.use_real_profile);
        assert_eq!(
            config
                .browser
                .upstream
                .get("cdp_url")
                .and_then(serde_json::Value::as_str),
            Some("http://127.0.0.1:9222")
        );
        config.set_dot_path("browser.real_profile_browser", "chrome")?;
        config.set_dot_path("browser.real_profile_pin", "Default")?;
        let encoded = serde_yaml_ng::to_string(&config)?;
        let decoded: HermesConfig = serde_yaml_ng::from_str(&encoded)?;
        assert_eq!(decoded, config);
        assert_eq!(
            ignored_top_level_keys("browser:\n  use_real_profile: false\n")?,
            Vec::<String>::new()
        );
        Ok(())
    }

    #[test]
    fn browser_real_profile_fields_reject_paths_controls_and_unknown_browsers() {
        for invalid in [
            "../Default",
            "Default/../Profile 2",
            r"Profile 2\..",
            "Profile 2\n3",
            "/Default",
            "Other",
            ".",
            "..",
            "Profile ",
        ] {
            let mut config = HermesConfig::default();
            config.browser.real_profile_pin = invalid.to_owned();
            assert!(config.validate().is_err(), "pin {invalid:?} must fail");
        }
        for invalid in ["../chrome", "chrome\n", "/usr/bin/chrome", "unknown"] {
            let mut config = HermesConfig::default();
            config.browser.real_profile_browser = invalid.to_owned();
            assert!(config.validate().is_err(), "browser {invalid:?} must fail");
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod fanout_config_tests {
    use std::cell::Cell;

    use super::*;

    #[test]
    fn fanout_limits_freeze_the_hard_concurrency_cap() {
        let config: HermesConfig =
            serde_yaml_ng::from_str("delegation:\n  max_concurrent_children: 2\n").unwrap();
        let limits = config.delegation.fanout_limits().unwrap();
        assert_eq!(limits.lane_width, 2);
        let zero: HermesConfig =
            serde_yaml_ng::from_str("delegation:\n  max_concurrent_children: 0\n").unwrap();
        assert_eq!(zero.delegation.fanout_limits().unwrap().lane_width, 1);
    }

    #[test]
    fn retired_delegation_knobs_are_ignored_gracefully() {
        let config: HermesConfig = serde_yaml_ng::from_str(
            "delegation:\n  max_concurrent_children: 3\n  max_tasks_per_call: 40\n  \
             max_cost_usd_per_call: 0.1\n  max_spend_usd: '0.25'\n  prefix_stagger_seconds: 2\n",
        )
        .unwrap();
        assert_eq!(config.delegation.fanout_limits().unwrap().lane_width, 3);
        assert!(
            config
                .delegation
                .upstream
                .contains_key("max_tasks_per_call")
        );
        assert!(
            config
                .delegation
                .upstream
                .contains_key("max_cost_usd_per_call")
        );
        assert!(config.delegation.upstream.contains_key("max_spend_usd"));
        let non_number: HermesConfig =
            serde_yaml_ng::from_str("delegation:\n  max_cost_usd_per_call: not-a-number\n")
                .unwrap();
        assert!(
            non_number
                .delegation
                .upstream
                .contains_key("max_cost_usd_per_call")
        );
        let encoded = serde_yaml_ng::to_string(&config).unwrap();
        assert!(encoded.contains("prefix_stagger_seconds: 2"));
        let reloaded: HermesConfig = serde_yaml_ng::from_str(&encoded).unwrap();
        assert_eq!(reloaded.delegation, config.delegation);
        assert!(!reloaded.upstream.contains_key("delegation"));
    }

    #[test]
    fn fanout_configuration_is_read_exactly_once() {
        let reads = Cell::new(0_usize);
        let limits = read_fanout_limits(|| {
            reads.set(reads.get().saturating_add(1));
            let mut config = HermesConfig::default();
            config.delegation.max_concurrent_children = 3;
            Ok(config)
        })
        .unwrap();
        assert_eq!(limits.lane_width, 3);
        assert_eq!(reads.get(), 1);
    }

    #[test]
    fn unreadable_or_oversized_fanout_limits_fail_closed() {
        let unreadable = read_fanout_limits(|| {
            Err(HermesError::Config(
                "simulated unreadable config".to_owned(),
            ))
        });
        assert!(unreadable.is_err());
        let yaml = format!(
            "delegation:\n  max_concurrent_children: {}\n",
            MAX_FANOUT_LANE_WIDTH + 1
        );
        let oversized: HermesConfig = serde_yaml_ng::from_str(&yaml).unwrap();
        assert!(oversized.delegation.fanout_limits().is_err());
    }

    #[test]
    fn default_fanout_limits_stay_compact() {
        let config = HermesConfig::default();
        let limits = config.delegation.fanout_limits().unwrap();
        assert_eq!(limits.lane_width, 10);
        let encoded = serde_yaml_ng::to_string(&config).unwrap();
        assert!(!encoded.contains("delegation:"));
        assert!(!is_known_upstream_config_key(
            "delegation.max_tasks_per_call"
        ));
        assert!(!is_known_upstream_config_key(
            "delegation.max_cost_usd_per_call"
        ));
    }

    #[test]
    fn user_config_edit_reloads_under_the_lock_and_keeps_concurrent_settings() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("config.yaml");
        let initial = HermesConfig {
            model: "first-model".to_owned(),
            ..HermesConfig::default()
        };
        initial.save_atomic(&path).unwrap();

        // A caller may have captured this copy before another process saved.
        let stale = HermesConfig::load(&path).unwrap();
        assert_eq!(stale.model, "first-model");

        // Another process saves a different setting between the stale read
        // and this edit.
        let mut concurrent = HermesConfig::load(&path).unwrap();
        concurrent.display.language = "zh".to_owned();
        concurrent.save_atomic(&path).unwrap();

        user_config_edit(&path, |config| {
            config.model = "second-model".to_owned();
            Ok(())
        })
        .unwrap();

        let saved = HermesConfig::load(&path).unwrap();
        assert_eq!(saved.model, "second-model");
        assert_eq!(saved.display.language, "zh");
    }

    #[test]
    fn user_config_edit_creates_a_missing_config_and_preserves_validation_failures() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("config.yaml");

        user_config_edit(&path, |config| {
            config.model = "created-model".to_owned();
            Ok(())
        })
        .unwrap();
        let created = HermesConfig::load(&path).unwrap();
        assert_eq!(created.model, "created-model");

        let original = std::fs::read(&path).unwrap();
        let error = user_config_edit(&path, |config| {
            config.display.language.clear();
            config.validate()
        });
        assert!(error.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }

    #[test]
    fn user_config_edit_serializes_two_edits_without_losing_either_key() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("config.yaml");
        HermesConfig::default().save_atomic(&path).unwrap();

        user_config_edit(&path, |config| {
            config.model = "one".to_owned();
            Ok(())
        })
        .unwrap();
        user_config_edit(&path, |config| {
            config.display.language = "fr".to_owned();
            Ok(())
        })
        .unwrap();

        let saved = HermesConfig::load(&path).unwrap();
        assert_eq!(saved.model, "one");
        assert_eq!(saved.display.language, "fr");
    }

    static SESSION_CWD_CLAIM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn session_cwd_claim_reapplies_only_into_a_local_staged_environment() {
        let _guard = SESSION_CWD_CLAIM_TEST_LOCK.lock().unwrap();
        clear_session_cwd_claim();
        let directory = tempfile::tempdir().unwrap();
        let claim = directory.path().to_path_buf();

        claim_session_cwd_for_backend(&claim, "local");
        assert_eq!(session_cwd_claim(), Some(claim.clone()));

        let mut staged = BTreeMap::new();
        reapply_session_cwd_claim(&mut staged);
        assert_eq!(
            staged.get("TERMINAL_CWD"),
            Some(&claim.to_string_lossy().into_owned())
        );

        // An already-current value is left untouched.
        let mut current = BTreeMap::new();
        current.insert(
            "TERMINAL_CWD".to_owned(),
            claim.to_string_lossy().into_owned(),
        );
        reapply_session_cwd_claim(&mut current);
        assert_eq!(
            current.get("TERMINAL_CWD"),
            Some(&claim.to_string_lossy().into_owned())
        );

        // A backend switch drops the claim and leaves the staged map alone.
        let mut remote = BTreeMap::new();
        remote.insert("TERMINAL_ENV".to_owned(), "docker".to_owned());
        reapply_session_cwd_claim(&mut remote);
        assert_eq!(remote.get("TERMINAL_CWD"), None);
        assert_eq!(session_cwd_claim(), None);

        clear_session_cwd_claim();
    }

    #[test]
    fn session_cwd_claim_ignores_a_non_local_backend() {
        let _guard = SESSION_CWD_CLAIM_TEST_LOCK.lock().unwrap();
        clear_session_cwd_claim();
        let directory = tempfile::tempdir().unwrap();

        claim_session_cwd_for_backend(directory.path(), "docker");

        assert_eq!(session_cwd_claim(), None);
        clear_session_cwd_claim();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod wave66a_config_tests {
    use std::cell::Cell;

    use serde_json::json;

    use super::*;

    #[test]
    fn backup_size_mismatch_never_reads_either_file() {
        let reads = Cell::new(0_usize);
        let equal = config_backup_contents_equal_with_sizes(1, 8 * 1024 * 1024, || {
            reads.set(reads.get().saturating_add(1));
            Ok((Vec::new(), Vec::new()))
        })
        .unwrap();
        assert!(!equal);
        assert_eq!(reads.get(), 0);

        let equal = config_backup_contents_equal_with_sizes(3, 3, || {
            reads.set(reads.get().saturating_add(1));
            Ok((b"one".to_vec(), b"two".to_vec()))
        })
        .unwrap();
        assert!(!equal);
        assert_eq!(reads.get(), 1);

        let equal = config_backup_contents_equal_with_sizes(3, 3, || {
            Ok((b"same".to_vec(), b"same".to_vec()))
        })
        .unwrap();
        assert!(equal);
    }

    #[test]
    fn backup_comparison_checks_lengths_then_bytes_on_disk() {
        let directory = tempfile::tempdir().unwrap();
        let current = directory.path().join("config.yaml");
        let backup = directory.path().join("backup.yaml");
        std::fs::write(&current, "abc").unwrap();
        std::fs::write(&backup, "abd").unwrap();
        assert!(!config_backup_contents_equal(&current, &backup).unwrap());
        std::fs::write(&backup, "abc").unwrap();
        assert!(config_backup_contents_equal(&current, &backup).unwrap());
        std::fs::write(&backup, "different length").unwrap();
        assert!(!config_backup_contents_equal(&current, &backup).unwrap());
    }

    #[test]
    fn backup_comparison_refuses_files_beyond_the_compare_cap() {
        let directory = tempfile::tempdir().unwrap();
        let current = directory.path().join("config.yaml");
        let backup = directory.path().join("backup.yaml");
        for path in [&current, &backup] {
            let file = std::fs::File::create(path).unwrap();
            file.set_len(MAX_BACKUP_COMPARE_BYTES + 1).unwrap();
        }
        assert!(config_backup_contents_equal(&current, &backup).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn backup_comparison_refuses_symlinks_and_fifos_without_reading_them() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let current = directory.path().join("config.yaml");
        std::fs::write(&current, "abc").unwrap();

        let link = directory.path().join("link.yaml");
        symlink(&current, &link).unwrap();
        assert!(config_backup_contents_equal(&current, &link).is_err());

        let fifo = directory.path().join("fifo.yaml");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo failed for {}", fifo.display());
        assert!(config_backup_contents_equal(&current, &fifo).is_err());
    }

    #[test]
    fn version_67_drops_only_the_seeded_local_whisper_model() {
        let mut config = json!({
            "_config_version": 66,
            "stt": {"local": {"model": "base"}},
            "display": {"language": "en"}
        });
        assert!(migrate_config_version_67(config.as_object_mut().unwrap()));
        assert_eq!(config["_config_version"], 67);
        assert!(config["stt"].get("local").is_none());
        assert_eq!(config["display"]["language"], "en");
        assert!(!migrate_config_version_67(config.as_object_mut().unwrap()));

        for model in ["small", "tinyasr", "custom"] {
            let mut explicit = json!({"stt": {"local": {"model": model, "language": "en"}}});
            assert!(!drop_seeded_whisper(explicit.as_object_mut().unwrap()));
            assert_eq!(explicit["stt"]["local"]["model"], model);
        }
    }

    #[test]
    fn version_68_keeps_an_explicit_base_model_when_crossing_from_67() {
        let mut config = json!({
            "_config_version": 67,
            "stt": {"local": {"model": "base"}},
            "display": {"language": "en"}
        });
        assert!(!migrate_config_version_67(config.as_object_mut().unwrap()));
        assert!(migrate_config_version_68(
            config.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(config["_config_version"], 68);
        assert_eq!(config["stt"]["local"]["model"], "base");
        assert_eq!(config["display"]["language"], "en");
        assert!(!migrate_config_version_68(
            config.as_object_mut().unwrap(),
            |_| None
        ));
    }

    #[test]
    fn version_68_records_irc_use_idempotently_before_stamping() {
        let mut from_env = json!({
            "_config_version": 67,
            "provider": "openai"
        });
        let env = |key: &str| match key {
            "IRC_SERVER" => Some("irc.example.org".to_owned()),
            "IRC_CHANNEL" => Some("#hermes".to_owned()),
            _ => None,
        };
        assert!(migrate_config_version_68(
            from_env.as_object_mut().unwrap(),
            env
        ));
        assert_eq!(from_env["_config_version"], 68);
        assert_eq!(from_env["_left_core_used"], json!(["irc"]));
        assert!(!migrate_config_version_68(
            from_env.as_object_mut().unwrap(),
            env
        ));
        assert_eq!(from_env["_left_core_used"], json!(["irc"]));

        let mut from_config = json!({
            "_config_version": 66,
            "platforms": {
                "irc": {"extra": {"server": "irc.example.org", "channel": "#hermes"}}
            }
        });
        assert!(migrate_config_versions(
            from_config.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(from_config["_config_version"], 68);
        assert_eq!(from_config["_left_core_used"], json!(["irc"]));

        // Partial credentials alone do not record core-era IRC use.
        let mut partial = json!({"_config_version": 67});
        assert!(migrate_config_version_68(
            partial.as_object_mut().unwrap(),
            |key| (key == "IRC_SERVER").then(|| "irc.example.org".to_owned())
        ));
        assert_eq!(partial["_config_version"], 68);
        assert!(partial.get("_left_core_used").is_none());
    }

    #[test]
    fn first_stamp_records_irc_on_an_unversioned_legacy_home() {
        let on_disk = json!({
            "platforms": {
                "irc": {"enabled": true}
            },
            "stt": {"local": {"model": "base"}}
        });
        let mut to_write = on_disk.clone();
        note_first_config_stamp_with_env(
            &on_disk,
            to_write.as_object_mut().unwrap(),
            &BTreeSet::new(),
            |_| None,
        );
        assert_eq!(to_write["_config_version"], CURRENT_CONFIG_VERSION);
        assert_eq!(to_write["_left_core_used"], json!(["irc"]));
        assert!(to_write["stt"].get("local").is_none());
    }

    #[test]
    fn stamped_configs_keep_their_choices_and_stamp() {
        // A stamped configuration keeps an explicit `stt.local.model: base`
        // through a first-stamp pass: only values carried over from an
        // unstamped file are reset.
        let on_disk = json!({
            "_config_version": 67,
            "stt": {"local": {"model": "base"}}
        });
        let mut to_write = on_disk.clone();
        note_first_config_stamp(
            &on_disk,
            to_write.as_object_mut().unwrap(),
            &BTreeSet::new(),
        );
        assert_eq!(to_write["stt"]["local"]["model"], "base");
        assert_eq!(to_write["_config_version"], 67);

        // A configuration stamped at the current version (68, the left-core
        // IRC record step) is never downgraded and its choices are untouched.
        let mut sixty_eight = json!({
            "_config_version": 68,
            "stt": {"local": {"model": "base"}}
        });
        assert!(!migrate_config_version_67(
            sixty_eight.as_object_mut().unwrap()
        ));
        assert!(!migrate_config_version_68(
            sixty_eight.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(sixty_eight["_config_version"], 68);
        assert_eq!(sixty_eight["stt"]["local"]["model"], "base");

        // A home stamped one version back keeps its explicit model when the
        // v68 left-core step advances the stamp.
        let mut sixty_seven = json!({
            "_config_version": 67,
            "stt": {"local": {"model": "base"}}
        });
        assert!(!migrate_config_version_67(
            sixty_seven.as_object_mut().unwrap()
        ));
        assert!(migrate_config_version_68(
            sixty_seven.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(sixty_seven["_config_version"], CURRENT_CONFIG_VERSION);
        assert_eq!(sixty_seven["stt"]["local"]["model"], "base");

        // A stamp the migration cannot read fails closed without rewriting.
        let mut unreadable = json!({
            "_config_version": "sixty-seven",
            "stt": {"local": {"model": "base"}}
        });
        assert!(!migrate_config_version_67(
            unreadable.as_object_mut().unwrap()
        ));
        assert!(!migrate_config_version_68(
            unreadable.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(unreadable["_config_version"], "sixty-seven");
        assert_eq!(unreadable["stt"]["local"]["model"], "base");

        // An unstamped file still migrates to the current version.
        let mut unstamped = json!({"stt": {"local": {"model": "base"}}});
        assert!(migrate_config_versions(
            unstamped.as_object_mut().unwrap(),
            |_| None
        ));
        assert_eq!(unstamped["_config_version"], CURRENT_CONFIG_VERSION);
        assert!(unstamped["stt"].get("local").is_none());
    }

    #[test]
    fn first_stamp_preserves_a_new_explicit_base_choice() {
        let on_disk = json!({"stt": {"local": {"model": "base"}}});
        let mut to_write = json!({"stt": {"local": {"model": "base"}}});
        let preserved = BTreeSet::from(["stt.local.model".to_owned()]);
        note_first_config_stamp(&on_disk, to_write.as_object_mut().unwrap(), &preserved);
        assert_eq!(to_write["stt"]["local"]["model"], "base");
        assert_eq!(to_write["_config_version"], CURRENT_CONFIG_VERSION);

        let mut inherited = to_write.clone();
        note_first_config_stamp(
            &on_disk,
            inherited.as_object_mut().unwrap(),
            &BTreeSet::new(),
        );
        assert!(inherited["stt"].get("local").is_none());
        assert_eq!(version_before_choice("stt.local.model", " base "), 67);
        assert_eq!(version_before_choice("lsp", "anything"), 60);
        assert_eq!(version_before_choice("model", "base"), 0);
        assert!(config_choice_needs_migration(None, 67));
        assert!(config_choice_needs_migration(Some(66), 67));
        assert!(!config_choice_needs_migration(Some(67), 67));
        assert!(!config_choice_needs_migration(None, 0));
    }

    #[test]
    fn lsp_edits_wait_for_the_version_60_reset_unless_already_disabled() {
        assert_eq!(version_before_choice("lsp.enabled", "true"), 60);
        assert_eq!(version_before_choice("lsp.enabled", " yes "), 60);
        assert_eq!(version_before_choice("lsp.enabled", "1"), 60);
        for disabled in ["false", "no", "off", "0"] {
            assert_eq!(
                version_before_choice("lsp.enabled", disabled),
                0,
                "{disabled}"
            );
        }
        assert_eq!(version_before_choice("lsp.install_strategy", "auto"), 60);
        assert_eq!(version_before_choice("lsp.install_strategy", " manual "), 0);
        assert_eq!(version_before_choice("lsp.install_strategy", "MANUAL"), 0);
        assert_eq!(version_before_choice("lsp", "{}"), 60);
        assert_eq!(version_before_choice("lsp.other", "x"), 0);
    }

    #[test]
    fn removed_provider_requires_positive_evidence_and_no_ambiguity() {
        let mut facts = ProviderRemovalFacts {
            resolution: RuntimeProviderResolution::InvalidProvider,
            ..ProviderRemovalFacts::default()
        };
        assert!(provider_removed("custom:missing", &facts).unwrap());
        assert!(!provider_removed("auto", &facts).unwrap());
        for built_in in [
            "deepseek",
            "DeepSeek",
            "claude",
            "anthropic",
            "openai",
            "gemini",
            "google",
            "vertex",
            "vertexai",
            "openrouter",
            "nous",
            "nousresearch",
            "groq",
            "together",
            "together-ai",
            "mistral",
            "fireworks",
            "cerebras",
            "xai",
            "x.ai",
            "grok",
            "ollama",
            "ollama-cloud",
            "lmstudio",
            "lm-studio",
            "lm_studio",
            "vllm",
            "llama.cpp",
            "bedrock",
            "aws",
            "azure",
            "azure-foundry",
            "copilot",
            "codex",
            "openai-codex",
            "chatgpt",
            "huggingface",
            "hf",
            "deepinfra",
            "perplexity",
            "moa",
            "local",
            "custom",
        ] {
            assert!(
                !provider_removed(built_in, &facts).unwrap(),
                "{built_in} must never be treated as removed"
            );
        }

        facts.custom_provider_names.insert("Saved Relay".to_owned());
        assert!(!provider_removed("custom:saved relay", &facts).unwrap());
        facts.custom_provider_names.clear();
        facts.install_hint_available = true;
        assert!(!provider_removed("custom:missing", &facts).unwrap());
        facts.install_hint_available = false;
        facts.plugin_directory_present = true;
        assert!(!provider_removed("custom:missing", &facts).unwrap());
        facts.plugin_directory_present = false;
        facts.plugin_load_failed = true;
        assert!(!provider_removed("custom:missing", &facts).unwrap());
        facts.plugin_load_failed = false;
        facts.resolution = RuntimeProviderResolution::Resolved;
        assert!(!provider_removed("custom:missing", &facts).unwrap());

        facts.resolution = RuntimeProviderResolution::InvalidProvider;
        facts.config_readable = false;
        assert!(provider_removed("custom:missing", &facts).is_err());
        facts.config_exists = false;
        assert!(!provider_removed("custom:missing", &facts).unwrap());
    }

    #[test]
    fn subscription_defaults_prefer_usable_local_transcription() {
        let unavailable = LocalSttAvailability::default();
        let installable = LocalSttAvailability {
            installable: true,
            ..LocalSttAvailability::default()
        };
        let installed = LocalSttAvailability {
            backend_installed: true,
            ..LocalSttAvailability::default()
        };
        let custom = LocalSttAvailability {
            custom_command_configured: true,
            ..LocalSttAvailability::default()
        };
        assert_eq!(automatic_stt_provider(true, unavailable), "openai");
        assert_eq!(automatic_stt_provider(false, unavailable), "local");
        for local in [installable, installed, custom] {
            assert!(local.usable());
            assert_eq!(automatic_stt_provider(true, local), "local");
            assert!(!managed_stt_default_allowed(local, true));
            assert_eq!(direct_stt_label(local), "the free model on this machine");
        }
        assert!(managed_stt_default_allowed(unavailable, true));
        assert!(!managed_stt_default_allowed(unavailable, false));
        assert!(stt_has_direct_credentials(false, false, false, installed));
        assert!(stt_has_direct_credentials(true, false, false, unavailable));
        assert!(!stt_has_direct_credentials(
            false,
            false,
            false,
            unavailable
        ));
        assert_eq!(LOCAL_STT_PROVIDER_LABEL, "Local transcription");
        assert_eq!(DEFAULT_LOCAL_STT_MODEL, "tinyasr");
    }

    const CANONICAL_IDS: &[&str] = &[
        "openai",
        "openai-api",
        "openrouter",
        "nous",
        "moa",
        "custom",
        "groq",
        "deepinfra",
        "together",
        "minimax",
        "ollama-cloud",
        "deepseek",
        "xai",
        "zai",
        "kimi-coding",
        "kimi-coding-cn",
        "stepfun",
        "minimax-oauth",
        "minimax-cn",
        "arcee",
        "gmi",
        "kilocode",
        "opencode-zen",
        "opencode-go",
        "bedrock",
        "azure-foundry",
        "ai-gateway",
        "qwen-oauth",
        "nvidia",
        "huggingface",
        "vertex",
        "xiaomi",
        "tencent-tokenhub",
        "tencent-tokenplan",
        "novita",
        "fireworks",
        "anthropic",
        "openai-codex",
        "alibaba",
        "xai-oauth",
        "lmstudio",
        "actual",
        "upstage",
        "nebius-token-factory",
        "commandcode",
    ];
    const ALIAS_KEYS: &[&str] = &[
        "claude",
        "claude-code",
        "chatgpt",
        "chatgpt-codex",
        "codex",
        "openai_codex",
        "openai codex",
        "vertex-ai",
        "vertexai",
        "google-vertex",
        "gcp-vertex",
        "glm",
        "z-ai",
        "z.ai",
        "zhipu",
        "x-ai",
        "x.ai",
        "grok",
        "grok-oauth",
        "x-ai-oauth",
        "xai-grok-oauth",
        "nim",
        "nvidia-nim",
        "build-nvidia",
        "nemotron",
        "kimi",
        "moonshot",
        "kimi-cn",
        "moonshot-cn",
        "step",
        "stepfun-coding-plan",
        "minimax-china",
        "minimax_cn",
        "minimax-portal",
        "minimax-global",
        "minimax_oauth",
        "opencode",
        "zen",
        "go",
        "opencode-go-sub",
        "aigateway",
        "vercel",
        "vercel-ai-gateway",
        "kilo",
        "kilo-code",
        "kilo-gateway",
        "deep-seek",
        "dashscope",
        "aliyun",
        "qwen",
        "alibaba-cloud",
        "qwen-portal",
        "hf",
        "hugging-face",
        "huggingface-hub",
        "novita-ai",
        "novitaai",
        "mimo",
        "xiaomi-mimo",
        "tencent",
        "tokenhub",
        "tencent-cloud",
        "tencentmaas",
        "tokenplan",
        "tencent-lkeap",
        "aws",
        "aws-bedrock",
        "amazon-bedrock",
        "amazon",
        "arcee-ai",
        "arceeai",
        "gmi-cloud",
        "gmicloud",
        "fireworks-ai",
        "fw",
        "actual-computer",
        "actualcomputer",
        "aci",
        "nebius",
        "nebius-tokenfactory",
        "nebius-tf",
        "token-factory",
        "tokenfactory",
        "lm-studio",
        "lm_studio",
        "ollama",
        "local",
        "vllm",
        "llamacpp",
        "llama.cpp",
        "llama-cpp",
        "ollama_cloud",
        "nous-portal",
        "nousresearch",
        "nous portal",
        "together-ai",
    ];
    const RESERVED_NAMES: &[&str] = &[
        "",
        "auto",
        "compatible",
        "custom",
        "default",
        "local",
        "moa",
    ];

    #[test]
    fn never_drop_covers_all_provider_ids_aliases_and_reserved_names() {
        assert!(
            NEVER_DROP.windows(2).all(|pair| pair[0] < pair[1]),
            "NEVER_DROP must be strictly sorted"
        );
        let unique = NEVER_DROP.iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(
            unique.len(),
            NEVER_DROP.len(),
            "NEVER_DROP must not contain duplicate names"
        );
        for &name in CANONICAL_IDS {
            assert!(
                NEVER_DROP.contains(&name),
                "canonical provider id '{name}' is missing from NEVER_DROP"
            );
        }
        for &name in ALIAS_KEYS {
            assert!(
                NEVER_DROP.contains(&name),
                "provider alias '{name}' is missing from NEVER_DROP"
            );
        }
        for &name in KNOWN_FALLBACK_PROVIDERS {
            assert!(
                NEVER_DROP.contains(&name),
                "curated preset '{name}' is missing from NEVER_DROP"
            );
        }
        for &name in RESERVED_NAMES {
            assert!(
                NEVER_DROP.contains(&name),
                "reserved provider name '{name}' is missing from NEVER_DROP"
            );
        }
    }
}
