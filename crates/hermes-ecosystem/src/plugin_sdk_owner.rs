//! Owning-profile isolation for plugin secrets, settings, media, and saved platforms.
//!
//! A plugin always has an owning profile, while its callback thread may carry no
//! profile, another profile, or only a host-start snapshot. [`OwnerProfilePolicy`]
//! selects the only safe binding for each of those cases. Launch-only values are
//! available solely to the launch profile; all other fresh bindings read files
//! without process-environment fallback and defer terminal hydration.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesResult, SecretScope};
use serde_yaml_ng::{Mapping, Value};
use zeroize::Zeroizing;

use crate::plugin_sdk_config_services::{PluginEnvDeclaration, PluginSecretsService};

const MAX_PROFILE_CONFIG_BYTES: u64 = 1024 * 1024;

/// How a callback reached its host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileBindingKind {
    /// A live turn owns its current secret and terminal snapshots.
    Turn,
    /// A hosted plugin start retained only its initial snapshot.
    HostStart,
}

/// The ambiguous ambient state supplied by a callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileCaller {
    /// A plugin-created thread with no profile inherited.
    Unbound,
    /// A callback carrying a scope that may belong to any profile.
    Bound {
        /// Profile named by that scope.
        home: PathBuf,
        /// Whether this is a live turn or a host-start snapshot.
        kind: ProfileBindingKind,
        /// Current terminal backend, when one was explicitly bound.
        terminal: Option<String>,
        /// Current values, held only to serve a live turn of the same profile.
        secrets: ProfileValues,
    },
}

impl ProfileCaller {
    /// Build an unbound caller.
    pub const fn unbound() -> Self {
        Self::Unbound
    }

    /// Build a live-turn binding with no secret values.
    pub fn turn(home: impl Into<PathBuf>, terminal: Option<&str>) -> Self {
        Self::bound(home, ProfileBindingKind::Turn, terminal, BTreeMap::new())
    }

    /// Build a host-start binding. These snapshots are never a fresh-read source.
    pub fn host_start(home: impl Into<PathBuf>, terminal: Option<&str>) -> Self {
        Self::bound(
            home,
            ProfileBindingKind::HostStart,
            terminal,
            BTreeMap::new(),
        )
    }

    /// Build a binding with detached values.
    pub fn bound(
        home: impl Into<PathBuf>,
        kind: ProfileBindingKind,
        terminal: Option<&str>,
        secrets: BTreeMap<String, String>,
    ) -> Self {
        Self::Bound {
            home: home.into(),
            kind,
            terminal: terminal.map(str::to_owned),
            secrets: ProfileValues::new(secrets),
        }
    }
}

/// Detached values with redacted diagnostics.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProfileValues {
    values: BTreeMap<String, Zeroizing<String>>,
}

impl ProfileValues {
    /// Copy ordinary strings into zeroizing storage.
    pub fn new(values: BTreeMap<String, String>) -> Self {
        Self {
            values: values
                .into_iter()
                .map(|(key, value)| (key, Zeroizing::new(value)))
                .collect(),
        }
    }

    /// Read one value without exposing it through diagnostics.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(|value| value.as_str())
    }

    /// Insert one value.
    pub fn insert(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.values
            .insert(name.into(), Zeroizing::new(value.into()));
    }

    /// Number of retained values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether no values are retained.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl fmt::Debug for ProfileValues {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProfileValues")
            .field("names", &self.values.keys().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}

/// The exact binding an operation must use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnerBinding {
    /// Reuse a live turn of this same profile.
    CurrentTurn {
        /// Terminal snapshot retained by that turn.
        terminal: Option<String>,
        /// Secret snapshot retained by that turn.
        secrets: ProfileValues,
    },
    /// Use the single-profile launch environment as a fallback.
    LaunchProcess {
        /// Launch-only values and terminal options.
        overlay: ProfileProcessOverlay,
    },
    /// Bind the owner's current files with no ambient secret or terminal fallback.
    FreshOwner {
        /// Secret hydration is deferred to avoid recursive secret-source loads.
        hydrate_secrets: bool,
        /// Terminal policy still binds to the owner, but ambient inheritance is not used.
        defer_terminal: bool,
    },
}

/// Values supplied only by the launching process.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProfileProcessOverlay {
    secrets: ProfileValues,
    terminal: Option<String>,
}

impl ProfileProcessOverlay {
    /// Build a launch overlay, with no values supplied for any other profile.
    pub fn new(values: BTreeMap<String, String>, terminal: Option<&str>) -> Self {
        Self {
            secrets: ProfileValues::new(values),
            terminal: terminal.map(str::to_owned),
        }
    }

    /// One launch-only value.
    pub fn secret(&self, name: &str) -> Option<&str> {
        self.secrets.get(name)
    }

    /// Launch-only terminal backend.
    pub fn terminal(&self) -> Option<&str> {
        self.terminal.as_deref()
    }
}

impl fmt::Debug for ProfileProcessOverlay {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProfileProcessOverlay")
            .field("secrets", &self.secrets)
            .field("terminal", &self.terminal)
            .finish()
    }
}

/// Profile selection policy shared by secrets, media, settings, and sandbox work.
#[derive(Debug, Clone)]
pub struct OwnerProfilePolicy {
    owner: PathBuf,
    launch: PathBuf,
    multiplexed: bool,
    overlay: ProfileProcessOverlay,
}

impl OwnerProfilePolicy {
    /// Bind operations to `owner`, never to whichever profile happens to call.
    pub fn new(
        owner: impl Into<PathBuf>,
        launch: impl Into<PathBuf>,
        multiplexed: bool,
        overlay: ProfileProcessOverlay,
    ) -> HermesResult<Self> {
        let owner = normalize_profile_home(&owner.into())?;
        let launch = normalize_profile_home(&launch.into())?;
        Ok(Self {
            owner,
            launch,
            multiplexed,
            overlay,
        })
    }

    /// A single-profile policy whose launch and owner are identical.
    pub fn single(home: impl Into<PathBuf>, overlay: ProfileProcessOverlay) -> HermesResult<Self> {
        let home = home.into();
        Self::new(home.clone(), home, false, overlay)
    }

    /// The profile every operation must serve.
    pub fn owner(&self) -> &Path {
        &self.owner
    }

    /// The launch profile, whose process-only values are otherwise isolated.
    pub fn launch(&self) -> &Path {
        &self.launch
    }

    /// Select a binding without reading any file or secret.
    pub fn binding(&self, caller: &ProfileCaller) -> OwnerBinding {
        match caller {
            ProfileCaller::Bound {
                home,
                kind,
                terminal,
                secrets,
            } if home == &self.owner && *kind == ProfileBindingKind::Turn => {
                OwnerBinding::CurrentTurn {
                    terminal: terminal.clone(),
                    secrets: secrets.clone(),
                }
            }
            ProfileCaller::Unbound if !self.multiplexed && self.owner == self.launch => {
                OwnerBinding::LaunchProcess {
                    overlay: self.overlay.clone(),
                }
            }
            _ => OwnerBinding::FreshOwner {
                hydrate_secrets: false,
                defer_terminal: true,
            },
        }
    }

    /// Read a fresh non-empty secret for this owner.
    pub fn secret(
        &self,
        caller: &ProfileCaller,
        name: &str,
    ) -> HermesResult<Option<Zeroizing<String>>> {
        match self.binding(caller) {
            OwnerBinding::CurrentTurn { secrets, .. } => Ok(secrets
                .get(name)
                .filter(|value| !value.is_empty())
                .map(|value| Zeroizing::new(value.to_owned()))),
            OwnerBinding::LaunchProcess { overlay } => {
                let file = load_owner_secrets(&self.owner)?;
                Ok(file.get(name).or_else(|| {
                    overlay
                        .secret(name)
                        .filter(|value| !value.is_empty())
                        .map(|value| Zeroizing::new(value.to_owned()))
                }))
            }
            OwnerBinding::FreshOwner { .. } => Ok(load_owner_secrets(&self.owner)?.get(name)),
        }
    }

    /// Resolve the terminal policy without allowing another profile's policy to leak.
    pub fn terminal(&self, caller: &ProfileCaller) -> HermesResult<String> {
        match self.binding(caller) {
            OwnerBinding::CurrentTurn { terminal, .. } => {
                Ok(terminal.unwrap_or_else(|| "local".to_owned()))
            }
            OwnerBinding::LaunchProcess { overlay } => {
                if let Some(terminal) = overlay.terminal() {
                    return Ok(terminal.to_owned());
                }
                Ok(config_string(&self.owner, &["terminal", "backend"])?
                    .unwrap_or_else(|| "local".to_owned()))
            }
            OwnerBinding::FreshOwner { .. } => {
                Ok(config_string(&self.owner, &["terminal", "backend"])?
                    .unwrap_or_else(|| "local".to_owned()))
            }
        }
    }

    /// Read `display.language`, preferring this profile's live environment.
    pub fn language(&self, caller: &ProfileCaller) -> HermesResult<Option<String>> {
        if let Some(language) = self.secret(caller, "HERMES_LANGUAGE")?
            && !language.is_empty()
        {
            return Ok(Some(language.as_str().to_owned()));
        }
        config_string(&self.owner, &["display", "language"])
    }

    /// Run a media operation only in this profile, refusing any other bound profile.
    pub fn media<T>(
        &self,
        caller: &ProfileCaller,
        operation: impl FnOnce(&Path, &str) -> HermesResult<T>,
    ) -> HermesResult<T> {
        if let ProfileCaller::Bound { home, .. } = caller
            && home != &self.owner
        {
            return Err(HermesError::Security(
                "plugin media belongs to another profile".to_owned(),
            ));
        }
        let terminal = self.terminal(caller)?;
        operation(&self.owner, &terminal)
    }
}

fn normalize_profile_home(home: &Path) -> HermesResult<PathBuf> {
    if home.as_os_str().is_empty() || !home.is_absolute() {
        return Err(HermesError::Validation(
            "a profile home must be an absolute path".to_owned(),
        ));
    }
    let mut normalized = PathBuf::new();
    for component in home.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir | Component::Normal(_) => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(HermesError::Security(
                    "a profile home must not contain parent traversal".to_owned(),
                ));
            }
        }
    }
    Ok(normalized)
}

fn load_owner_secrets(home: &Path) -> HermesResult<SecretScope> {
    SecretScope::load(&home.join(".env"), false).map_err(|_| {
        HermesError::Security("the owning profile's secret store is unavailable".to_owned())
    })
}

fn read_config(home: &Path) -> HermesResult<Value> {
    let path = home.join("config.yaml");
    let Some((file, metadata)) = hermes_core::open_regular_nofollow(&path, "profile config", false)
        .map_err(|_| config_unavailable())?
    else {
        return Ok(Value::Mapping(Mapping::new()));
    };
    if metadata.len() > MAX_PROFILE_CONFIG_BYTES {
        return Err(config_unavailable());
    }
    let mut bytes = Vec::new();
    file.take(MAX_PROFILE_CONFIG_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|_| config_unavailable())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_PROFILE_CONFIG_BYTES {
        return Err(config_unavailable());
    }
    serde_yaml_ng::from_slice(&bytes).map_err(|_| config_unavailable())
}

fn config_unavailable() -> HermesError {
    HermesError::Config("the owning profile's configuration is unavailable".to_owned())
}

fn config_string(home: &Path, path: &[&str]) -> HermesResult<Option<String>> {
    Ok(config_value(home, path)?
        .and_then(|value| value.as_str().map(str::to_owned))
        .filter(|value| !value.is_empty()))
}

fn config_value(home: &Path, path: &[&str]) -> HermesResult<Option<Value>> {
    let mut current = read_config(home)?;
    for segment in path {
        let Value::Mapping(mapping) = current else {
            return Ok(None);
        };
        let Some(value) = mapping.get(Value::from(*segment)) else {
            return Ok(None);
        };
        current = value.clone();
    }
    Ok(Some(current))
}

/// A declared-secret facade bound to one profile's `.env` file.
#[derive(Debug)]
pub struct OwnerSecrets {
    policy: OwnerProfilePolicy,
    service: PluginSecretsService,
}

impl OwnerSecrets {
    /// Bind a service with declarations for every installed plugin.
    pub fn new(
        policy: OwnerProfilePolicy,
        declarations: impl IntoIterator<Item = PluginEnvDeclaration>,
    ) -> HermesResult<Self> {
        let mut service = PluginSecretsService::new(policy.owner().join(".env"));
        for declaration in declarations {
            service.declare(declaration)?;
        }
        Ok(Self { policy, service })
    }

    /// Read a declared secret in the owner scope selected for `caller`.
    pub fn get(
        &self,
        caller: &ProfileCaller,
        plugin: &str,
        name: &str,
    ) -> HermesResult<Option<Zeroizing<String>>> {
        self.service.check_read(plugin, name)?;
        self.policy.secret(caller, name)
    }

    /// Persist a declared secret only to this profile, without ending an ambient turn.
    pub fn set(&self, plugin: &str, name: &str, value: &Zeroizing<String>) -> HermesResult<()> {
        self.service.set(plugin, name, value)
    }

    /// Delete a declared secret only in this profile.
    pub fn delete(
        &self,
        plugin: &str,
        name: &str,
    ) -> HermesResult<crate::plugin_sdk_config_services::SecretsDeleteReceipt> {
        self.service.delete(plugin, name)
    }
}

/// Static manifest facts used by a dashboard's unloaded-platform reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformManifest {
    /// Stable plugin identity.
    pub plugin: String,
    /// Whether this is a platform plugin rather than a tool plugin.
    pub platform_plugin: bool,
    /// Whether core bundled this plugin and may use core's platform name.
    pub bundled: bool,
    /// Every platform named by `provides_platforms`, including the derived one.
    pub platforms: BTreeSet<String>,
    /// Whether activation has completed rather than still being set up or deferred.
    pub loaded: bool,
}

impl PlatformManifest {
    /// Build a manifest whose derived platform is included in `platforms`.
    pub fn new(
        plugin: &str,
        platform_plugin: bool,
        bundled: bool,
        platforms: impl IntoIterator<Item = String>,
        loaded: bool,
    ) -> Self {
        Self {
            plugin: plugin.to_owned(),
            platform_plugin,
            bundled,
            platforms: platforms.into_iter().collect(),
            loaded,
        }
    }

    fn names_alone(&self, name: &str, manifests: &[Self], registered: &BTreeSet<String>) -> bool {
        if !self.platform_plugin
            || !self.platforms.contains(name)
            || (!self.bundled && registered.contains(&format!("core:{name}")))
            || registered_platform(name, registered)
        {
            return false;
        }
        !manifests.iter().any(|other| {
            other.plugin != self.plugin && other.platform_plugin && other.platforms.contains(name)
        })
    }
}

fn registered_platform(name: &str, registered: &BTreeSet<String>) -> bool {
    registered.contains(name)
        || registered.iter().any(|registration| {
            registration
                .split_once(':')
                .is_some_and(|(_, platform)| platform == name)
        })
}

/// Saved home chat, detached from the platform registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SavedHomeChat {
    /// Platform-specific chat identifier.
    pub chat_id: String,
    /// Display label, defaulting to `Home` in the configuration reader.
    pub name: String,
    /// Optional forum thread.
    pub thread_id: Option<String>,
}

/// Saved settings returned only after the platform-ownership check.
#[derive(Clone)]
pub struct SavedPlatformSettings {
    /// Whether the configuration enables the platform.
    pub enabled: bool,
    /// Saved credential, never exposed through `Debug`.
    pub token: Option<Zeroizing<String>>,
    /// Optional home chat, readable even without a registered platform adapter.
    pub home_channel: Option<SavedHomeChat>,
    /// Remaining configuration fields, detached from the profile document.
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for SavedPlatformSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SavedPlatformSettings")
            .field("enabled", &self.enabled)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("home_channel", &self.home_channel)
            .field("extra_keys", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Registry and manifest inventory consulted before saved settings are read.
#[derive(Debug, Clone, Default)]
pub struct SavedPlatformPolicy {
    manifests: Vec<PlatformManifest>,
    registered: BTreeSet<String>,
}

impl SavedPlatformPolicy {
    /// Build a policy over all installed manifests and current registrations.
    pub fn new(manifests: Vec<PlatformManifest>, registered: BTreeSet<String>) -> Self {
        Self {
            manifests,
            registered,
        }
    }

    /// Register `name` for the exact completed plugin that owns the adapter.
    pub fn register(&mut self, plugin: &str, name: &str) {
        self.registered.insert(format!("{plugin}:{name}"));
    }

    /// Read saved settings when this plugin currently or unambiguously owns `name`.
    pub fn read(
        &self,
        plugin: &str,
        home: &Path,
        name: &str,
    ) -> HermesResult<SavedPlatformSettings> {
        let Some(manifest) = self
            .manifests
            .iter()
            .find(|manifest| manifest.plugin == plugin)
        else {
            return Err(not_owned(name));
        };
        let owns = if manifest.loaded {
            manifest.platform_plugin
                && manifest.platforms.contains(name)
                && self.registered.contains(&format!("{plugin}:{name}"))
        } else {
            manifest.names_alone(name, &self.manifests, &self.registered)
        };
        if !owns {
            return Err(not_owned(name));
        }
        saved_platform_settings(home, name)
    }
}

fn not_owned(name: &str) -> HermesError {
    HermesError::Security(format!(
        "this plugin has not registered a platform named '{name}'"
    ))
}

/// Read a saved platform block without constructing a registered adapter.
pub fn saved_platform_settings(home: &Path, name: &str) -> HermesResult<SavedPlatformSettings> {
    let platform =
        config_value(home, &["platforms", name])?.unwrap_or_else(|| Value::Mapping(Mapping::new()));
    let Value::Mapping(mapping) = platform else {
        return Err(HermesError::Config(
            "saved platform settings must be a mapping".to_owned(),
        ));
    };
    let enabled = mapping
        .get(Value::from("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let token = mapping
        .get(Value::from("token"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(|value| Zeroizing::new(value.to_owned()));
    let home_channel = parse_home_chat(mapping.get(Value::from("home_channel")));
    let extra = mapping
        .into_iter()
        .filter_map(|(key, value)| key.as_str().map(str::to_owned).map(|key| (key, value)))
        .filter(|(key, _)| !matches!(key.as_str(), "enabled" | "token" | "home_channel"))
        .collect();
    Ok(SavedPlatformSettings {
        enabled,
        token,
        home_channel,
        extra,
    })
}

fn parse_home_chat(value: Option<&Value>) -> Option<SavedHomeChat> {
    let Some(Value::Mapping(chat)) = value else {
        return None;
    };
    let id = chat.get(Value::from("chat_id"))?;
    let chat_id = scalar_text(id);
    if chat_id.is_empty() {
        return None;
    }
    let name = chat
        .get(Value::from("name"))
        .map(scalar_text)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "Home".to_owned());
    let thread_id = chat
        .get(Value::from("thread_id"))
        .map(scalar_text)
        .filter(|thread| !thread.is_empty());
    Some(SavedHomeChat {
        chat_id,
        name,
        thread_id,
    })
}

fn scalar_text(value: &Value) -> String {
    match value {
        Value::Bool(value) => value.to_string(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => value.clone(),
        _ => String::new(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::plugin_sdk_config_services::SecretsDeleteReceipt;

    fn write_config(home: &Path, text: &str) {
        std::fs::write(home.join("config.yaml"), text).unwrap();
    }

    fn write_env(path: impl AsRef<Path>, text: &str) -> std::io::Result<()> {
        let path = path.as_ref();
        std::fs::write(path, text)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    }

    fn declaration(plugin: &str) -> PluginEnvDeclaration {
        PluginEnvDeclaration::new(plugin, &["KIT_KEY"], &[], &[]).unwrap()
    }

    #[test]
    fn profile_scope_never_uses_host_start_or_another_profiles_values() {
        let dirs = tempdir().unwrap();
        let launch = dirs.path().join("launch");
        let second = dirs.path().join("second");
        std::fs::create_dir(&launch).unwrap();
        std::fs::create_dir(&second).unwrap();
        write_env(launch.join(".env"), "").unwrap();
        write_env(second.join(".env"), "KIT_KEY=second\nHERMES_LANGUAGE=fr\n").unwrap();
        write_config(
            &second,
            "display: {language: pl}\nterminal: {backend: docker}\n",
        );
        let overlay = ProfileProcessOverlay::new(
            BTreeMap::from([
                ("KIT_KEY".to_owned(), "launch-only".to_owned()),
                ("HERMES_LANGUAGE".to_owned(), "tr".to_owned()),
            ]),
            Some("local"),
        );
        let policy = OwnerProfilePolicy::new(&second, &launch, false, overlay).unwrap();
        assert_eq!(
            policy
                .secret(&ProfileCaller::unbound(), "KIT_KEY")
                .unwrap()
                .unwrap()
                .as_str(),
            "second"
        );
        assert_eq!(
            policy
                .language(&ProfileCaller::unbound())
                .unwrap()
                .as_deref(),
            Some("fr")
        );
        assert_eq!(
            policy.terminal(&ProfileCaller::unbound()).unwrap(),
            "docker"
        );
        let borrowed = ProfileCaller::bound(
            &launch,
            ProfileBindingKind::Turn,
            Some("local"),
            BTreeMap::from([("KIT_KEY".to_owned(), "borrowed".to_owned())]),
        );
        assert_eq!(
            policy
                .secret(&borrowed, "KIT_KEY")
                .unwrap()
                .unwrap()
                .as_str(),
            "second"
        );
        let stale = ProfileCaller::bound(
            &second,
            ProfileBindingKind::HostStart,
            Some("local"),
            BTreeMap::from([("KIT_KEY".to_owned(), "stale".to_owned())]),
        );
        assert_eq!(
            policy.secret(&stale, "KIT_KEY").unwrap().unwrap().as_str(),
            "second"
        );
        write_env(second.join(".env"), "KIT_KEY=rotated\n").unwrap();
        assert_eq!(
            policy.secret(&stale, "KIT_KEY").unwrap().unwrap().as_str(),
            "rotated"
        );
        assert_eq!(policy.language(&stale).unwrap().as_deref(), Some("pl"));
        assert_eq!(policy.terminal(&stale).unwrap(), "docker");
        assert!(policy.media(&borrowed, |_, _| Ok(())).is_err());
    }

    #[test]
    fn launch_profile_alone_keeps_process_only_values() {
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("launch");
        std::fs::create_dir(&home).unwrap();
        write_env(home.join(".env"), "").unwrap();
        write_config(
            &home,
            "display: {language: pl}\nterminal: {backend: local}\n",
        );
        let overlay = ProfileProcessOverlay::new(
            BTreeMap::from([("KIT_KEY".to_owned(), "only-launch".to_owned())]),
            Some("docker"),
        );
        let policy = OwnerProfilePolicy::single(&home, overlay).unwrap();
        assert_eq!(
            policy
                .secret(&ProfileCaller::unbound(), "KIT_KEY")
                .unwrap()
                .unwrap()
                .as_str(),
            "only-launch"
        );
        assert_eq!(
            policy.terminal(&ProfileCaller::unbound()).unwrap(),
            "docker"
        );
        let multiplexed = OwnerProfilePolicy::new(
            &home,
            &home,
            true,
            ProfileProcessOverlay::new(BTreeMap::new(), Some("docker")),
        )
        .unwrap();
        assert!(
            multiplexed
                .secret(&ProfileCaller::unbound(), "KIT_KEY")
                .unwrap()
                .is_none()
        );
        assert_eq!(
            multiplexed.terminal(&ProfileCaller::unbound()).unwrap(),
            "local"
        );
    }

    #[test]
    fn declared_secret_writes_stay_in_the_owner_file() {
        let dirs = tempdir().unwrap();
        let launch = dirs.path().join("launch");
        let owner = dirs.path().join("owner");
        std::fs::create_dir(&launch).unwrap();
        std::fs::create_dir(&owner).unwrap();
        write_env(launch.join(".env"), "KIT_KEY=untouched\n").unwrap();
        write_env(owner.join(".env"), "").unwrap();
        let policy =
            OwnerProfilePolicy::new(&owner, &launch, true, ProfileProcessOverlay::default())
                .unwrap();
        let secrets = OwnerSecrets::new(policy, [declaration("kit")]).unwrap();
        let caller = ProfileCaller::turn(&launch, None);
        secrets
            .set("kit", "KIT_KEY", &Zeroizing::new("owner-key".to_owned()))
            .unwrap();
        assert_eq!(
            secrets
                .get(&caller, "kit", "KIT_KEY")
                .unwrap()
                .unwrap()
                .as_str(),
            "owner-key"
        );
        assert_eq!(
            std::fs::read_to_string(launch.join(".env")).unwrap(),
            "KIT_KEY=untouched\n"
        );
        assert!(secrets.get(&caller, "kit", "OPENAI_API_KEY").is_err());
        assert_eq!(
            secrets.delete("kit", "KIT_KEY").unwrap(),
            SecretsDeleteReceipt::Removed
        );
        assert!(secrets.get(&caller, "kit", "KIT_KEY").unwrap().is_none());
    }

    #[test]
    fn dashboard_reads_only_an_unambiguous_owned_platform() {
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        write_config(
            &home,
            "platforms:\n  push: {enabled: true, token: push-token, room: r, home_channel: {chat_id: 5}}\n  theirs: {enabled: true, token: theirs}\n  telegram: {enabled: true, token: native}\n",
        );
        let manifests = vec![
            PlatformManifest::new(
                "mobile",
                true,
                false,
                ["push", "theirs", "telegram"].map(str::to_owned),
                false,
            ),
            PlatformManifest::new("other", true, false, ["theirs"].map(str::to_owned), false),
            PlatformManifest::new("tool", false, false, ["push"].map(str::to_owned), false),
        ];
        let policy =
            SavedPlatformPolicy::new(manifests, BTreeSet::from(["core:telegram".to_owned()]));
        let saved = policy.read("mobile", &home, "push").unwrap();
        assert!(saved.enabled);
        assert_eq!(saved.token.as_ref().unwrap().as_str(), "push-token");
        assert_eq!(saved.home_channel.as_ref().unwrap().chat_id, "5");
        assert_eq!(saved.extra.get("room").and_then(Value::as_str), Some("r"));
        for name in ["theirs", "telegram", "unknown"] {
            assert!(policy.read("mobile", &home, name).is_err(), "{name}");
        }
        assert!(policy.read("tool", &home, "push").is_err());
        let debug = format!("{saved:?}");
        assert!(!debug.contains("push-token"));
    }

    #[test]
    fn live_and_setup_platforms_require_a_real_registration() {
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        write_config(&home, "platforms: {quiet: {token: saved}}");
        let manifests = vec![
            PlatformManifest::new("quiet", true, false, ["quiet".to_owned()], true),
            PlatformManifest::new("other", true, false, ["quiet".to_owned()], true),
        ];
        let mut policy = SavedPlatformPolicy::new(manifests, BTreeSet::new());
        assert!(policy.read("quiet", &home, "quiet").is_err());
        policy.register("other", "quiet");
        assert!(policy.read("quiet", &home, "quiet").is_err());
        assert!(policy.read("other", &home, "quiet").is_ok());
        let setting_up = SavedPlatformPolicy::new(
            vec![PlatformManifest::new(
                "quiet",
                true,
                false,
                ["quiet".to_owned()],
                false,
            )],
            BTreeSet::from(["other-platform".to_owned()]),
        );
        assert!(setting_up.read("quiet", &home, "quiet").is_ok());
    }

    #[test]
    fn saved_home_chat_matches_all_supported_shapes() {
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        for (raw, expected) in [
            (
                "{chat_id: 5, thread_id: 7, name: Lobby}",
                Some(("5", "Lobby", Some("7"))),
            ),
            ("{chat_id: 5}", Some(("5", "Home", None))),
            ("{chat_id: ''}", None),
            ("lobby", None),
            ("null", None),
        ] {
            write_config(
                &home,
                &format!("platforms: {{chat: {{home_channel: {raw}}}}}"),
            );
            let chat = saved_platform_settings(&home, "chat").unwrap().home_channel;
            assert_eq!(
                chat.as_ref().map(|chat| (
                    chat.chat_id.as_str(),
                    chat.name.as_str(),
                    chat.thread_id.as_deref()
                )),
                expected
            );
        }
    }

    #[test]
    fn oauth_manifest_cannot_borrow_qqbot_credentials() {
        let manifest: Value = serde_yaml_ng::from_str(
            "oauth:\n  - id: borrowed\n    authorize_url: https://auth.example.com/authorize\n    token_url: https://auth.example.com/token\n    scopes: [openid]\n    client_id_env: QQ_APP_ID\n    client_secret_env: QQ_CLIENT_SECRET\n    hosts: [api.example.com]\n",
        )
        .unwrap();
        let (clients, problems) = crate::plugin_sdk::parse_oauth_clients(&manifest);
        assert_eq!(clients, Vec::<crate::plugin_sdk::OAuthClientSpec>::new());
        assert!(problems.iter().any(|problem| problem.contains("QQ_APP_ID")));
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("QQ_CLIENT_SECRET"))
        );
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        write_env(home.join(".env"), "").unwrap();
        let declaration =
            PluginEnvDeclaration::new("qqbot", &["QQ_APP_ID", "QQ_CLIENT_SECRET"], &[], &[])
                .unwrap();
        let policy = OwnerProfilePolicy::single(&home, ProfileProcessOverlay::default()).unwrap();
        let secrets = OwnerSecrets::new(policy, [declaration]).unwrap();
        secrets
            .set(
                "qqbot",
                "QQ_CLIENT_SECRET",
                &Zeroizing::new("owned-setting".to_owned()),
            )
            .unwrap();
        assert_eq!(
            secrets
                .get(&ProfileCaller::unbound(), "qqbot", "QQ_CLIENT_SECRET")
                .unwrap()
                .unwrap()
                .as_str(),
            "owned-setting"
        );
    }

    #[test]
    fn read_config_rejects_oversized_profile_config() {
        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        assert_eq!(read_config(&home).unwrap(), Value::Mapping(Mapping::new()));

        let limit = usize::try_from(MAX_PROFILE_CONFIG_BYTES).unwrap();
        let oversized = format!("display:\n  language: {}\n", "a".repeat(limit));
        assert!(oversized.len() > limit);
        write_config(&home, &oversized);
        let error = read_config(&home).unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn read_config_rejects_symlinked_profile_config() {
        use std::os::unix::fs::symlink;

        let dirs = tempdir().unwrap();
        let home = dirs.path().join("home");
        std::fs::create_dir(&home).unwrap();
        let target = dirs.path().join("real.yaml");
        std::fs::write(&target, "display:\n  language: en\n").unwrap();
        symlink(&target, home.join("config.yaml")).unwrap();

        let error = read_config(&home).unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error}");
    }
}
