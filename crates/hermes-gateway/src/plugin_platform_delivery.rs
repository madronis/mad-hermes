//! Platform-owned settings, standalone routing, and delivery accounting.
//!
//! Configuration is resolved before a transport is built: declared environment
//! values override saved values, saved values override safe defaults, and an
//! explicit enablement choice is never rewritten. Secret material is available
//! only through accessors and is absent from debug output and public errors.
//!
//! Standalone routing chooses a live or standalone transport before text is
//! split, because the two can have different limits. [`run_platform_delivery`]
//! stops at the first failed chunk and preserves every accepted identifier and
//! confirmed prefix. A result with visible or uncertain delivery is never
//! reported as an ordinary, safely retryable failure.
//!
//! [`StreamConsumerDeliveryState`] applies the same accounting to edits and
//! fallback sends. Progress generations reject stale and duplicate work,
//! unconfirmed edits are bounded, and a known partial prefix produces only its
//! unseen tail.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, is_dangerous_env_key};
use serde_json::Value;

/// Maximum number of environment bindings in one platform declaration.
pub const MAX_PLATFORM_ENV_BINDINGS: usize = 128;
/// Maximum byte length of an environment name.
pub const MAX_PLATFORM_ENV_NAME_BYTES: usize = 128;
/// Maximum byte length of one scalar setting or environment value.
pub const MAX_PLATFORM_SETTING_BYTES: usize = 65_536;
/// Maximum number of settings retained for one platform.
pub const MAX_PLATFORM_SETTINGS: usize = 256;
/// Maximum number of Unicode scalar values in one logical send.
pub const MAX_PLATFORM_MESSAGE_CHARS: usize = 1_000_000;
/// Maximum UTF-8 byte length of one logical send.
pub const MAX_PLATFORM_MESSAGE_BYTES: usize = 4_194_304;
/// Maximum number of chunks hooks may receive for one logical send.
pub const MAX_DELIVERY_CHUNKS: usize = 1_024;
/// Maximum number of platform identifiers retained in one receipt.
pub const MAX_DELIVERED_IDS: usize = 1_024;
/// Maximum byte length of one platform message identifier.
pub const MAX_DELIVERED_ID_BYTES: usize = 256;
/// Maximum retained byte length of a sanitized delivery error.
pub const MAX_DELIVERY_ERROR_BYTES: usize = 1_024;
/// Maximum consecutive unconfirmed progress edits before recovery is required.
pub const MAX_UNCONFIRMED_PROGRESS_EDITS: u8 = 3;
/// Maximum attachments admitted by the default media policy.
pub const DEFAULT_MAX_MEDIA_ATTACHMENTS: usize = 16;

const MAX_PLATFORM_NAME_BYTES: usize = 64;
const MAX_PLATFORM_LABEL_BYTES: usize = 256;
const MAX_SETUP_STEPS: usize = 64;
const MAX_METADATA_DEPTH: usize = 8;
const MAX_METADATA_ITEMS: usize = 256;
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
const RESERVED_ENV_PREFIXES: &[&str] = &[
    "CARGO_", "DYLD_", "GATEWAY_", "HERMES_", "LC_", "LD_", "NODE_", "PYTHON_", "RUST_", "SSL_",
];
const INTERNAL_ENABLED_MARKER: &str = "_enabled_explicit";
const REDACTED: &str = "[redacted]";

fn config_error(message: impl Into<String>) -> HermesError {
    HermesError::Config(message.into())
}

fn security_error(message: impl Into<String>) -> HermesError {
    HermesError::Security(message.into())
}

fn bounded_text(value: &str, maximum: usize, label: &str) -> HermesResult<()> {
    if value.len() > maximum {
        return Err(config_error(format!(
            "{label} exceeds the {maximum}-byte limit"
        )));
    }
    if value.contains('\0') {
        return Err(config_error(format!("{label} contains a NUL byte")));
    }
    Ok(())
}

fn required_text(value: &str, maximum: usize, label: &str) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(config_error(format!("{label} is required")));
    }
    bounded_text(value, maximum, label)?;
    if value.chars().any(char::is_control) {
        return Err(config_error(format!(
            "{label} contains a control character"
        )));
    }
    Ok(())
}

fn valid_platform_name(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && characters.all(|character| {
            character.is_ascii_lowercase()
                || character.is_ascii_digit()
                || matches!(character, '_' | '-')
        })
}

fn valid_setting_name(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && characters.all(|character| {
            character.is_ascii_lowercase() || character.is_ascii_digit() || character == '_'
        })
}

fn valid_env_name(name: &str) -> bool {
    let mut characters = name.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    first.is_ascii_uppercase()
        && characters.all(|character| {
            character.is_ascii_uppercase() || character.is_ascii_digit() || character == '_'
        })
}

fn validate_env_name(name: &str) -> HermesResult<()> {
    if name.is_empty() {
        return Err(security_error("an environment name is required"));
    }
    if name.len() > MAX_PLATFORM_ENV_NAME_BYTES {
        return Err(security_error(format!(
            "environment name exceeds {MAX_PLATFORM_ENV_NAME_BYTES} bytes"
        )));
    }
    if !valid_env_name(name) {
        return Err(security_error(
            "environment name must match [A-Z][A-Z0-9_]*",
        ));
    }
    if RESERVED_ENV_NAMES.contains(&name)
        || is_dangerous_env_key(name)
        || RESERVED_ENV_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
    {
        return Err(security_error(
            "environment name is reserved by the runtime or host",
        ));
    }
    Ok(())
}

/// Value shape declared for one environment-backed platform setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformSettingKind {
    /// UTF-8 text without NUL bytes.
    Text,
    /// Credential text, redacted from diagnostics and forbidden in defaults.
    Secret,
    /// A strict boolean: true/false, yes/no, on/off, or one/zero.
    Boolean,
    /// A non-negative base-ten integer.
    UnsignedInteger,
    /// Comma-separated text entries; whitespace around entries is ignored.
    StringList,
}

/// Declares how one environment name hydrates one platform setting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformEnvBinding {
    /// Lowercase setting key, or a typed key such as `token` or `enabled`.
    pub setting: String,
    /// Uppercase environment variable name.
    pub env_name: String,
    /// Parser applied before the value reaches a plugin callback.
    pub kind: PlatformSettingKind,
    /// Whether a missing or empty value rejects resolution.
    pub required: bool,
    /// String form of the fallback parsed when config and environment omit it.
    pub default: Option<String>,
}

impl PlatformEnvBinding {
    /// Creates an optional binding with no default.
    pub fn new(setting: &str, env_name: &str, kind: PlatformSettingKind) -> Self {
        Self {
            setting: setting.to_owned(),
            env_name: env_name.to_owned(),
            kind,
            required: false,
            default: None,
        }
    }

    /// Creates a secret binding.
    pub fn secret(setting: &str, env_name: &str) -> Self {
        Self::new(setting, env_name, PlatformSettingKind::Secret)
    }

    /// Marks this binding required or optional.
    pub fn required(mut self, required: bool) -> Self {
        self.required = required;
        self
    }

    /// Supplies a non-secret default, validated again with the full spec.
    pub fn with_default(mut self, default: &str) -> Self {
        self.default = Some(default.to_owned());
        self
    }

    fn validate(&self) -> HermesResult<()> {
        validate_env_name(&self.env_name)?;
        if !valid_setting_name(&self.setting) || self.setting.len() > MAX_PLATFORM_NAME_BYTES {
            return Err(config_error(
                "setting keys must be bounded lowercase identifiers",
            ));
        }
        if self.setting.starts_with('_') || self.setting == INTERNAL_ENABLED_MARKER {
            return Err(security_error("setting key is reserved"));
        }
        if self.kind == PlatformSettingKind::Secret && self.default.is_some() {
            return Err(security_error(
                "secret environment bindings cannot declare defaults",
            ));
        }
        validate_core_binding(self)?;
        if self.setting == "home_channel" && self.default.is_some() {
            return Err(config_error("a home channel cannot have a static default"));
        }
        if let Some(default) = &self.default {
            parse_setting_value(self, default)?;
        }
        if self.setting == "home_channel" {
            validate_env_name(&format!("{}_NAME", self.env_name))?;
            validate_env_name(&format!("{}_THREAD_ID", self.env_name))?;
        }
        Ok(())
    }
}

fn validate_core_binding(binding: &PlatformEnvBinding) -> HermesResult<()> {
    let expected = match binding.setting.as_str() {
        "enabled" | "typing_indicator" => Some(PlatformSettingKind::Boolean),
        "token" | "api_key" => Some(PlatformSettingKind::Secret),
        "home_channel" | "reply_to_mode" | "typing_status_text" => Some(PlatformSettingKind::Text),
        _ => None,
    };
    if expected.is_some_and(|kind| kind != binding.kind) {
        return Err(config_error(format!(
            "setting '{}' has the wrong declared value shape",
            binding.setting
        )));
    }
    Ok(())
}

/// One prompt in a platform's setup flow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformSetupStep {
    /// Stable lowercase key used to retain the answer.
    pub key: String,
    /// Operator-facing instruction.
    pub prompt: String,
    /// Whether the answer is a credential and must be obscured by a terminal.
    pub secret: bool,
    /// Whether setup may continue without an answer.
    pub optional: bool,
    /// Environment binding this step populates, when it has one.
    pub env_name: Option<String>,
}

/// Metadata used to mount a plugin's custom setup flow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformSetupMetadata {
    /// Short display title.
    pub title: String,
    /// Bounded instructions shown before the first prompt.
    pub instructions: String,
    /// Ordered setup prompts.
    pub steps: Vec<PlatformSetupStep>,
    /// Whether an interactive terminal is mandatory.
    pub requires_terminal: bool,
}

impl PlatformSetupMetadata {
    /// Creates metadata with no prompts.
    pub fn new(title: &str, instructions: &str) -> Self {
        Self {
            title: title.to_owned(),
            instructions: instructions.to_owned(),
            steps: Vec::new(),
            requires_terminal: true,
        }
    }

    /// Appends one prompt.
    pub fn with_step(mut self, step: PlatformSetupStep) -> Self {
        self.steps.push(step);
        self
    }

    fn validate(&self, bindings: &[PlatformEnvBinding]) -> HermesResult<()> {
        required_text(&self.title, MAX_PLATFORM_LABEL_BYTES, "setup title")?;
        bounded_text(
            &self.instructions,
            MAX_PLATFORM_SETTING_BYTES,
            "setup instructions",
        )?;
        if self.steps.len() > MAX_SETUP_STEPS {
            return Err(config_error("too many platform setup steps"));
        }
        let declared: BTreeSet<&str> = bindings
            .iter()
            .map(|binding| binding.env_name.as_str())
            .collect();
        let mut keys = BTreeSet::new();
        for step in &self.steps {
            if !valid_setting_name(&step.key) || !keys.insert(step.key.as_str()) {
                return Err(config_error(
                    "setup keys must be unique lowercase identifiers",
                ));
            }
            required_text(&step.prompt, MAX_PLATFORM_SETTING_BYTES, "setup prompt")?;
            if let Some(name) = &step.env_name {
                validate_env_name(name)?;
                if !declared.contains(name.as_str()) {
                    return Err(config_error(
                        "setup prompt names an undeclared environment binding",
                    ));
                }
                if step.secret
                    && !bindings.iter().any(|binding| {
                        binding.env_name == *name && binding.kind == PlatformSettingKind::Secret
                    })
                {
                    return Err(security_error(
                        "a secret setup prompt must bind a secret setting",
                    ));
                }
            } else if step.secret {
                return Err(security_error(
                    "a secret setup prompt needs a secret environment binding",
                ));
            }
        }
        Ok(())
    }
}

/// Complete declarative configuration contract for one plugin platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformPluginConfigSpec {
    platform: String,
    label: String,
    bindings: Vec<PlatformEnvBinding>,
    setup: Option<PlatformSetupMetadata>,
}

impl PlatformPluginConfigSpec {
    /// Validates a platform declaration and all binding collisions.
    pub fn new(
        platform: &str,
        label: &str,
        bindings: Vec<PlatformEnvBinding>,
    ) -> HermesResult<Self> {
        let spec = Self {
            platform: platform.to_owned(),
            label: label.to_owned(),
            bindings,
            setup: None,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Attaches validated setup metadata.
    pub fn with_setup_metadata(mut self, setup: PlatformSetupMetadata) -> HermesResult<Self> {
        setup.validate(&self.bindings)?;
        self.setup = Some(setup);
        Ok(self)
    }

    /// Registered lowercase platform name.
    pub fn platform(&self) -> &str {
        &self.platform
    }

    /// Display label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Declared environment bindings in declaration order.
    pub fn bindings(&self) -> &[PlatformEnvBinding] {
        &self.bindings
    }

    /// Setup flow metadata, when declared.
    pub fn setup_metadata(&self) -> Option<&PlatformSetupMetadata> {
        self.setup.as_ref()
    }

    fn validate(&self) -> HermesResult<()> {
        if self.platform.len() > MAX_PLATFORM_NAME_BYTES || !valid_platform_name(&self.platform) {
            return Err(config_error(
                "platform name must be a bounded lowercase identifier",
            ));
        }
        required_text(&self.label, MAX_PLATFORM_LABEL_BYTES, "platform label")?;
        if self.bindings.len() > MAX_PLATFORM_ENV_BINDINGS {
            return Err(config_error("too many platform environment bindings"));
        }
        let mut settings = BTreeSet::new();
        let mut names = BTreeSet::new();
        for binding in &self.bindings {
            binding.validate()?;
            if !settings.insert(binding.setting.as_str()) {
                return Err(config_error(format!(
                    "setting '{}' has more than one environment binding",
                    binding.setting
                )));
            }
            let declared_names = if binding.setting == "home_channel" {
                vec![
                    binding.env_name.clone(),
                    format!("{}_NAME", binding.env_name),
                    format!("{}_THREAD_ID", binding.env_name),
                ]
            } else {
                vec![binding.env_name.clone()]
            };
            for name in declared_names {
                if !names.insert(name) {
                    return Err(config_error("environment bindings collide"));
                }
            }
        }
        if let Some(setup) = &self.setup {
            setup.validate(&self.bindings)?;
        }
        Ok(())
    }
}

/// Saved proactive-delivery destination.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PlatformHomeChannel {
    /// Platform-specific chat identifier.
    pub chat_id: String,
    /// Display name; defaults to `Home` when omitted by the environment.
    pub name: String,
    /// Optional topic or thread identifier.
    pub thread_id: Option<String>,
}

impl PlatformHomeChannel {
    fn validate(&self) -> HermesResult<()> {
        required_text(
            &self.chat_id,
            MAX_DELIVERED_ID_BYTES,
            "home chat identifier",
        )?;
        required_text(&self.name, MAX_PLATFORM_LABEL_BYTES, "home chat name")?;
        if let Some(thread) = &self.thread_id {
            bounded_text(thread, MAX_DELIVERED_ID_BYTES, "home thread identifier")?;
            if thread.chars().any(char::is_control) {
                return Err(config_error(
                    "home thread identifier contains a control character",
                ));
            }
        }
        Ok(())
    }
}

/// Saved platform block before environment hydration.
#[derive(Clone, Default)]
pub struct PlatformConfigInput {
    /// Explicit enabled value; `None` permits configuration-based activation.
    pub enabled: Option<bool>,
    /// Saved primary credential.
    pub token: Option<String>,
    /// Saved secondary credential.
    pub api_key: Option<String>,
    /// Saved proactive-delivery destination.
    pub home_channel: Option<PlatformHomeChannel>,
    /// Reply threading behavior.
    pub reply_to_mode: Option<String>,
    /// Whether typing indicators are enabled.
    pub typing_indicator: Option<bool>,
    /// Optional typing indicator text.
    pub typing_status_text: Option<String>,
    /// Plugin-owned settings not named by the gateway.
    pub extra: BTreeMap<String, Value>,
}

impl fmt::Debug for PlatformConfigInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PlatformConfigInput")
            .field("enabled", &self.enabled)
            .field("token", &self.token.as_ref().map(|_| REDACTED))
            .field("api_key", &self.api_key.as_ref().map(|_| REDACTED))
            .field("home_channel", &self.home_channel)
            .field("reply_to_mode", &self.reply_to_mode)
            .field("typing_indicator", &self.typing_indicator)
            .field("typing_status_text", &self.typing_status_text)
            .field("extra_keys", &self.extra.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Origin of one resolved platform setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformSettingSource {
    /// Built-in safe default.
    Default,
    /// Explicit saved configuration.
    ExplicitConfig,
    /// Declared environment value, which has highest precedence.
    Environment,
    /// Automatic enablement decision.
    Automatic,
}

/// Read-only-by-interface platform settings passed to plugin callbacks.
#[derive(Clone, PartialEq)]
pub struct PlatformSettings {
    enabled: bool,
    token: Option<String>,
    api_key: Option<String>,
    home_channel: Option<PlatformHomeChannel>,
    reply_to_mode: String,
    typing_indicator: bool,
    typing_status_text: Option<String>,
    extra: BTreeMap<String, Value>,
    sources: BTreeMap<String, PlatformSettingSource>,
}

impl Default for PlatformSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            token: None,
            api_key: None,
            home_channel: None,
            reply_to_mode: "first".to_owned(),
            typing_indicator: true,
            typing_status_text: None,
            extra: BTreeMap::new(),
            sources: BTreeMap::new(),
        }
    }
}

impl fmt::Debug for PlatformSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PlatformSettings")
            .field("enabled", &self.enabled)
            .field("token", &self.token.as_ref().map(|_| REDACTED))
            .field("api_key", &self.api_key.as_ref().map(|_| REDACTED))
            .field("home_channel", &self.home_channel)
            .field("reply_to_mode", &self.reply_to_mode)
            .field("typing_indicator", &self.typing_indicator)
            .field("typing_status_text", &self.typing_status_text)
            .field("extra_keys", &self.extra.keys().collect::<Vec<_>>())
            .field("sources", &self.sources)
            .finish()
    }
}

impl PlatformSettings {
    /// Whether the platform is enabled after explicit and automatic decisions.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Primary credential, visible only through this explicit accessor.
    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// Secondary credential, visible only through this explicit accessor.
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Proactive-delivery destination from saved and environment layers.
    pub fn home_channel(&self) -> Option<&PlatformHomeChannel> {
        self.home_channel.as_ref()
    }

    /// Reply threading behavior, defaulting to `first`.
    pub fn reply_to_mode(&self) -> &str {
        &self.reply_to_mode
    }

    /// Whether typing indicators are enabled, defaulting to true.
    pub fn typing_indicator(&self) -> bool {
        self.typing_indicator
    }

    /// Optional typing indicator text.
    pub fn typing_status_text(&self) -> Option<&str> {
        self.typing_status_text.as_deref()
    }

    /// Every plugin-owned extra setting, excluding internal gateway markers.
    pub fn extra(&self) -> &BTreeMap<String, Value> {
        &self.extra
    }

    /// The winning layer for a setting, when known.
    pub fn source(&self, setting: &str) -> Option<PlatformSettingSource> {
        self.sources.get(setting).copied()
    }

    /// Rejects text that would expose a configured or credential-shaped secret.
    pub fn ensure_public_safe(&self, text: &str) -> HermesResult<()> {
        if self.redact_public(text) == text {
            Ok(())
        } else {
            Err(security_error("public text contains protected material"))
        }
    }

    fn redact_public(&self, text: &str) -> String {
        let mut output = Redactor::redact_text(text, None);
        let mut secrets = self.secret_values();
        secrets.sort_by_key(|value| std::cmp::Reverse(value.len()));
        secrets.dedup();
        for secret in secrets {
            if !secret.is_empty() {
                output = output.replace(&secret, REDACTED);
            }
        }
        output
    }

    fn secret_values(&self) -> Vec<String> {
        let mut values = Vec::new();
        values.extend(self.token.iter().cloned());
        values.extend(self.api_key.iter().cloned());
        for value in self.extra.values() {
            collect_string_values(value, &mut values);
        }
        values
    }
}

fn collect_string_values(value: &Value, output: &mut Vec<String>) {
    match value {
        Value::String(text) => output.push(text.clone()),
        Value::Array(items) => {
            for item in items {
                collect_string_values(item, output);
            }
        }
        Value::Object(items) => {
            for item in items.values() {
                collect_string_values(item, output);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// Dependency facts used for automatic platform activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlatformRequirements {
    /// Requirements are currently present.
    Met,
    /// Requirements can be installed by the registered factory.
    Installable,
    /// Requirements are absent and cannot be installed.
    Missing,
}

/// Inputs to automatic enablement when saved config made no explicit choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlatformActivation {
    /// Result of the optional configured predicate; `None` means no predicate.
    pub configured: Option<bool>,
    /// Current dependency availability.
    pub requirements: PlatformRequirements,
}

impl Default for PlatformActivation {
    fn default() -> Self {
        Self {
            configured: None,
            requirements: PlatformRequirements::Met,
        }
    }
}

/// Validates and resolves one platform's own settings without other hooks.
#[derive(Debug, Clone)]
pub struct PlatformSettingsResolver {
    spec: PlatformPluginConfigSpec,
}

impl PlatformSettingsResolver {
    /// Revalidates and retains a configuration declaration.
    pub fn new(spec: PlatformPluginConfigSpec) -> HermesResult<Self> {
        spec.validate()?;
        Ok(Self { spec })
    }

    /// Declaration used by this resolver.
    pub fn spec(&self) -> &PlatformPluginConfigSpec {
        &self.spec
    }

    /// Hydrates config with declared environment values and safe defaults.
    ///
    /// Environment values win over explicit saved values, which win over
    /// defaults. Malformed values reject the entire read and never include the
    /// offending value in an error. Explicit `enabled` is preserved verbatim;
    /// otherwise activation requires configuration and usable requirements.
    pub fn resolve(
        &self,
        saved: &PlatformConfigInput,
        environment: &BTreeMap<String, String>,
        activation: PlatformActivation,
    ) -> HermesResult<PlatformSettings> {
        saved.validate()?;
        let mut resolved = ResolvedSettingsBuilder::with_saved(saved);
        for binding in self.spec.bindings() {
            if resolved.absent(&binding.setting)
                && let Some(default) = &binding.default
            {
                resolved.insert(
                    binding.setting.clone(),
                    parse_setting_value(binding, default)?,
                    PlatformSettingSource::Default,
                );
            }
            if let Some(value) = environment.get(&binding.env_name) {
                bounded_text(value, MAX_PLATFORM_SETTING_BYTES, "environment value")?;
                resolved.insert(
                    binding.setting.clone(),
                    parse_setting_value(binding, value)?,
                    PlatformSettingSource::Environment,
                );
            }
            if binding.required && resolved.absent(&binding.setting) {
                return Err(config_error(format!(
                    "required platform setting '{}' is missing",
                    binding.setting
                )));
            }
        }
        if resolved.values.len() > MAX_PLATFORM_SETTINGS {
            return Err(config_error("too many resolved platform settings"));
        }
        resolved.finish(environment, self.spec.bindings(), activation)
    }
}

impl PlatformConfigInput {
    fn validate(&self) -> HermesResult<()> {
        if self.extra.len() > MAX_PLATFORM_SETTINGS {
            return Err(config_error("too many saved platform settings"));
        }
        for (key, value) in &self.extra {
            if key == INTERNAL_ENABLED_MARKER {
                continue;
            }
            required_text(key, MAX_PLATFORM_NAME_BYTES, "saved setting key")?;
            if is_core_setting(key) {
                return Err(config_error(format!(
                    "saved setting '{key}' collides with its typed field"
                )));
            }
            bounded_text(
                &value.to_string(),
                MAX_PLATFORM_MESSAGE_BYTES,
                "saved setting",
            )?;
        }
        if let Some(token) = &self.token {
            bounded_text(token, MAX_PLATFORM_SETTING_BYTES, "saved token")?;
        }
        if let Some(key) = &self.api_key {
            bounded_text(key, MAX_PLATFORM_SETTING_BYTES, "saved API key")?;
        }
        if let Some(home) = &self.home_channel {
            home.validate()?;
        }
        Ok(())
    }
}

fn is_core_setting(key: &str) -> bool {
    matches!(
        key,
        "enabled"
            | "token"
            | "api_key"
            | "home_channel"
            | "reply_to_mode"
            | "typing_indicator"
            | "typing_status_text"
    )
}

#[derive(Debug)]
struct ResolvedSettingsBuilder {
    values: BTreeMap<String, Value>,
    sources: BTreeMap<String, PlatformSettingSource>,
}

impl ResolvedSettingsBuilder {
    fn with_saved(saved: &PlatformConfigInput) -> Self {
        let mut values = BTreeMap::new();
        values.insert("enabled".to_owned(), Value::Bool(false));
        values.insert("token".to_owned(), Value::Null);
        values.insert("api_key".to_owned(), Value::Null);
        values.insert("home_channel".to_owned(), Value::Null);
        values.insert(
            "reply_to_mode".to_owned(),
            Value::String("first".to_owned()),
        );
        values.insert("typing_indicator".to_owned(), Value::Bool(true));
        values.insert("typing_status_text".to_owned(), Value::Null);
        let mut sources = BTreeMap::new();
        for key in values.keys() {
            sources.insert(key.clone(), PlatformSettingSource::Default);
        }
        for (key, value) in &saved.extra {
            if key != INTERNAL_ENABLED_MARKER {
                values.insert(key.clone(), value.clone());
                sources.insert(key.clone(), PlatformSettingSource::ExplicitConfig);
            }
        }
        let mut builder = Self { values, sources };
        if let Some(enabled) = saved.enabled {
            builder.insert(
                "enabled".to_owned(),
                Value::Bool(enabled),
                PlatformSettingSource::ExplicitConfig,
            );
        } else if saved
            .extra
            .get(INTERNAL_ENABLED_MARKER)
            .and_then(Value::as_bool)
            == Some(true)
        {
            builder.insert(
                "enabled".to_owned(),
                Value::Bool(false),
                PlatformSettingSource::ExplicitConfig,
            );
        }
        builder.insert_optional(
            "token",
            saved.token.as_deref(),
            PlatformSettingSource::ExplicitConfig,
        );
        builder.insert_optional(
            "api_key",
            saved.api_key.as_deref(),
            PlatformSettingSource::ExplicitConfig,
        );
        builder.insert_optional(
            "reply_to_mode",
            saved.reply_to_mode.as_deref(),
            PlatformSettingSource::ExplicitConfig,
        );
        if let Some(indicator) = saved.typing_indicator {
            builder.insert(
                "typing_indicator".to_owned(),
                Value::Bool(indicator),
                PlatformSettingSource::ExplicitConfig,
            );
        }
        builder.insert_optional(
            "typing_status_text",
            saved.typing_status_text.as_deref(),
            PlatformSettingSource::ExplicitConfig,
        );
        if let Some(home) = &saved.home_channel {
            let value = serde_json::json!({
                "chat_id": home.chat_id,
                "name": home.name,
                "thread_id": home.thread_id,
            });
            builder.insert(
                "home_channel".to_owned(),
                value,
                PlatformSettingSource::ExplicitConfig,
            );
        }
        builder
    }

    fn insert_optional(&mut self, key: &str, value: Option<&str>, source: PlatformSettingSource) {
        if let Some(value) = value {
            self.insert(key.to_owned(), Value::String(value.to_owned()), source);
        }
    }

    fn insert(&mut self, key: String, value: Value, source: PlatformSettingSource) {
        self.values.insert(key.clone(), value);
        self.sources.insert(key, source);
    }

    fn absent(&self, key: &str) -> bool {
        self.values
            .get(key)
            .is_none_or(|value| value.is_null() || value.as_str().is_some_and(str::is_empty))
    }

    fn finish(
        mut self,
        environment: &BTreeMap<String, String>,
        bindings: &[PlatformEnvBinding],
        activation: PlatformActivation,
    ) -> HermesResult<PlatformSettings> {
        let enabled_explicit = self.sources.get("enabled")
            == Some(&PlatformSettingSource::ExplicitConfig)
            || self.sources.get("enabled") == Some(&PlatformSettingSource::Environment);
        if !enabled_explicit {
            let configured = activation.configured.unwrap_or(true);
            let requirements = activation.requirements != PlatformRequirements::Missing;
            self.insert(
                "enabled".to_owned(),
                Value::Bool(configured && requirements),
                PlatformSettingSource::Automatic,
            );
        }
        self.hydrate_home(environment, bindings)?;
        let enabled = take_bool(&mut self.values, "enabled")?;
        let token = take_optional_string(&mut self.values, "token")?;
        let api_key = take_optional_string(&mut self.values, "api_key")?;
        let home_channel = take_home(&mut self.values)?;
        let reply_to_mode = take_string(&mut self.values, "reply_to_mode")?;
        let typing_indicator = take_bool(&mut self.values, "typing_indicator")?;
        let typing_status_text = take_optional_string(&mut self.values, "typing_status_text")?;
        self.values.remove(INTERNAL_ENABLED_MARKER);
        Ok(PlatformSettings {
            enabled,
            token,
            api_key,
            home_channel,
            reply_to_mode,
            typing_indicator,
            typing_status_text,
            extra: self.values,
            sources: self.sources,
        })
    }

    fn hydrate_home(
        &mut self,
        environment: &BTreeMap<String, String>,
        bindings: &[PlatformEnvBinding],
    ) -> HermesResult<()> {
        let Some(binding) = bindings
            .iter()
            .find(|binding| binding.setting == "home_channel")
        else {
            return Ok(());
        };
        if self.sources.get("home_channel") != Some(&PlatformSettingSource::Environment) {
            return Ok(());
        }
        let chat_id = self
            .values
            .get("home_channel")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| config_error("home channel environment value is malformed"))?;
        if chat_id.trim().is_empty() {
            self.insert(
                "home_channel".to_owned(),
                Value::Null,
                PlatformSettingSource::Environment,
            );
            return Ok(());
        }
        required_text(&chat_id, MAX_DELIVERED_ID_BYTES, "home chat identifier")?;
        let name_key = format!("{}_NAME", binding.env_name);
        let thread_key = format!("{}_THREAD_ID", binding.env_name);
        let name = environment
            .get(&name_key)
            .filter(|value| !value.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| "Home".to_owned());
        let thread_id = environment
            .get(&thread_key)
            .filter(|value| !value.trim().is_empty())
            .cloned();
        let home = PlatformHomeChannel {
            chat_id,
            name,
            thread_id,
        };
        home.validate()?;
        let value = serde_json::json!({
            "chat_id": home.chat_id,
            "name": home.name,
            "thread_id": home.thread_id,
        });
        self.insert(
            "home_channel".to_owned(),
            value,
            PlatformSettingSource::Environment,
        );
        Ok(())
    }
}

fn parse_setting_value(binding: &PlatformEnvBinding, value: &str) -> HermesResult<Value> {
    bounded_text(value, MAX_PLATFORM_SETTING_BYTES, "setting value")?;
    match binding.kind {
        PlatformSettingKind::Text | PlatformSettingKind::Secret => {
            Ok(Value::String(value.to_owned()))
        }
        PlatformSettingKind::Boolean => match value.trim().to_ascii_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Ok(Value::Bool(true)),
            "false" | "no" | "off" | "0" => Ok(Value::Bool(false)),
            _ => Err(config_error(format!(
                "environment binding '{}' expects a boolean",
                binding.env_name
            ))),
        },
        PlatformSettingKind::UnsignedInteger => {
            if value.is_empty() || !value.chars().all(|character| character.is_ascii_digit()) {
                return Err(config_error(format!(
                    "environment binding '{}' expects a non-negative integer",
                    binding.env_name
                )));
            }
            let parsed = value.parse::<u64>().map_err(|_| {
                config_error(format!(
                    "environment binding '{}' contains an out-of-range integer",
                    binding.env_name
                ))
            })?;
            Ok(Value::Number(parsed.into()))
        }
        PlatformSettingKind::StringList => Ok(Value::Array(
            value
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(|item| Value::String(item.to_owned()))
                .collect(),
        )),
    }
}

fn take_bool(values: &mut BTreeMap<String, Value>, key: &str) -> HermesResult<bool> {
    values
        .remove(key)
        .and_then(|value| value.as_bool())
        .ok_or_else(|| config_error(format!("resolved setting '{key}' is not boolean")))
}

fn take_string(values: &mut BTreeMap<String, Value>, key: &str) -> HermesResult<String> {
    values
        .remove(key)
        .and_then(|value| value.as_str().map(str::to_owned))
        .ok_or_else(|| config_error(format!("resolved setting '{key}' is not text")))
}

fn take_optional_string(
    values: &mut BTreeMap<String, Value>,
    key: &str,
) -> HermesResult<Option<String>> {
    match values.remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if value.is_empty() => Ok(None),
        Some(Value::String(value)) => Ok(Some(value)),
        Some(_) => Err(config_error(format!(
            "resolved setting '{key}' is not text"
        ))),
    }
}

fn take_home(values: &mut BTreeMap<String, Value>) -> HermesResult<Option<PlatformHomeChannel>> {
    let Some(value) = values.remove("home_channel") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let chat_id = value
        .get("chat_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| config_error("resolved home channel has no chat identifier"))?;
    let name = value
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("Home")
        .to_owned();
    let thread_id = value
        .get("thread_id")
        .and_then(Value::as_str)
        .filter(|thread| !thread.is_empty())
        .map(str::to_owned);
    let home = PlatformHomeChannel {
        chat_id,
        name,
        thread_id,
    };
    home.validate()?;
    Ok(Some(home))
}

/// Media shapes a plugin transport can declare or receive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum PluginMediaKind {
    /// Inline image bytes.
    Image,
    /// Image reference resolved by the transport.
    ImageReference,
    /// Audio or voice data.
    Voice,
    /// Video data.
    Video,
    /// Generic document.
    Document,
    /// Animation reference resolved by the transport.
    AnimationReference,
}

/// One outbound plugin media attachment; transport owns actual I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMediaAttachment {
    /// Declared media shape.
    pub kind: PluginMediaKind,
    /// Opaque transport reference, never opened by this module.
    pub reference: String,
    /// Optional display filename.
    pub filename: Option<String>,
    /// Optional media type.
    pub media_type: Option<String>,
    /// Announced byte size, checked before a transport downloads anything.
    pub announced_bytes: Option<u64>,
    /// Whether voice media is a voice note rather than other audio.
    pub voice_note: bool,
}

impl PluginMediaAttachment {
    /// Creates an attachment with no optional metadata.
    pub fn new(kind: PluginMediaKind, reference: &str) -> Self {
        Self {
            kind,
            reference: reference.to_owned(),
            filename: None,
            media_type: None,
            announced_bytes: None,
            voice_note: false,
        }
    }

    /// Marks voice media as a voice note.
    pub fn with_voice_note(mut self, voice_note: bool) -> Self {
        self.voice_note = voice_note;
        self
    }

    /// Sets the announced size used by pre-download policy checks.
    pub fn with_announced_bytes(mut self, announced_bytes: u64) -> Self {
        self.announced_bytes = Some(announced_bytes);
        self
    }

    /// Applies force-document and voice-note classification without I/O.
    pub fn for_standalone(&self, force_document: bool) -> Self {
        let mut normalized = self.clone();
        if force_document {
            normalized.kind = PluginMediaKind::Document;
            normalized.voice_note = false;
        } else if normalized.kind == PluginMediaKind::Voice && !normalized.voice_note {
            normalized.voice_note = reference_extension(&normalized.reference)
                .is_some_and(|extension| matches!(extension, "ogg" | "opus"));
        }
        normalized
    }

    fn validate(&self) -> HermesResult<()> {
        required_text(
            &self.reference,
            MAX_PLATFORM_SETTING_BYTES,
            "media reference",
        )?;
        if let Some(filename) = &self.filename {
            required_text(filename, MAX_PLATFORM_LABEL_BYTES, "media filename")?;
        }
        if let Some(media_type) = &self.media_type {
            required_text(media_type, MAX_PLATFORM_LABEL_BYTES, "media type")?;
        }
        Ok(())
    }
}

fn reference_extension(reference: &str) -> Option<&str> {
    let (_, extension) = reference.rsplit_once('.')?;
    let extension = extension.trim();
    if extension.eq_ignore_ascii_case("ogg") {
        Some("ogg")
    } else if extension.eq_ignore_ascii_case("opus") {
        Some("opus")
    } else {
        None
    }
}

/// Attachment limits enforced before standalone or live transport delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginMediaAttachmentPolicy {
    allowed: BTreeSet<PluginMediaKind>,
    max_attachments: usize,
    max_inbound_bytes: u64,
    require_announced_size: bool,
}

impl Default for PluginMediaAttachmentPolicy {
    fn default() -> Self {
        Self {
            allowed: BTreeSet::new(),
            max_attachments: DEFAULT_MAX_MEDIA_ATTACHMENTS,
            max_inbound_bytes: 0,
            require_announced_size: false,
        }
    }
}

impl PluginMediaAttachmentPolicy {
    /// Allows all declared media shapes with the default attachment bound.
    pub fn allow_all() -> Self {
        let allowed = [
            PluginMediaKind::Image,
            PluginMediaKind::ImageReference,
            PluginMediaKind::Voice,
            PluginMediaKind::Video,
            PluginMediaKind::Document,
            PluginMediaKind::AnimationReference,
        ];
        Self {
            allowed: allowed.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Allows exactly the supplied media shapes.
    pub fn allow_kinds(kinds: impl IntoIterator<Item = PluginMediaKind>) -> Self {
        Self {
            allowed: kinds.into_iter().collect(),
            ..Self::default()
        }
    }

    /// Sets a strict attachment-count bound.
    pub fn with_max_attachments(mut self, maximum: usize) -> Self {
        self.max_attachments = maximum;
        self
    }

    /// Copies a configured inbound limit; negative values mean unlimited.
    pub fn with_configured_inbound_limit(mut self, configured: i64) -> Self {
        self.max_inbound_bytes = u64::try_from(configured).unwrap_or(0);
        self
    }

    /// Requires every attachment to announce its size before transfer.
    pub fn require_announced_size(mut self, required: bool) -> Self {
        self.require_announced_size = required;
        self
    }

    /// Maximum inbound bytes, where zero means no configured limit.
    pub fn max_inbound_bytes(&self) -> u64 {
        self.max_inbound_bytes
    }

    /// Whether at least one media shape is admitted.
    pub fn accepts_media(&self) -> bool {
        !self.allowed.is_empty()
    }

    /// Validates attachment count, shape, metadata, and announced byte limits.
    pub fn validate(&self, attachments: &[PluginMediaAttachment]) -> HermesResult<()> {
        if self.max_attachments > DEFAULT_MAX_MEDIA_ATTACHMENTS {
            return Err(config_error(
                "media attachment policy exceeds the global count bound",
            ));
        }
        if attachments.len() > self.max_attachments.min(DEFAULT_MAX_MEDIA_ATTACHMENTS) {
            return Err(security_error(
                "too many media attachments for this platform",
            ));
        }
        for attachment in attachments {
            attachment.validate()?;
            if !self.allowed.contains(&attachment.kind) {
                return Err(security_error(
                    "media shape is not supported by this transport",
                ));
            }
            match attachment.announced_bytes {
                Some(bytes) if self.max_inbound_bytes > 0 && bytes > self.max_inbound_bytes => {
                    return Err(security_error(
                        "media attachment exceeds the inbound byte limit",
                    ));
                }
                None if self.require_announced_size => {
                    return Err(security_error("media attachment size was not announced"));
                }
                Some(_) | None => {}
            }
        }
        Ok(())
    }
}

/// Conditions that force sends through the standalone transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StandaloneSendCapability {
    /// Sends carrying media use the standalone sender.
    Media,
    /// One short text and one media item may share a captioned send.
    Captionable,
    /// Every send uses the standalone sender.
    AllSends,
    /// All-sends routing remains available while explicitly disabled.
    WhileDisabled,
    /// Sends carrying mentions use the standalone sender.
    Mentions,
    /// Media must use a connected adapter rather than standalone transfer.
    MediaViaAdapter,
    /// Text-only sends bypass live transport even when it is available.
    TextDirect,
}

/// Validated routing policy attached to a standalone sender.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StandaloneSendPolicy {
    capabilities: BTreeSet<StandaloneSendCapability>,
    max_length: usize,
}

impl StandaloneSendPolicy {
    /// Adds one capability and checks dependent declarations immediately.
    pub fn with_capability(mut self, capability: StandaloneSendCapability) -> HermesResult<Self> {
        self.capabilities.insert(capability);
        self.validate()?;
        Ok(self)
    }

    /// Sets the standalone character limit; zero inherits adapter limits.
    pub fn with_max_length(mut self, maximum: usize) -> HermesResult<Self> {
        if maximum > MAX_PLATFORM_MESSAGE_CHARS {
            return Err(config_error(
                "standalone message limit exceeds the global bound",
            ));
        }
        self.max_length = maximum;
        Ok(self)
    }

    /// Whether a capability was declared.
    pub fn has(&self, capability: StandaloneSendCapability) -> bool {
        self.capabilities.contains(&capability)
    }

    /// Declared standalone length, or zero to inherit.
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    fn validate(&self) -> HermesResult<()> {
        if self.has(StandaloneSendCapability::Captionable)
            && !(self.has(StandaloneSendCapability::Media)
                || self.has(StandaloneSendCapability::AllSends))
        {
            return Err(config_error(
                "captionable standalone sends need media or all-sends",
            ));
        }
        if self.has(StandaloneSendCapability::WhileDisabled)
            && !self.has(StandaloneSendCapability::AllSends)
        {
            return Err(config_error(
                "while-disabled standalone sends need all-sends",
            ));
        }
        if self.max_length > MAX_PLATFORM_MESSAGE_CHARS {
            return Err(config_error(
                "standalone message limit exceeds the global bound",
            ));
        }
        Ok(())
    }

    fn selects(&self, request: &DeliverySendRequest) -> bool {
        self.has(StandaloneSendCapability::AllSends)
            || (!request.media.is_empty() && self.has(StandaloneSendCapability::Media))
            || (!request.mentions.is_empty() && self.has(StandaloneSendCapability::Mentions))
            || (request.media.is_empty() && self.has(StandaloneSendCapability::TextDirect))
    }
}

/// Live transport declaration and its transport-specific limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformLiveSender {
    /// Character limit for this connected transport.
    pub max_message_length: usize,
    /// Media accepted by this transport.
    pub media_policy: PluginMediaAttachmentPolicy,
}

impl PlatformLiveSender {
    /// Declares a live sender with no media support.
    pub fn new(max_message_length: usize) -> Self {
        Self {
            max_message_length,
            media_policy: PluginMediaAttachmentPolicy::default(),
        }
    }

    /// Declares the media accepted by this live sender.
    pub fn with_media_policy(mut self, policy: PluginMediaAttachmentPolicy) -> Self {
        self.media_policy = policy;
        self
    }
}

/// Standalone transport declaration and its transport-specific limits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformStandaloneSender {
    /// Character limit, or zero to inherit policy and live declarations.
    pub max_message_length: usize,
    /// Media accepted by this transport.
    pub media_policy: PluginMediaAttachmentPolicy,
}

impl PlatformStandaloneSender {
    /// Declares a standalone sender with no media support.
    pub fn new(max_message_length: usize) -> Self {
        Self {
            max_message_length,
            media_policy: PluginMediaAttachmentPolicy::default(),
        }
    }

    /// Declares the media accepted by this standalone sender.
    pub fn with_media_policy(mut self, policy: PluginMediaAttachmentPolicy) -> Self {
        self.media_policy = policy;
        self
    }
}

/// Current registry state for either a built-in or plugin platform.
#[derive(Debug, Clone)]
pub struct PlatformRegistryEntry {
    name: String,
    owner: String,
    config_spec: Option<PlatformPluginConfigSpec>,
    enabled: bool,
    registration_active: bool,
    configured: Option<bool>,
    policy: StandaloneSendPolicy,
    live: Option<PlatformLiveSender>,
    standalone: Option<PlatformStandaloneSender>,
}

impl PlatformRegistryEntry {
    /// Creates an enabled built-in-style entry with no sender attached.
    pub fn new(name: &str) -> HermesResult<Self> {
        if name.len() > MAX_PLATFORM_NAME_BYTES || !valid_platform_name(name) {
            return Err(config_error(
                "platform name must be a bounded lowercase identifier",
            ));
        }
        Ok(Self {
            name: name.to_owned(),
            owner: String::new(),
            config_spec: None,
            enabled: true,
            registration_active: true,
            configured: None,
            policy: StandaloneSendPolicy::default(),
            live: None,
            standalone: None,
        })
    }

    /// Creates a plugin entry bound to its current owning registration.
    pub fn plugin(owner: &str, spec: PlatformPluginConfigSpec) -> HermesResult<Self> {
        required_text(owner, MAX_PLATFORM_NAME_BYTES, "plugin owner")?;
        let mut entry = Self::new(spec.platform())?;
        owner.clone_into(&mut entry.owner);
        entry.config_spec = Some(spec);
        Ok(entry)
    }

    /// Marks this registration enabled or disabled.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Supplies the configured predicate's current result.
    pub fn with_configured(mut self, configured: bool) -> Self {
        self.configured = Some(configured);
        self
    }

    /// Attaches live transport facts.
    pub fn with_live_sender(mut self, sender: PlatformLiveSender) -> Self {
        self.live = Some(sender);
        self
    }

    /// Attaches standalone transport facts.
    pub fn with_standalone_sender(mut self, sender: PlatformStandaloneSender) -> Self {
        self.standalone = Some(sender);
        self
    }

    /// Attaches standalone routing policy.
    pub fn with_send_policy(mut self, policy: StandaloneSendPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Platform registry key.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Current owning plugin key, empty for a built-in registration.
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Whether the current registration is enabled.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    fn validate(&self) -> HermesResult<()> {
        if self.name.len() > MAX_PLATFORM_NAME_BYTES || !valid_platform_name(&self.name) {
            return Err(config_error(
                "platform name must be a bounded lowercase identifier",
            ));
        }
        if self
            .config_spec
            .as_ref()
            .is_some_and(|spec| spec.platform() != self.name)
        {
            return Err(config_error(
                "platform declaration and registry names differ",
            ));
        }
        if self.config_spec.is_some() && self.owner.is_empty() {
            return Err(security_error(
                "a plugin platform needs an owning registration",
            ));
        }
        self.policy.validate()?;
        if let Some(sender) = &self.live {
            sender.media_policy.validate(&[])?;
        }
        if let Some(sender) = &self.standalone {
            sender.media_policy.validate(&[])?;
        }
        for maximum in [
            self.live
                .as_ref()
                .map_or(0, |sender| sender.max_message_length),
            self.standalone
                .as_ref()
                .map_or(0, |sender| sender.max_message_length),
        ] {
            if maximum > MAX_PLATFORM_MESSAGE_CHARS {
                return Err(config_error(
                    "platform message limit exceeds the global bound",
                ));
            }
        }
        if self.policy.has(StandaloneSendCapability::WhileDisabled)
            && (self.configured.is_none() || self.standalone.is_none())
        {
            return Err(security_error(
                "while-disabled routing needs a configured predicate and standalone sender",
            ));
        }
        Ok(())
    }

    fn allows_disabled_send(&self) -> bool {
        !self.enabled
            && self.configured == Some(true)
            && self.standalone.is_some()
            && self.policy.has(StandaloneSendCapability::AllSends)
            && self.policy.has(StandaloneSendCapability::WhileDisabled)
    }
}

/// Transport selected before chunk construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StandaloneTransport {
    /// Connected in-process adapter.
    LiveAdapter,
    /// Detached sender used by scheduled or external processes.
    StandaloneSender,
}

/// Fully resolved route for one standalone, scheduled, or cron delivery.
#[derive(Debug, Clone)]
pub struct StandalonePlatformRoute {
    /// Validated platform name.
    pub platform: String,
    /// Validated chat destination.
    pub chat_id: String,
    /// Optional thread destination.
    pub thread_id: Option<String>,
    /// Selected transport, settled before message splitting.
    pub transport: StandaloneTransport,
    /// Effective character limit for this selected transport.
    pub max_message_length: usize,
    /// Media policy of the selected transport.
    pub media_policy: PluginMediaAttachmentPolicy,
    /// Whether a single final media item uses a caption.
    pub captionable: bool,
    settings: PlatformSettings,
}

impl StandalonePlatformRoute {
    /// Settings passed only to this platform's delivery hooks.
    pub fn settings(&self) -> &PlatformSettings {
        &self.settings
    }

    fn effective_limit(&self) -> usize {
        if self.max_message_length == 0 {
            MAX_PLATFORM_MESSAGE_CHARS
        } else {
            self.max_message_length.min(MAX_PLATFORM_MESSAGE_CHARS)
        }
    }
}

/// Registry and fail-closed route resolver shared by all standalone callers.
#[derive(Debug, Clone, Default)]
pub struct StandaloneDeliveryRouter {
    entries: BTreeMap<String, PlatformRegistryEntry>,
}

impl StandaloneDeliveryRouter {
    /// Registers one entry; duplicate names are rejected rather than replaced.
    pub fn register(&mut self, entry: PlatformRegistryEntry) -> HermesResult<()> {
        entry.validate()?;
        match self.entries.entry(entry.name.clone()) {
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(security_error("platform is already registered"))
            }
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(entry);
                Ok(())
            }
        }
    }

    /// Looks up a current registration without exposing mutable registry state.
    pub fn entry(&self, name: &str) -> Option<&PlatformRegistryEntry> {
        self.entries.get(name)
    }

    /// Enables or disables a registered platform, failing closed if unknown.
    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> HermesResult<()> {
        let entry = self
            .entries
            .get_mut(name)
            .ok_or_else(|| security_error("platform is not registered"))?;
        entry.enabled = enabled;
        Ok(())
    }

    /// Retires a registration without deleting its name or permitting reuse.
    pub fn retire(&mut self, name: &str) -> HermesResult<()> {
        let entry = self
            .entries
            .get_mut(name)
            .ok_or_else(|| security_error("platform is not registered"))?;
        entry.registration_active = false;
        Ok(())
    }

    /// Reads only a platform currently owned by the requesting plugin.
    pub fn resolve_owned_settings(
        &self,
        plugin: &str,
        platform: &str,
        saved: &PlatformConfigInput,
        environment: &BTreeMap<String, String>,
        activation: PlatformActivation,
    ) -> HermesResult<PlatformSettings> {
        let entry = self
            .entries
            .get(platform)
            .filter(|entry| {
                entry.registration_active && entry.owner == plugin && !plugin.is_empty()
            })
            .ok_or_else(|| {
                security_error("plugin does not own the current platform registration")
            })?;
        let spec = entry
            .config_spec
            .clone()
            .ok_or_else(|| security_error("platform has no plugin configuration declaration"))?;
        PlatformSettingsResolver::new(spec)?.resolve(saved, environment, activation)
    }

    /// Resolves built-in and plugin entries through one identical route path.
    ///
    /// Unknown, retired, disabled, or transport-less entries are refused. The
    /// sole disabled exception is an all-sends sender that explicitly declared
    /// while-disabled routing and has positive configured evidence.
    pub fn route(&self, request: &DeliverySendRequest) -> HermesResult<StandalonePlatformRoute> {
        self.route_resolved(request, None)
    }

    /// Resolves fresh, profile-scoped settings for the current owning plugin.
    ///
    /// `saved` and `environment` must belong to one profile. They are read once
    /// for this send, after ownership and registration liveness are checked;
    /// the exact result reaches only hooks for the resulting platform route.
    pub fn route_with_owned_settings(
        &self,
        plugin: &str,
        request: &DeliverySendRequest,
        saved: &PlatformConfigInput,
        environment: &BTreeMap<String, String>,
        activation: PlatformActivation,
    ) -> HermesResult<StandalonePlatformRoute> {
        let settings =
            self.resolve_owned_settings(plugin, &request.platform, saved, environment, activation)?;
        self.route_resolved(request, Some(settings))
    }

    fn route_resolved(
        &self,
        request: &DeliverySendRequest,
        resolved_settings: Option<PlatformSettings>,
    ) -> HermesResult<StandalonePlatformRoute> {
        request.validate()?;
        let entry = self
            .entries
            .get(&request.platform)
            .filter(|entry| entry.registration_active)
            .ok_or_else(|| security_error("platform is unknown or not currently registered"))?;
        entry.validate()?;
        if !entry.enabled && !entry.allows_disabled_send() {
            return Err(security_error(
                "platform is disabled for standalone delivery",
            ));
        }
        let transport = choose_transport(entry, request)?;
        let live_limit = entry
            .live
            .as_ref()
            .map_or(0, |sender| sender.max_message_length);
        let (maximum, media_policy) = match transport {
            StandaloneTransport::LiveAdapter => {
                let sender = entry
                    .live
                    .as_ref()
                    .ok_or_else(|| security_error("live transport is unavailable"))?;
                (sender.max_message_length, sender.media_policy.clone())
            }
            StandaloneTransport::StandaloneSender => {
                let sender = entry
                    .standalone
                    .as_ref()
                    .ok_or_else(|| security_error("standalone transport is unavailable"))?;
                let maximum = if sender.max_message_length > 0 {
                    sender.max_message_length
                } else if entry.policy.max_length() > 0 {
                    entry.policy.max_length()
                } else {
                    live_limit
                };
                (maximum, sender.media_policy.clone())
            }
        };
        let normalized: Vec<PluginMediaAttachment> = request
            .media
            .iter()
            .map(|attachment| attachment.for_standalone(request.force_document))
            .collect();
        media_policy.validate(&normalized)?;
        let mut settings = match resolved_settings {
            Some(settings) => settings,
            None => match &entry.config_spec {
                Some(spec) => PlatformSettingsResolver::new(spec.clone())?.resolve(
                    &PlatformConfigInput::default(),
                    &BTreeMap::new(),
                    PlatformActivation {
                        configured: entry.configured,
                        requirements: PlatformRequirements::Met,
                    },
                )?,
                None => PlatformSettings::default(),
            },
        };
        // Delivery receives a transient enabled-for-send view, including an
        // explicitly authorized while-disabled send. The saved block is unchanged.
        settings.enabled = true;
        Ok(StandalonePlatformRoute {
            platform: request.platform.clone(),
            chat_id: request.chat_id.clone(),
            thread_id: request.thread_id.clone(),
            transport,
            max_message_length: maximum,
            media_policy,
            captionable: entry.policy.has(StandaloneSendCapability::Captionable)
                && normalized.len() == 1
                && matches!(transport, StandaloneTransport::StandaloneSender),
            settings,
        })
    }
}

fn choose_transport(
    entry: &PlatformRegistryEntry,
    request: &DeliverySendRequest,
) -> HermesResult<StandaloneTransport> {
    if !entry.enabled && entry.allows_disabled_send() {
        return Ok(StandaloneTransport::StandaloneSender);
    }
    if entry.policy.selects(request) {
        return entry
            .standalone
            .as_ref()
            .map(|_| StandaloneTransport::StandaloneSender)
            .ok_or_else(|| security_error("standalone routing was declared without a sender"));
    }
    if !request.media.is_empty()
        && entry.policy.has(StandaloneSendCapability::MediaViaAdapter)
        && entry.live.is_none()
    {
        return Err(security_error(
            "this media route requires a connected transport",
        ));
    }
    if entry.live.is_some() {
        return Ok(StandaloneTransport::LiveAdapter);
    }
    if entry.standalone.is_some() {
        return Ok(StandaloneTransport::StandaloneSender);
    }
    Err(security_error(
        "platform has no available delivery transport",
    ))
}

/// One logical standalone send, including scheduler delivery facts.
#[derive(Clone, PartialEq)]
pub struct DeliverySendRequest {
    /// Target platform registry key.
    pub platform: String,
    /// Target chat identifier.
    pub chat_id: String,
    /// Logical unsplit text.
    pub text: String,
    /// Optional target thread.
    pub thread_id: Option<String>,
    /// Attachments carried only by the final chunk.
    pub media: Vec<PluginMediaAttachment>,
    /// Optional scheduler notification choice.
    pub notify: Option<bool>,
    /// Optional scheduled-job identifier forwarded to standalone hooks.
    pub job_id: Option<String>,
    /// Originating session platform, absent outside a session.
    pub origin: Option<String>,
    /// Whether more messages from the same turn are expected.
    pub interim: bool,
    /// Forces every attachment to document shape.
    pub force_document: bool,
    /// Mention identifiers forwarded to the first routing decision.
    pub mentions: Vec<String>,
    /// Plain additional delivery facts.
    pub metadata: BTreeMap<String, Value>,
}

impl fmt::Debug for DeliverySendRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeliverySendRequest")
            .field("platform", &self.platform)
            .field("chat_id", &self.chat_id)
            .field("text_bytes", &self.text.len())
            .field("thread_id", &self.thread_id)
            .field("media", &self.media)
            .field("notify", &self.notify)
            .field("job_id", &self.job_id)
            .field("origin", &self.origin)
            .field("interim", &self.interim)
            .field("force_document", &self.force_document)
            .field("mentions", &self.mentions)
            .field("metadata_keys", &self.metadata.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl DeliverySendRequest {
    /// Creates a text-only request with no scheduler facts.
    pub fn new(platform: &str, chat_id: &str, text: &str) -> Self {
        Self {
            platform: platform.to_owned(),
            chat_id: chat_id.to_owned(),
            text: text.to_owned(),
            thread_id: None,
            media: Vec::new(),
            notify: None,
            job_id: None,
            origin: None,
            interim: false,
            force_document: false,
            mentions: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    /// Adds a target thread.
    pub fn with_thread(mut self, thread_id: &str) -> Self {
        self.thread_id = Some(thread_id.to_owned());
        self
    }

    /// Replaces the attachment list.
    pub fn with_media(mut self, media: Vec<PluginMediaAttachment>) -> Self {
        self.media = media;
        self
    }

    /// Adds scheduled-delivery notification and job facts.
    pub fn with_schedule(mut self, notify: bool, job_id: &str) -> Self {
        self.notify = Some(notify);
        self.job_id = Some(job_id.to_owned());
        self
    }

    /// Adds public plain metadata; reserved keys are filtered again on read.
    pub fn with_metadata(mut self, metadata: BTreeMap<String, Value>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Returns only public plain metadata, excluding routing and private keys.
    pub fn public_metadata(&self) -> BTreeMap<String, Value> {
        self.metadata
            .iter()
            .filter(|(key, _)| key.as_str() != "thread_id" && !key.starts_with('_'))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    /// Validates logical-send bounds and metadata before any hook executes.
    pub fn validate(&self) -> HermesResult<()> {
        if self.platform.len() > MAX_PLATFORM_NAME_BYTES || !valid_platform_name(&self.platform) {
            return Err(config_error("delivery platform name is malformed"));
        }
        required_text(
            &self.chat_id,
            MAX_DELIVERED_ID_BYTES,
            "delivery chat identifier",
        )?;
        bounded_text(&self.text, MAX_PLATFORM_MESSAGE_BYTES, "delivery text")?;
        if self.text.chars().count() > MAX_PLATFORM_MESSAGE_CHARS {
            return Err(config_error("delivery text exceeds the character bound"));
        }
        if self.text.trim().is_empty() && self.media.is_empty() {
            return Err(config_error("a delivery needs text or media"));
        }
        if let Some(thread) = &self.thread_id {
            required_text(thread, MAX_DELIVERED_ID_BYTES, "delivery thread identifier")?;
        }
        if let Some(job_id) = &self.job_id {
            required_text(job_id, MAX_DELIVERED_ID_BYTES, "scheduled job identifier")?;
        }
        if let Some(origin) = &self.origin {
            required_text(origin, MAX_PLATFORM_NAME_BYTES, "delivery origin")?;
        }
        if self.mentions.len() > MAX_METADATA_ITEMS {
            return Err(config_error("too many delivery mentions"));
        }
        for mention in &self.mentions {
            required_text(mention, MAX_DELIVERED_ID_BYTES, "delivery mention")?;
        }
        if self.metadata.len() > MAX_METADATA_ITEMS {
            return Err(config_error("too many delivery metadata fields"));
        }
        for (key, value) in &self.metadata {
            required_text(key, MAX_PLATFORM_NAME_BYTES, "delivery metadata key")?;
            if !key.starts_with('_') && key != "thread_id" && sensitive_metadata_key(key) {
                return Err(security_error(
                    "public delivery metadata contains a credential key",
                ));
            }
            validate_metadata_value(value, 0)?;
        }
        Ok(())
    }
}

fn sensitive_metadata_key(key: &str) -> bool {
    let normalized = key.to_ascii_lowercase();
    [
        "token",
        "secret",
        "password",
        "credential",
        "api_key",
        "apikey",
    ]
    .iter()
    .any(|marker| normalized.contains(marker))
}

fn validate_metadata_value(value: &Value, depth: usize) -> HermesResult<()> {
    if depth > MAX_METADATA_DEPTH {
        return Err(config_error("delivery metadata nesting is too deep"));
    }
    match value {
        Value::String(text) => bounded_text(text, MAX_PLATFORM_SETTING_BYTES, "delivery metadata"),
        Value::Array(items) => {
            if items.len() > MAX_METADATA_ITEMS {
                return Err(config_error("delivery metadata array is too large"));
            }
            for item in items {
                validate_metadata_value(item, depth.saturating_add(1))?;
            }
            Ok(())
        }
        Value::Object(items) => {
            if items.len() > MAX_METADATA_ITEMS {
                return Err(config_error("delivery metadata object is too large"));
            }
            for (key, item) in items {
                required_text(key, MAX_PLATFORM_NAME_BYTES, "delivery metadata key")?;
                if sensitive_metadata_key(key) {
                    return Err(security_error(
                        "nested delivery metadata contains a credential key",
                    ));
                }
                validate_metadata_value(item, depth.saturating_add(1))?;
            }
            Ok(())
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => Ok(()),
    }
}

/// One bounded chunk presented to a transport hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeliveryChunk {
    /// Zero-based position in the logical send.
    pub index: usize,
    /// Chunk text within the selected transport's character bound.
    pub text: String,
    /// Whether no later chunk belongs to this logical send.
    pub is_last: bool,
    /// Attachments, populated only on the final chunk.
    pub media: Vec<PluginMediaAttachment>,
    /// Whether the transport may combine this text and media as a caption.
    pub captioned: bool,
}

/// Splits only after routing and attaches media only to the final chunk.
pub fn bounded_delivery_chunks(
    request: &DeliverySendRequest,
    route: &StandalonePlatformRoute,
) -> HermesResult<Vec<DeliveryChunk>> {
    request.validate()?;
    if request.platform != route.platform
        || request.chat_id != route.chat_id
        || request.thread_id != route.thread_id
    {
        return Err(security_error("delivery request and resolved route differ"));
    }
    let limit = route.effective_limit();
    if limit == 0 {
        return Err(config_error("delivery chunk limit must be positive"));
    }
    let texts = split_delivery_text(&request.text, limit)?;
    if texts.len() > MAX_DELIVERY_CHUNKS {
        return Err(config_error("delivery would exceed the chunk-count bound"));
    }
    let total = texts.len();
    let captioned = route.captionable && request.media.len() == 1 && total == 1;
    let chunks = texts
        .into_iter()
        .enumerate()
        .map(|(index, text)| {
            let is_last = index == total.saturating_sub(1);
            DeliveryChunk {
                index,
                text,
                is_last,
                media: if is_last {
                    request
                        .media
                        .iter()
                        .map(|attachment| attachment.for_standalone(request.force_document))
                        .collect()
                } else {
                    Vec::new()
                },
                captioned: captioned && is_last,
            }
        })
        .collect();
    Ok(chunks)
}

fn split_delivery_text(text: &str, limit: usize) -> HermesResult<Vec<String>> {
    if text.is_empty() {
        return Ok(vec![String::new()]);
    }
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0_usize;
    for character in text.chars() {
        if current_chars >= limit {
            chunks.push(std::mem::take(&mut current));
            current_chars = 0;
            if chunks.len() > MAX_DELIVERY_CHUNKS {
                return Err(config_error("delivery exceeds the chunk-count bound"));
            }
        }
        current.push(character);
        current_chars = current_chars.saturating_add(1);
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    Ok(chunks)
}

/// Whether a transport accepted a complete chunk or failed its send.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryTransportState {
    /// The complete chunk was accepted, possibly for later finalization.
    Accepted,
    /// The complete chunk was not accepted; partial evidence may still exist.
    Failed,
}

/// Outcome of a transport's attempt to send one chunk.
#[derive(Clone, PartialEq, Eq)]
pub struct DeliveryTransportOutcome {
    /// Acceptance state, separate from partial-delivery evidence.
    pub state: DeliveryTransportState,
    /// Optional primary message identifier.
    pub message_id: Option<String>,
    /// Every accepted part, including parts of a failed split send.
    pub delivered_ids: Vec<String>,
    /// Exact prefix of this chunk known to be visible after a failure.
    pub delivered_text: Option<String>,
    /// Sanitized transport error for a failed chunk.
    pub error: Option<String>,
    /// Whether delivery may have occurred without confirmation.
    pub uncertain: bool,
    /// Whether the transport knows nothing left the local process.
    pub never_sent: bool,
    /// Whether the transport took responsibility for final delivery.
    pub transport_owned: bool,
}

impl fmt::Debug for DeliveryTransportOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeliveryTransportOutcome")
            .field("state", &self.state)
            .field("message_id", &self.message_id)
            .field("delivered_ids", &self.delivered_ids)
            .field(
                "delivered_text_bytes",
                &self.delivered_text.as_ref().map(String::len),
            )
            .field("error", &self.error.as_ref().map(|_| REDACTED))
            .field("uncertain", &self.uncertain)
            .field("never_sent", &self.never_sent)
            .field("transport_owned", &self.transport_owned)
            .finish()
    }
}

impl DeliveryTransportOutcome {
    /// Whether the complete chunk was accepted.
    pub fn is_accepted(&self) -> bool {
        self.state == DeliveryTransportState::Accepted
    }

    /// Creates an accepted chunk outcome.
    pub fn accepted(message_id: Option<&str>) -> Self {
        Self {
            state: DeliveryTransportState::Accepted,
            message_id: message_id.map(str::to_owned),
            delivered_ids: Vec::new(),
            delivered_text: None,
            error: None,
            uncertain: false,
            never_sent: false,
            transport_owned: false,
        }
    }

    /// Creates a failed chunk outcome with explicit, non-textual uncertainty.
    pub fn failed(error: &str) -> Self {
        Self {
            state: DeliveryTransportState::Failed,
            message_id: None,
            delivered_ids: Vec::new(),
            delivered_text: None,
            error: Some(error.to_owned()),
            uncertain: false,
            never_sent: false,
            transport_owned: false,
        }
    }

    /// Records accepted identifiers, including identifiers on a partial failure.
    pub fn with_delivered_ids(mut self, ids: &[&str]) -> Self {
        self.delivered_ids = ids.iter().map(|id| (*id).to_owned()).collect();
        self
    }

    /// Records the exact visible prefix of the attempted chunk.
    pub fn with_delivered_text(mut self, delivered_text: &str) -> Self {
        self.delivered_text = Some(delivered_text.to_owned());
        self
    }

    /// Marks delivery uncertain independently of error wording.
    pub fn uncertain(mut self, uncertain: bool) -> Self {
        self.uncertain = uncertain;
        self
    }

    /// Marks a confirmed no-write failure as safe to retry.
    pub fn never_sent(mut self, never_sent: bool) -> Self {
        self.never_sent = never_sent;
        self
    }

    /// Marks an accepted send whose transport owns final completion.
    pub fn transport_owned(mut self, owned: bool) -> Self {
        self.transport_owned = owned;
        self
    }
}

/// Coarse final delivery status; partial is distinct from both other states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeliveryStatus {
    /// Every chunk was accepted or transferred effectively.
    Complete,
    /// Some delivery is confirmed or possible, but the send did not complete.
    Partial,
    /// Nothing was delivered or uncertain and the send did not complete.
    #[default]
    Failed,
}

/// Complete, non-lossy accounting for one logical send.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct PartialSendResult {
    /// Coarse status derived from confirmed and uncertain delivery.
    pub status: DeliveryStatus,
    /// Number of complete chunks accepted before the first failure.
    pub sent_chunks: usize,
    /// Zero-based first failed chunk; absent for pre-send failure or completion.
    pub failed_chunk_index: Option<usize>,
    /// Total chunks planned after transport selection.
    pub total_chunks: usize,
    /// Ordered unique identifiers accepted by the transport.
    pub delivered_ids: Vec<String>,
    /// Exact prefix of the logical text known to be visible.
    pub delivered_text: Option<String>,
    /// Sanitized transport failure, without credentials.
    pub error: Option<String>,
    /// Separate before/progress/after hook failure that cannot rewrite transport status.
    pub hook_error: Option<String>,
    /// Whether accepted or failed delivery is uncertain.
    pub uncertain: bool,
    /// True only when the whole logical send is confirmed never written.
    pub never_sent: bool,
    /// Whether a transport accepted ownership of completion.
    pub transport_owned: bool,
}

impl fmt::Debug for PartialSendResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PartialSendResult")
            .field("status", &self.status)
            .field("sent_chunks", &self.sent_chunks)
            .field("failed_chunk_index", &self.failed_chunk_index)
            .field("total_chunks", &self.total_chunks)
            .field("delivered_ids", &self.delivered_ids)
            .field(
                "delivered_text_bytes",
                &self.delivered_text.as_ref().map(String::len),
            )
            .field("error", &self.error)
            .field("hook_error", &self.hook_error)
            .field("uncertain", &self.uncertain)
            .field("never_sent", &self.never_sent)
            .field("transport_owned", &self.transport_owned)
            .finish()
    }
}

impl PartialSendResult {
    /// Whether no failure interrupted acceptance of all chunks.
    pub fn is_complete(&self) -> bool {
        self.status == DeliveryStatus::Complete
    }

    /// Whether any content is confirmed visible or may be visible.
    pub fn has_visible_delivery(&self) -> bool {
        self.sent_chunks > 0
            || !self.delivered_ids.is_empty()
            || self
                .delivered_text
                .as_ref()
                .is_some_and(|text| !text.is_empty())
            || self.uncertain
    }

    /// Only a confirmed no-write, wholly failed send may be retried blindly.
    pub fn retry_allowed(&self) -> bool {
        self.status == DeliveryStatus::Failed
            && self.never_sent
            && !self.has_visible_delivery()
            && self.failed_chunk_index.is_some()
    }

    /// Validates accounting supplied by a caller or state-machine test.
    pub fn validate(&self) -> HermesResult<()> {
        if self.total_chunks == 0 || self.sent_chunks > self.total_chunks {
            return Err(config_error(
                "delivery has impossible total chunk accounting",
            ));
        }
        if self
            .failed_chunk_index
            .is_some_and(|index| index >= self.total_chunks)
        {
            return Err(config_error(
                "failed chunk index is outside the logical send",
            ));
        }
        match self.status {
            DeliveryStatus::Complete
                if self.failed_chunk_index.is_some() || self.sent_chunks != self.total_chunks =>
            {
                return Err(config_error(
                    "complete delivery has inconsistent chunk accounting",
                ));
            }
            DeliveryStatus::Partial if !self.has_visible_delivery() => {
                return Err(config_error(
                    "partial delivery lacks visible delivery evidence",
                ));
            }
            DeliveryStatus::Partial if self.failed_chunk_index != Some(self.sent_chunks) => {
                return Err(config_error(
                    "partial delivery does not stop at the first unaccepted chunk",
                ));
            }
            DeliveryStatus::Failed
                if self.has_visible_delivery()
                    || self.sent_chunks != 0
                    || self.failed_chunk_index.is_some_and(|index| index != 0) =>
            {
                return Err(config_error(
                    "failed delivery has inconsistent visibility or first-chunk accounting",
                ));
            }
            _ => {}
        }
        if self.never_sent && self.has_visible_delivery() {
            return Err(config_error(
                "never-sent delivery contains delivery evidence",
            ));
        }
        validate_delivery_ids(&self.delivered_ids)?;
        Ok(())
    }
}

fn validate_delivery_ids(ids: &[String]) -> HermesResult<()> {
    if ids.len() > MAX_DELIVERED_IDS {
        return Err(config_error("too many delivered message identifiers"));
    }
    let mut unique = BTreeSet::new();
    for id in ids {
        required_text(id, MAX_DELIVERED_ID_BYTES, "delivered message identifier")?;
        if !unique.insert(id) {
            return Err(config_error("delivered message identifiers are not unique"));
        }
    }
    Ok(())
}

/// Progress notifications emitted around transport hooks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryProgress {
    /// Chunking is complete and transport calls are about to start.
    Started {
        /// Number of chunks planned for this logical send.
        total_chunks: usize,
    },
    /// A chunk is about to be passed to the transport.
    ChunkStarted {
        /// Zero-based chunk position.
        index: usize,
    },
    /// A complete chunk was accepted.
    ChunkAccepted {
        /// Zero-based chunk position.
        index: usize,
    },
    /// Transport and after-send processing have settled.
    Finished {
        /// Transport status, unaffected by after-send hook failures.
        status: DeliveryStatus,
    },
}

/// Decision returned by before/after/progress hooks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeliveryHookOutcome {
    /// Continue the state machine.
    Continue,
    /// Refuse further work with a reason that will be sanitized.
    Reject {
        /// Hook-provided reason, never allowed to hide prior delivery.
        reason: String,
    },
}

/// Delivery callbacks implemented by a platform host or test transport.
pub trait PlatformDeliveryHooks {
    /// Validates or prepares a fully routed logical send.
    fn before_send(
        &mut self,
        _request: &DeliverySendRequest,
        _route: &StandalonePlatformRoute,
    ) -> HermesResult<DeliveryHookOutcome> {
        Ok(DeliveryHookOutcome::Continue)
    }

    /// Sends one already-bounded chunk through the selected transport.
    fn send_chunk(
        &mut self,
        request: &DeliverySendRequest,
        route: &StandalonePlatformRoute,
        chunk: &DeliveryChunk,
    ) -> DeliveryTransportOutcome;

    /// Observes settled accounting; rejection cannot erase visible delivery.
    fn after_send(
        &mut self,
        _request: &DeliverySendRequest,
        _route: &StandalonePlatformRoute,
        _result: &PartialSendResult,
    ) -> HermesResult<DeliveryHookOutcome> {
        Ok(DeliveryHookOutcome::Continue)
    }

    /// Observes progress without generating duplicate transport calls.
    fn on_progress(&mut self, _progress: &DeliveryProgress) -> HermesResult<DeliveryHookOutcome> {
        Ok(DeliveryHookOutcome::Continue)
    }
}

/// Executes bounded chunks and preserves exact partial-send accounting.
pub fn run_platform_delivery(
    hooks: &mut dyn PlatformDeliveryHooks,
    request: &DeliverySendRequest,
    route: &StandalonePlatformRoute,
) -> HermesResult<PartialSendResult> {
    let chunks = bounded_delivery_chunks(request, route)?;
    let total_chunks = chunks.len();
    let mut public_request = request.clone();
    public_request.metadata = request.public_metadata();
    if let Some(reason) =
        hook_rejection(hooks.before_send(&public_request, route), route.settings())
    {
        return Ok(pre_send_failure(total_chunks, reason));
    }
    if let Some(reason) = hook_rejection(
        hooks.on_progress(&DeliveryProgress::Started { total_chunks }),
        route.settings(),
    ) {
        return Ok(pre_send_failure(total_chunks, reason));
    }
    let mut accumulator = SendAccumulator::new(total_chunks);
    let mut chunk_request = public_request.clone();
    for chunk in &chunks {
        if let Some(reason) = hook_rejection(
            hooks.on_progress(&DeliveryProgress::ChunkStarted { index: chunk.index }),
            route.settings(),
        ) {
            accumulator.fail(
                chunk,
                DeliveryTransportOutcome::failed(&reason).never_sent(true),
                route.settings(),
            );
            break;
        }
        let outcome = hooks.send_chunk(&chunk_request, route, chunk);
        chunk_request.mentions.clear();
        match validate_transport_outcome(chunk, &outcome) {
            Ok(()) if outcome.is_accepted() => {
                if accumulator.id_capacity_exceeded(&outcome) {
                    accumulator.accept_with_id_overflow(chunk, &outcome);
                    break;
                }
                accumulator.accept(chunk, &outcome, route.settings())?;
                if let Some(reason) = hook_rejection(
                    hooks.on_progress(&DeliveryProgress::ChunkAccepted { index: chunk.index }),
                    route.settings(),
                ) {
                    accumulator.hook_error = Some(reason);
                    if !chunk.is_last {
                        accumulator.stop_before(chunk.index.saturating_add(1));
                        break;
                    }
                }
            }
            Ok(()) => {
                accumulator.fail(chunk, outcome, route.settings());
                break;
            }
            Err(error) => {
                let sanitized = sanitize_delivery_error(&error.to_string(), route.settings());
                accumulator.fail(
                    chunk,
                    DeliveryTransportOutcome::failed(&sanitized).uncertain(true),
                    route.settings(),
                );
                break;
            }
        }
    }
    let mut result = accumulator.finish();
    if let Some(reason) = hook_rejection(
        hooks.after_send(&public_request, route, &result),
        route.settings(),
    ) {
        append_hook_error(&mut result.hook_error, reason);
    }
    if let Some(reason) = hook_rejection(
        hooks.on_progress(&DeliveryProgress::Finished {
            status: result.status,
        }),
        route.settings(),
    ) {
        append_hook_error(&mut result.hook_error, reason);
    }
    result.validate()?;
    Ok(result)
}

fn append_hook_error(target: &mut Option<String>, reason: String) {
    match target {
        Some(existing) => {
            if existing.len() < MAX_DELIVERY_ERROR_BYTES {
                existing.push_str("; ");
                existing.push_str(&reason);
                *existing = bounded_error(existing);
            }
        }
        None => *target = Some(reason),
    }
}

fn hook_rejection(
    outcome: HermesResult<DeliveryHookOutcome>,
    settings: &PlatformSettings,
) -> Option<String> {
    let reason = match outcome {
        Ok(DeliveryHookOutcome::Continue) => return None,
        Ok(DeliveryHookOutcome::Reject { reason }) => reason,
        Err(error) => error.to_string(),
    };
    Some(sanitize_delivery_error(&reason, settings))
}

fn pre_send_failure(total_chunks: usize, error: String) -> PartialSendResult {
    PartialSendResult {
        total_chunks,
        error: Some(error),
        never_sent: true,
        ..PartialSendResult::default()
    }
}

fn sanitize_delivery_error(error: &str, settings: &PlatformSettings) -> String {
    let redacted = settings.redact_public(error);
    let safe = if redacted == error {
        error.to_owned()
    } else {
        "delivery error contained protected material".to_owned()
    };
    let cleaned: String = safe
        .chars()
        .map(|character| match character {
            '\r' | '\n' | '\t' => ' ',
            character if character.is_control() => ' ',
            character => character,
        })
        .collect();
    bounded_error(&cleaned)
}

fn bounded_error(error: &str) -> String {
    let mut output = String::new();
    for character in error.chars() {
        if output.len().saturating_add(character.len_utf8()) > MAX_DELIVERY_ERROR_BYTES {
            break;
        }
        output.push(character);
    }
    output
}

fn validate_transport_outcome(
    chunk: &DeliveryChunk,
    outcome: &DeliveryTransportOutcome,
) -> HermesResult<()> {
    validate_delivery_ids(&outcome.delivered_ids)?;
    if let Some(id) = &outcome.message_id {
        required_text(id, MAX_DELIVERED_ID_BYTES, "transport message identifier")?;
    }
    if let Some(prefix) = &outcome.delivered_text
        && !chunk.text.starts_with(prefix)
    {
        return Err(config_error(
            "transport returned a prefix outside the attempted chunk",
        ));
    }
    if outcome.is_accepted() && outcome.error.is_some() {
        return Err(config_error("accepted transport outcome contains an error"));
    }
    if outcome.is_accepted() && outcome.never_sent {
        return Err(config_error(
            "accepted transport outcome cannot be never-sent",
        ));
    }
    if outcome.is_accepted()
        && outcome
            .delivered_text
            .as_deref()
            .is_some_and(|prefix| prefix != chunk.text)
    {
        return Err(config_error(
            "accepted transport outcome contains only a partial prefix",
        ));
    }
    if !outcome.is_accepted() && outcome.transport_owned {
        return Err(config_error(
            "failed transport outcome cannot transfer ownership",
        ));
    }
    if outcome.never_sent
        && (!outcome.delivered_ids.is_empty()
            || outcome
                .delivered_text
                .as_ref()
                .is_some_and(|text| !text.is_empty())
            || outcome.uncertain)
    {
        return Err(config_error(
            "never-sent outcome contains delivery evidence",
        ));
    }
    Ok(())
}

#[derive(Debug)]
struct SendAccumulator {
    result: PartialSendResult,
    confirmed_text: String,
    interrupted: bool,
    hook_error: Option<String>,
}

impl SendAccumulator {
    fn new(total_chunks: usize) -> Self {
        Self {
            result: PartialSendResult {
                total_chunks,
                ..PartialSendResult::default()
            },
            confirmed_text: String::new(),
            interrupted: false,
            hook_error: None,
        }
    }

    fn id_capacity_exceeded(&self, outcome: &DeliveryTransportOutcome) -> bool {
        let mut identifiers: BTreeSet<&str> = self
            .result
            .delivered_ids
            .iter()
            .map(String::as_str)
            .collect();
        if outcome.delivered_ids.is_empty() {
            if let Some(id) = &outcome.message_id {
                identifiers.insert(id.as_str());
            }
        } else {
            identifiers.extend(outcome.delivered_ids.iter().map(String::as_str));
        }
        identifiers.len() > MAX_DELIVERED_IDS
    }

    fn accept_with_id_overflow(
        &mut self,
        chunk: &DeliveryChunk,
        outcome: &DeliveryTransportOutcome,
    ) {
        self.interrupted = true;
        self.result.failed_chunk_index = Some(chunk.index);
        let identifiers: Vec<&str> = if outcome.delivered_ids.is_empty() {
            outcome.message_id.as_deref().into_iter().collect()
        } else {
            outcome.delivered_ids.iter().map(String::as_str).collect()
        };
        for id in identifiers {
            if self.result.delivered_ids.len() >= MAX_DELIVERED_IDS {
                break;
            }
            if !self
                .result
                .delivered_ids
                .iter()
                .any(|existing| existing == id)
            {
                self.result.delivered_ids.push(id.to_owned());
            }
        }
        self.confirmed_text.push_str(&chunk.text);
        self.result.uncertain = true;
        self.result.transport_owned |= outcome.transport_owned;
        self.result.error =
            Some("accepted identifier bound was exceeded; accounting requires recovery".to_owned());
    }

    fn accept(
        &mut self,
        chunk: &DeliveryChunk,
        outcome: &DeliveryTransportOutcome,
        settings: &PlatformSettings,
    ) -> HermesResult<()> {
        if outcome.delivered_ids.is_empty() {
            if let Some(id) = &outcome.message_id {
                self.push_id(id.clone())?;
            }
        } else {
            for id in &outcome.delivered_ids {
                self.push_id(id.clone())?;
            }
        }
        self.result.sent_chunks = self.result.sent_chunks.saturating_add(1);
        self.result.uncertain |= outcome.uncertain;
        self.result.transport_owned |= outcome.transport_owned;
        self.confirmed_text.push_str(&chunk.text);
        if outcome.uncertain {
            self.result.error = Some(sanitize_delivery_error(
                "accepted delivery is uncertain",
                settings,
            ));
        }
        Ok(())
    }

    fn stop_before(&mut self, index: usize) {
        self.interrupted = true;
        self.result.failed_chunk_index = Some(index);
    }

    fn fail(
        &mut self,
        chunk: &DeliveryChunk,
        outcome: DeliveryTransportOutcome,
        settings: &PlatformSettings,
    ) {
        self.interrupted = true;
        self.result.failed_chunk_index = Some(chunk.index);
        let has_exact_prefix = outcome
            .delivered_text
            .as_ref()
            .is_some_and(|prefix| !prefix.is_empty());
        let unexplained_delivery = !outcome.delivered_ids.is_empty() && !has_exact_prefix;
        let mut identifier_overflow = false;
        for id in &outcome.delivered_ids {
            if self.result.delivered_ids.contains(id) {
                continue;
            }
            if self.result.delivered_ids.len() < MAX_DELIVERED_IDS {
                self.result.delivered_ids.push(id.clone());
            } else {
                identifier_overflow = true;
            }
        }
        if let Some(prefix) = outcome.delivered_text {
            self.confirmed_text.push_str(&prefix);
        }
        self.result.uncertain |= outcome.uncertain || unexplained_delivery || identifier_overflow;
        self.result.transport_owned |= outcome.transport_owned;
        self.result.never_sent = outcome.never_sent
            && self.result.sent_chunks == 0
            && self.result.delivered_ids.is_empty()
            && self.confirmed_text.is_empty()
            && !self.result.uncertain;
        self.result.error = outcome
            .error
            .as_deref()
            .map(|error| sanitize_delivery_error(error, settings))
            .or_else(|| Some("chunk delivery failed".to_owned()));
        if identifier_overflow {
            self.result.error = Some(
                "delivered identifier bound was exceeded; accounting requires recovery".to_owned(),
            );
        }
        if !self.confirmed_text.is_empty() {
            self.result.delivered_text = Some(self.confirmed_text.clone());
        }
    }

    fn push_id(&mut self, id: String) -> HermesResult<()> {
        if !self.result.delivered_ids.contains(&id) {
            if self.result.delivered_ids.len() >= MAX_DELIVERED_IDS {
                return Err(config_error("too many delivered message identifiers"));
            }
            self.result.delivered_ids.push(id);
        }
        Ok(())
    }

    fn finish(mut self) -> PartialSendResult {
        self.result.status =
            if !self.interrupted && self.result.sent_chunks == self.result.total_chunks {
                DeliveryStatus::Complete
            } else if self.result.has_visible_delivery() {
                DeliveryStatus::Partial
            } else {
                DeliveryStatus::Failed
            };
        if self.result.status != DeliveryStatus::Complete
            && self.result.delivered_text.is_none()
            && !self.confirmed_text.is_empty()
        {
            self.result.delivered_text = Some(self.confirmed_text.clone());
        }
        if self.result.status == DeliveryStatus::Complete {
            self.result.failed_chunk_index = None;
            self.result.error = None;
            self.result.never_sent = false;
            if !self.confirmed_text.is_empty() {
                self.result.delivered_text = Some(self.confirmed_text);
            }
        }
        self.result.hook_error = self.hook_error;
        self.result
    }
}

/// One requested progress edit or fresh progress send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnProgressUpdate {
    /// Monotonically increasing stream generation.
    pub revision: u64,
    /// Existing message to edit; absent requests a fresh send.
    pub message_id: Option<String>,
    /// Full text that should be visible after this update.
    pub text: String,
    /// Whether this is the last edit of the progress message.
    pub final_edit: bool,
    /// Whether this operation finalizes the whole turn.
    pub turn_final: bool,
    /// Optional in-band cursor removed only by a cosmetic final edit.
    pub cursor: Option<String>,
}

impl TurnProgressUpdate {
    /// Creates a non-final progress update.
    pub fn new(revision: u64, message_id: Option<&str>, text: &str) -> Self {
        Self {
            revision,
            message_id: message_id.map(str::to_owned),
            text: text.to_owned(),
            final_edit: false,
            turn_final: false,
            cursor: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProgressOperation {
    Edit,
    Send,
}

/// Validated transport operation emitted by the progress state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressEdit {
    /// Generation that must be echoed by its completion.
    pub revision: u64,
    /// Message identifier for an edit, absent for a fresh send.
    pub message_id: Option<String>,
    /// Full text to apply.
    pub text: String,
    /// Whether this is the final edit.
    pub final_edit: bool,
    operation: ProgressOperation,
}

impl ProgressEdit {
    /// Whether this operation edits an existing message or sends a fresh one.
    pub fn is_edit(&self) -> bool {
        self.operation == ProgressOperation::Edit
    }
}

/// Next action after progress request or settlement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgressDirective {
    /// Perform this edit or fresh send once.
    Apply(ProgressEdit),
    /// Repeat a confirmed no-write operation or an unconfirmed edit in place.
    Retry(ProgressEdit),
    /// A newer update is retained until the current operation settles.
    Deferred,
    /// Send only the currently unseen tail.
    SendFallback {
        /// Exact unseen suffix.
        text: String,
    },
    /// Ignore an operation older than the current generation.
    IgnoreStale,
    /// Ignore an already pending or settled generation.
    IgnoreDuplicate,
    /// No transport call is currently needed.
    Settled,
    /// Automatic resend is not safe; durable redelivery must decide what to do.
    RecoveryRequired,
}

#[derive(Debug, Clone)]
struct PendingProgressEdit {
    operation: ProgressEdit,
    turn_final: bool,
    cursor: Option<String>,
    prior_visible: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StreamDeliveryFlag {
    Fallback,
    DeliveryUncertain,
    FinalEditAmbiguous,
    HeadsDelivered,
    FinalResponseSent,
    RecoveryRequired,
    Terminal,
}

/// State for stream transport sends, fallback tails, and progress edits.
#[derive(Debug, Clone, Default)]
pub struct StreamConsumerDeliveryState {
    visible_text: String,
    last_revision: Option<u64>,
    pending: Option<PendingProgressEdit>,
    queued: Option<TurnProgressUpdate>,
    unconfirmed_edits: u8,
    safe_retries: u8,
    flags: BTreeSet<StreamDeliveryFlag>,
    message_id: Option<String>,
}

impl StreamConsumerDeliveryState {
    /// Creates state with no previously delivered head chunks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records whether all heads preceding the current tail were delivered.
    pub fn set_heads_delivered(&mut self, delivered: bool) {
        self.set_flag(StreamDeliveryFlag::HeadsDelivered, delivered);
    }

    /// Exact text currently known to be visible.
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Whether known or ambiguous content requires delivery recovery.
    pub fn needs_recovery(&self) -> bool {
        self.flags.contains(&StreamDeliveryFlag::RecoveryRequired)
    }

    /// Whether the whole response was reported delivered.
    pub fn final_response_sent(&self) -> bool {
        self.flags.contains(&StreamDeliveryFlag::FinalResponseSent)
    }

    /// Number of consecutive unconfirmed progress edits.
    pub fn unconfirmed_edits(&self) -> u8 {
        self.unconfirmed_edits
    }

    /// Admits one monotonically newer progress operation, suppressing duplicates.
    pub fn run_turn_progress(
        &mut self,
        update: &TurnProgressUpdate,
    ) -> HermesResult<ProgressDirective> {
        bounded_text(&update.text, MAX_PLATFORM_MESSAGE_BYTES, "progress text")?;
        if update.text.chars().count() > MAX_PLATFORM_MESSAGE_CHARS {
            return Err(config_error("progress text exceeds the character bound"));
        }
        if self.flags.contains(&StreamDeliveryFlag::Terminal) {
            return Ok(ProgressDirective::IgnoreStale);
        }
        if let Some(pending_revision) = self
            .pending
            .as_ref()
            .map(|pending| pending.operation.revision)
        {
            if update.revision < pending_revision {
                return Ok(ProgressDirective::IgnoreStale);
            }
            if update.revision == pending_revision {
                return Ok(ProgressDirective::IgnoreDuplicate);
            }
            if let Some(queued) = &self.queued {
                if update.revision < queued.revision {
                    return Ok(ProgressDirective::IgnoreStale);
                }
                if update.revision == queued.revision {
                    return Ok(ProgressDirective::IgnoreDuplicate);
                }
            }
            self.queued = Some(update.clone());
            return Ok(ProgressDirective::Deferred);
        }
        if self
            .last_revision
            .is_some_and(|last| update.revision < last)
        {
            return Ok(ProgressDirective::IgnoreStale);
        }
        if self.last_revision == Some(update.revision) {
            return Ok(ProgressDirective::IgnoreDuplicate);
        }
        let operation = if update.message_id.is_some() || self.message_id.is_some() {
            ProgressOperation::Edit
        } else {
            ProgressOperation::Send
        };
        let message_id = update
            .message_id
            .clone()
            .or_else(|| self.message_id.clone());
        let edit = ProgressEdit {
            revision: update.revision,
            message_id,
            text: update.text.clone(),
            final_edit: update.final_edit,
            operation,
        };
        self.pending = Some(PendingProgressEdit {
            operation: edit.clone(),
            turn_final: update.turn_final,
            cursor: update.cursor.clone(),
            prior_visible: self.visible_text.clone(),
        });
        Ok(ProgressDirective::Apply(edit))
    }

    /// Settles a progress operation only when its generation is current.
    pub fn settle_turn_progress(
        &mut self,
        revision: u64,
        result: &PartialSendResult,
    ) -> HermesResult<ProgressDirective> {
        let matches_pending = self
            .pending
            .as_ref()
            .is_some_and(|pending| pending.operation.revision == revision);
        if !matches_pending {
            let older_than_pending = self
                .pending
                .as_ref()
                .is_some_and(|pending| revision < pending.operation.revision);
            let older_than_settled = self.last_revision.is_some_and(|last| revision < last);
            return Ok(if older_than_pending || older_than_settled {
                ProgressDirective::IgnoreStale
            } else {
                ProgressDirective::IgnoreDuplicate
            });
        }
        let Some(pending) = self.pending.take() else {
            return Ok(ProgressDirective::IgnoreDuplicate);
        };
        result.validate()?;
        self.last_revision = Some(revision);
        if result.status == DeliveryStatus::Complete || self.cosmetic_final_landed(&pending, result)
        {
            self.apply_complete_progress(&pending, result);
            if result.uncertain {
                return Ok(ProgressDirective::RecoveryRequired);
            }
            if pending.turn_final && !self.final_response_sent() {
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
                return Ok(ProgressDirective::RecoveryRequired);
            }
            return Ok(if pending.turn_final {
                ProgressDirective::Settled
            } else {
                self.settled_or_deferred()
            });
        }
        self.set_flag(StreamDeliveryFlag::FinalResponseSent, false);
        self.merge_uncertainty(result);
        if let Some(prefix) = confirmed_visible_prefix(&pending.operation.text, result) {
            prefix.clone_into(&mut self.visible_text);
            self.set_flag(StreamDeliveryFlag::Fallback, true);
            if prefix.len() == pending.operation.text.len() {
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
            }
            return Ok(self.partial_progress_directive(&pending));
        }
        if is_unconfirmed_edit(&pending, result) {
            return Ok(self.settle_unconfirmed_edit(pending));
        }
        if result.retry_allowed() {
            return Ok(self.settle_safe_retry(pending));
        }
        self.set_flag(StreamDeliveryFlag::Fallback, true);
        if !result.delivered_ids.is_empty()
            || result
                .delivered_text
                .as_ref()
                .is_some_and(|prefix| !prefix.is_empty())
            || result.uncertain
        {
            self.visible_text = if pending.operation.operation == ProgressOperation::Edit {
                pending.prior_visible.clone()
            } else {
                String::new()
            };
            self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
            return Ok(ProgressDirective::RecoveryRequired);
        }
        if pending.turn_final {
            Ok(self.fallback_or_recovery(&pending.operation.text))
        } else {
            Ok(self.settled_or_deferred())
        }
    }

    /// Records a direct stream send and adopts only an exact partial prefix.
    pub fn record_stream_send(
        &mut self,
        text: &str,
        result: &PartialSendResult,
    ) -> HermesResult<()> {
        result.validate()?;
        match result.status {
            DeliveryStatus::Complete => {
                text.clone_into(&mut self.visible_text);
                self.unconfirmed_edits = 0;
                self.safe_retries = 0;
                self.set_flag(StreamDeliveryFlag::Fallback, false);
                self.set_flag(StreamDeliveryFlag::DeliveryUncertain, result.uncertain);
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, result.uncertain);
            }
            DeliveryStatus::Partial => {
                self.set_flag(StreamDeliveryFlag::Fallback, true);
                if let Some(prefix) = confirmed_visible_prefix(text, result) {
                    prefix.clone_into(&mut self.visible_text);
                    self.set_flag(
                        StreamDeliveryFlag::RecoveryRequired,
                        prefix.len() == text.len(),
                    );
                } else {
                    self.visible_text.clear();
                    self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
                }
                self.merge_uncertainty(result);
            }
            DeliveryStatus::Failed => self.set_flag(StreamDeliveryFlag::Fallback, true),
        }
        Ok(())
    }

    /// Computes the final consumer action without repeating visible content.
    pub fn stream_consumer_final(&mut self, full_text: &str) -> ProgressDirective {
        if self.flags.contains(&StreamDeliveryFlag::FinalResponseSent) {
            return ProgressDirective::IgnoreDuplicate;
        }
        if self.needs_recovery() {
            return ProgressDirective::RecoveryRequired;
        }
        self.set_flag(StreamDeliveryFlag::Terminal, true);
        let directive = self.fallback_or_recovery(full_text);
        if directive != ProgressDirective::Settled {
            return directive;
        }
        if !self.needs_recovery() {
            self.mark_final_sent();
        }
        if self.final_response_sent() && !self.needs_recovery() {
            ProgressDirective::Settled
        } else {
            ProgressDirective::RecoveryRequired
        }
    }

    /// Records a fallback send and closes the turn only on complete delivery.
    pub fn record_fallback_send(
        &mut self,
        full_text: &str,
        result: &PartialSendResult,
    ) -> HermesResult<ProgressDirective> {
        result.validate()?;
        let prior_visible = self.visible_text.clone();
        let attempted_tail = unseen_tail(full_text, &prior_visible).unwrap_or(full_text);
        match result.status {
            DeliveryStatus::Complete => {
                full_text.clone_into(&mut self.visible_text);
                self.unconfirmed_edits = 0;
                self.safe_retries = 0;
                self.set_flag(StreamDeliveryFlag::Fallback, false);
                self.set_flag(StreamDeliveryFlag::DeliveryUncertain, result.uncertain);
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, result.uncertain);
                if !result.uncertain {
                    self.mark_final_sent();
                }
                if self.final_response_sent() && !result.uncertain {
                    Ok(ProgressDirective::Settled)
                } else {
                    Ok(ProgressDirective::RecoveryRequired)
                }
            }
            DeliveryStatus::Partial => {
                if let Some(prefix) = confirmed_visible_prefix(attempted_tail, result) {
                    self.visible_text = format!("{prior_visible}{prefix}");
                    self.set_flag(StreamDeliveryFlag::Fallback, true);
                }
                self.merge_uncertainty(result);
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
                Ok(ProgressDirective::RecoveryRequired)
            }
            DeliveryStatus::Failed => {
                self.merge_uncertainty(result);
                self.set_flag(StreamDeliveryFlag::Fallback, true);
                self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
                Ok(ProgressDirective::RecoveryRequired)
            }
        }
    }

    fn apply_complete_progress(
        &mut self,
        pending: &PendingProgressEdit,
        result: &PartialSendResult,
    ) {
        self.visible_text.clone_from(&pending.operation.text);
        self.message_id = if pending.operation.operation == ProgressOperation::Send {
            result
                .delivered_ids
                .last()
                .cloned()
                .or_else(|| pending.operation.message_id.clone())
        } else {
            pending.operation.message_id.clone()
        };
        self.unconfirmed_edits = 0;
        self.safe_retries = 0;
        self.set_flag(StreamDeliveryFlag::DeliveryUncertain, result.uncertain);
        self.set_flag(StreamDeliveryFlag::FinalEditAmbiguous, false);
        self.set_flag(StreamDeliveryFlag::RecoveryRequired, result.uncertain);
        if pending.turn_final {
            self.set_flag(StreamDeliveryFlag::FinalResponseSent, false);
            if !result.uncertain {
                self.mark_final_sent();
            }
        }
    }

    fn cosmetic_final_landed(
        &self,
        pending: &PendingProgressEdit,
        result: &PartialSendResult,
    ) -> bool {
        if !pending.turn_final
            || result.status != DeliveryStatus::Failed
            || edit_landed_partly(result, &pending.operation.text)
            || result.uncertain
        {
            return false;
        }
        pending.cursor.as_deref().is_some_and(|cursor| {
            self.visible_text
                .strip_suffix(cursor)
                .is_some_and(|visible| visible == pending.operation.text)
        })
    }

    fn settle_unconfirmed_edit(&mut self, pending: PendingProgressEdit) -> ProgressDirective {
        if pending.turn_final && pending.operation.final_edit {
            self.visible_text.clone_from(&pending.operation.text);
            self.set_flag(StreamDeliveryFlag::FinalEditAmbiguous, true);
            self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
            return ProgressDirective::RecoveryRequired;
        }
        self.unconfirmed_edits = self.unconfirmed_edits.saturating_add(1);
        if self.unconfirmed_edits < MAX_UNCONFIRMED_PROGRESS_EDITS {
            let operation = pending.operation.clone();
            self.pending = Some(pending);
            ProgressDirective::Retry(operation)
        } else {
            self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
            ProgressDirective::RecoveryRequired
        }
    }

    fn settle_safe_retry(&mut self, pending: PendingProgressEdit) -> ProgressDirective {
        self.safe_retries = self.safe_retries.saturating_add(1);
        if self.safe_retries < MAX_UNCONFIRMED_PROGRESS_EDITS {
            let operation = pending.operation.clone();
            self.pending = Some(pending);
            ProgressDirective::Retry(operation)
        } else {
            self.set_flag(StreamDeliveryFlag::RecoveryRequired, true);
            ProgressDirective::RecoveryRequired
        }
    }

    fn partial_progress_directive(&mut self, pending: &PendingProgressEdit) -> ProgressDirective {
        if self.needs_recovery() {
            return ProgressDirective::RecoveryRequired;
        }
        if pending.turn_final {
            self.fallback_or_recovery(&pending.operation.text)
        } else {
            self.settled_or_deferred()
        }
    }

    fn settled_or_deferred(&mut self) -> ProgressDirective {
        if self.needs_recovery()
            || self.flags.contains(&StreamDeliveryFlag::Terminal)
            || self.pending.is_some()
        {
            return ProgressDirective::Settled;
        }
        let Some(update) = self.queued.take() else {
            return ProgressDirective::Settled;
        };
        match self.run_turn_progress(&update) {
            Ok(ProgressDirective::Apply(edit)) => ProgressDirective::Apply(edit),
            Ok(_) | Err(_) => ProgressDirective::RecoveryRequired,
        }
    }

    fn fallback_or_recovery(&self, full_text: &str) -> ProgressDirective {
        if self.flags.contains(&StreamDeliveryFlag::FinalEditAmbiguous) {
            return ProgressDirective::RecoveryRequired;
        }
        let tail = unseen_tail(full_text, &self.visible_text);
        if self.needs_recovery() && (self.visible_text.is_empty() || tail.is_none_or(str::is_empty))
        {
            return ProgressDirective::RecoveryRequired;
        }
        if self.flags.contains(&StreamDeliveryFlag::DeliveryUncertain)
            && self.visible_text.is_empty()
        {
            return ProgressDirective::RecoveryRequired;
        }
        match tail {
            Some("") => ProgressDirective::Settled,
            Some(text) => ProgressDirective::SendFallback {
                text: text.to_owned(),
            },
            None if self.flags.contains(&StreamDeliveryFlag::DeliveryUncertain) => {
                ProgressDirective::RecoveryRequired
            }
            None => ProgressDirective::SendFallback {
                text: full_text.to_owned(),
            },
        }
    }

    fn merge_uncertainty(&mut self, result: &PartialSendResult) {
        if result.uncertain {
            self.set_flag(StreamDeliveryFlag::DeliveryUncertain, true);
        }
    }

    fn mark_final_sent(&mut self) {
        if self.flags.contains(&StreamDeliveryFlag::HeadsDelivered) {
            self.set_flag(StreamDeliveryFlag::FinalResponseSent, true);
        }
        self.set_flag(StreamDeliveryFlag::Terminal, true);
    }

    fn set_flag(&mut self, flag: StreamDeliveryFlag, enabled: bool) {
        if enabled {
            self.flags.insert(flag);
        } else {
            self.flags.remove(&flag);
        }
    }
}

fn confirmed_visible_prefix<'a>(text: &'a str, result: &'a PartialSendResult) -> Option<&'a str> {
    let prefix = result.delivered_text.as_deref()?;
    if !prefix.is_empty() && prefix.len() <= text.len() && text.starts_with(prefix) {
        Some(prefix)
    } else {
        None
    }
}

fn is_unconfirmed_edit(pending: &PendingProgressEdit, result: &PartialSendResult) -> bool {
    pending.operation.operation == ProgressOperation::Edit
        && result.status == DeliveryStatus::Partial
        && result.uncertain
        && result.delivered_ids.is_empty()
        && result.delivered_text.as_ref().is_none_or(String::is_empty)
}

fn edit_landed_partly(result: &PartialSendResult, text: &str) -> bool {
    if result.status != DeliveryStatus::Partial {
        return false;
    }
    match result.delivered_text.as_deref() {
        Some(prefix) if !prefix.is_empty() => prefix != text,
        Some(_) | None => !result.delivered_ids.is_empty(),
    }
}

fn unseen_tail<'a>(full_text: &'a str, visible: &str) -> Option<&'a str> {
    if visible.is_empty() {
        return Some(full_text);
    }
    full_text.strip_prefix(visible)
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::error::Error;

    use serde_json::json;

    use super::*;

    type TestResult = Result<(), Box<dyn Error>>;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum TestEvent {
        Before,
        Progress(DeliveryProgress),
        Send(usize),
        After(DeliveryStatus),
    }

    #[derive(Default)]
    struct ScriptedHooks {
        outcomes: VecDeque<DeliveryTransportOutcome>,
        events: Vec<TestEvent>,
        chunks: Vec<DeliveryChunk>,
        schedule_facts: Vec<(Option<bool>, Option<String>)>,
        transports: Vec<StandaloneTransport>,
        observed_tokens: Vec<Option<String>>,
        metadata_observations: Vec<BTreeMap<String, Value>>,
        mention_observations: Vec<Vec<String>>,
        before_reject: Option<String>,
        after_reject: Option<String>,
        reject_started_chunk: Option<usize>,
        reject_accepted_chunk: Option<usize>,
    }

    impl PlatformDeliveryHooks for ScriptedHooks {
        fn before_send(
            &mut self,
            _request: &DeliverySendRequest,
            route: &StandalonePlatformRoute,
        ) -> HermesResult<DeliveryHookOutcome> {
            self.events.push(TestEvent::Before);
            self.transports.push(route.transport);
            self.observed_tokens
                .push(route.settings().token().map(str::to_owned));
            if let Some(reason) = &self.before_reject {
                return Ok(DeliveryHookOutcome::Reject {
                    reason: reason.clone(),
                });
            }
            Ok(DeliveryHookOutcome::Continue)
        }

        fn send_chunk(
            &mut self,
            request: &DeliverySendRequest,
            _route: &StandalonePlatformRoute,
            chunk: &DeliveryChunk,
        ) -> DeliveryTransportOutcome {
            self.events.push(TestEvent::Send(chunk.index));
            self.chunks.push(chunk.clone());
            self.schedule_facts
                .push((request.notify, request.job_id.clone()));
            self.metadata_observations.push(request.metadata.clone());
            self.mention_observations.push(request.mentions.clone());
            let generated_id = format!("message-{}", chunk.index);
            self.outcomes
                .pop_front()
                .unwrap_or_else(|| DeliveryTransportOutcome::accepted(Some(&generated_id)))
        }

        fn after_send(
            &mut self,
            _request: &DeliverySendRequest,
            _route: &StandalonePlatformRoute,
            result: &PartialSendResult,
        ) -> HermesResult<DeliveryHookOutcome> {
            self.events.push(TestEvent::After(result.status));
            if let Some(reason) = &self.after_reject {
                return Ok(DeliveryHookOutcome::Reject {
                    reason: reason.clone(),
                });
            }
            Ok(DeliveryHookOutcome::Continue)
        }

        fn on_progress(
            &mut self,
            progress: &DeliveryProgress,
        ) -> HermesResult<DeliveryHookOutcome> {
            self.events.push(TestEvent::Progress(progress.clone()));
            let reject_started = match progress {
                DeliveryProgress::ChunkStarted { index } => {
                    self.reject_started_chunk == Some(*index)
                }
                _ => false,
            };
            let reject_accepted = match progress {
                DeliveryProgress::ChunkAccepted { index } => {
                    self.reject_accepted_chunk == Some(*index)
                }
                _ => false,
            };
            if reject_started || reject_accepted {
                return Ok(DeliveryHookOutcome::Reject {
                    reason: "progress observer stopped the send".to_owned(),
                });
            }
            Ok(DeliveryHookOutcome::Continue)
        }
    }

    fn map_of(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn router_with(entry: PlatformRegistryEntry) -> HermesResult<StandaloneDeliveryRouter> {
        let mut router = StandaloneDeliveryRouter::default();
        router.register(entry)?;
        Ok(router)
    }

    fn standalone_route(
        request: &DeliverySendRequest,
        maximum: usize,
    ) -> HermesResult<StandalonePlatformRoute> {
        let sender = PlatformStandaloneSender::new(maximum)
            .with_media_policy(PluginMediaAttachmentPolicy::allow_all());
        let entry = PlatformRegistryEntry::new(&request.platform)?.with_standalone_sender(sender);
        router_with(entry)?.route(request)
    }

    fn complete_result() -> PartialSendResult {
        PartialSendResult {
            status: DeliveryStatus::Complete,
            sent_chunks: 1,
            total_chunks: 1,
            delivered_ids: vec!["message-0".to_owned()],
            ..PartialSendResult::default()
        }
    }

    fn partial_result(prefix: Option<&str>, uncertain: bool) -> PartialSendResult {
        PartialSendResult {
            status: DeliveryStatus::Partial,
            failed_chunk_index: Some(0),
            total_chunks: 1,
            delivered_ids: vec!["fragment-0".to_owned()],
            delivered_text: prefix.map(str::to_owned),
            error: Some("send did not finish".to_owned()),
            uncertain,
            ..PartialSendResult::default()
        }
    }

    fn failed_result(uncertain: bool) -> PartialSendResult {
        PartialSendResult {
            status: if uncertain {
                DeliveryStatus::Partial
            } else {
                DeliveryStatus::Failed
            },
            failed_chunk_index: Some(0),
            total_chunks: 1,
            error: Some("transport timeout".to_owned()),
            uncertain,
            ..PartialSendResult::default()
        }
    }

    fn sample_spec(bindings: Vec<PlatformEnvBinding>) -> HermesResult<PlatformPluginConfigSpec> {
        PlatformPluginConfigSpec::new("sample", "Sample platform", bindings)
    }

    #[test]
    fn environment_names_reject_malformed_system_and_colliding_bindings() {
        for name in [
            "",
            "lower_case",
            "1START",
            "HAS-DASH",
            "HAS SPACE",
            "HAS=EQUAL",
            "PATH",
            "GATEWAY_RESERVED",
            "HOME",
        ] {
            let binding = PlatformEnvBinding::secret("token", name);
            assert!(sample_spec(vec![binding]).is_err(), "accepted {name:?}");
        }
        let overlong = "A".repeat(MAX_PLATFORM_ENV_NAME_BYTES + 1);
        assert!(sample_spec(vec![PlatformEnvBinding::secret("token", &overlong)]).is_err());

        let duplicate_name = sample_spec(vec![
            PlatformEnvBinding::secret("token", "PLUGIN_VALUE"),
            PlatformEnvBinding::secret("api_key", "PLUGIN_VALUE"),
        ]);
        assert!(duplicate_name.is_err());
        let duplicate_setting = sample_spec(vec![
            PlatformEnvBinding::secret("token", "PLUGIN_FIRST"),
            PlatformEnvBinding::secret("token", "PLUGIN_SECOND"),
        ]);
        assert!(duplicate_setting.is_err());
        let derived_collision = sample_spec(vec![
            PlatformEnvBinding::new("home_channel", "PLUGIN_HOME", PlatformSettingKind::Text),
            PlatformEnvBinding::new("topic", "PLUGIN_HOME_THREAD_ID", PlatformSettingKind::Text),
        ]);
        assert!(derived_collision.is_err());
    }

    #[test]
    fn declaration_defaults_required_secrets_and_setup_are_safe() -> TestResult {
        let required_token = PlatformEnvBinding::secret("token", "PLUGIN_TOKEN").required(true);
        let setup = PlatformSetupMetadata::new("Connect", "Provide the account credential")
            .with_step(PlatformSetupStep {
                key: "credential".to_owned(),
                prompt: "Enter credential".to_owned(),
                secret: true,
                optional: false,
                env_name: Some("PLUGIN_TOKEN".to_owned()),
            });
        let spec = sample_spec(vec![required_token])?.with_setup_metadata(setup)?;
        let resolver = PlatformSettingsResolver::new(spec.clone())?;
        assert_eq!(
            spec.setup_metadata().map(|metadata| metadata.steps.len()),
            Some(1)
        );
        assert!(
            resolver
                .resolve(
                    &PlatformConfigInput::default(),
                    &BTreeMap::new(),
                    PlatformActivation::default(),
                )
                .is_err()
        );
        assert!(
            sample_spec(vec![
                PlatformEnvBinding::secret("token", "PLUGIN_TOKEN").with_default("embedded-secret")
            ])
            .is_err()
        );
        let empty_resolver = PlatformSettingsResolver::new(sample_spec(Vec::new())?)?;
        let settings = empty_resolver.resolve(
            &PlatformConfigInput::default(),
            &BTreeMap::new(),
            PlatformActivation {
                configured: Some(false),
                requirements: PlatformRequirements::Met,
            },
        )?;
        assert!(!settings.enabled());
        assert_eq!(settings.reply_to_mode(), "first");
        assert!(settings.typing_indicator());
        assert_eq!(settings.token(), None);
        Ok(())
    }

    #[test]
    fn environment_precedes_saved_config_and_defaults_without_type_loss() -> TestResult {
        let bindings = vec![
            PlatformEnvBinding::secret("token", "PLUGIN_TOKEN"),
            PlatformEnvBinding::new(
                "attempts",
                "PLUGIN_ATTEMPTS",
                PlatformSettingKind::UnsignedInteger,
            )
            .with_default("2"),
            PlatformEnvBinding::new("verbose", "PLUGIN_VERBOSE", PlatformSettingKind::Boolean)
                .with_default("false"),
            PlatformEnvBinding::new(
                "channels",
                "PLUGIN_CHANNELS",
                PlatformSettingKind::StringList,
            )
            .with_default("default"),
        ];
        let resolver = PlatformSettingsResolver::new(sample_spec(bindings)?)?;
        let mut saved = PlatformConfigInput {
            token: Some("saved-credential".to_owned()),
            reply_to_mode: Some("all".to_owned()),
            ..PlatformConfigInput::default()
        };
        saved.extra.insert("attempts".to_owned(), json!(7));
        saved
            .extra
            .insert("custom".to_owned(), json!({"nested": [1, true]}));
        let environment = map_of(&[
            ("PLUGIN_TOKEN", "environment-credential"),
            ("PLUGIN_ATTEMPTS", "9"),
            ("PLUGIN_VERBOSE", "yes"),
            ("PLUGIN_CHANNELS", "alpha, beta, ,gamma"),
        ]);
        let settings = resolver.resolve(&saved, &environment, PlatformActivation::default())?;
        assert_eq!(settings.token(), Some("environment-credential"));
        assert_eq!(settings.reply_to_mode(), "all");
        assert_eq!(settings.extra().get("attempts"), Some(&json!(9)));
        assert_eq!(settings.extra().get("verbose"), Some(&json!(true)));
        assert_eq!(
            settings.extra().get("channels"),
            Some(&json!(["alpha", "beta", "gamma"]))
        );
        assert_eq!(
            settings.extra().get("custom"),
            Some(&json!({"nested": [1, true]}))
        );
        assert_eq!(
            settings.source("token"),
            Some(PlatformSettingSource::Environment)
        );
        assert_eq!(
            settings.source("attempts"),
            Some(PlatformSettingSource::Environment)
        );
        assert_eq!(
            settings.source("reply_to_mode"),
            Some(PlatformSettingSource::ExplicitConfig)
        );
        Ok(())
    }

    #[test]
    fn malformed_values_fail_closed_without_echoing_secrets() -> TestResult {
        let bindings = vec![
            PlatformEnvBinding::new("verbose", "PLUGIN_FLAG", PlatformSettingKind::Boolean),
            PlatformEnvBinding::new(
                "attempts",
                "PLUGIN_COUNT",
                PlatformSettingKind::UnsignedInteger,
            ),
            PlatformEnvBinding::secret("token", "PLUGIN_TOKEN").required(true),
        ];
        let resolver = PlatformSettingsResolver::new(sample_spec(bindings)?)?;
        let saved = PlatformConfigInput {
            token: Some("saved-credential".to_owned()),
            ..PlatformConfigInput::default()
        };
        for (name, value) in [
            ("PLUGIN_FLAG", "not-a-boolean-secret-shaped"),
            ("PLUGIN_COUNT", "-1"),
            ("PLUGIN_COUNT", "999999999999999999999999999"),
        ] {
            let environment = map_of(&[(name, value)]);
            let error = resolver.resolve(&saved, &environment, PlatformActivation::default());
            let Some(error) = error.err() else {
                return Err("malformed environment value was accepted".into());
            };
            assert!(!error.to_string().contains(value));
        }
        let environment = map_of(&[("PLUGIN_TOKEN", "bad\0credential")]);
        let error = resolver.resolve(&saved, &environment, PlatformActivation::default());
        assert!(error.is_err());
        Ok(())
    }

    #[test]
    fn settings_preserve_declared_fields_and_redact_credentials() -> TestResult {
        let resolver = PlatformSettingsResolver::new(sample_spec(Vec::new())?)?;
        let mut saved = PlatformConfigInput {
            enabled: Some(false),
            token: Some("primary-credential".to_owned()),
            api_key: Some("secondary-credential".to_owned()),
            home_channel: Some(PlatformHomeChannel {
                chat_id: "chat-7".to_owned(),
                name: "Home".to_owned(),
                thread_id: Some("thread-2".to_owned()),
            }),
            reply_to_mode: Some("all".to_owned()),
            typing_indicator: Some(false),
            typing_status_text: Some("working".to_owned()),
            ..PlatformConfigInput::default()
        };
        saved.extra.insert("region".to_owned(), json!("west"));
        saved
            .extra
            .insert(INTERNAL_ENABLED_MARKER.to_owned(), json!(true));
        let settings = resolver.resolve(&saved, &BTreeMap::new(), PlatformActivation::default())?;
        assert!(!settings.enabled());
        assert_eq!(settings.token(), Some("primary-credential"));
        assert_eq!(settings.api_key(), Some("secondary-credential"));
        assert_eq!(settings.reply_to_mode(), "all");
        assert!(!settings.typing_indicator());
        assert_eq!(settings.typing_status_text(), Some("working"));
        assert_eq!(
            settings.home_channel().map(|home| home.chat_id.as_str()),
            Some("chat-7")
        );
        assert!(!settings.extra().contains_key(INTERNAL_ENABLED_MARKER));
        let debug = format!("{settings:?}");
        assert!(!debug.contains("primary-credential"));
        assert!(!debug.contains("secondary-credential"));
        assert!(
            settings
                .ensure_public_safe("failure primary-credential")
                .is_err()
        );
        assert!(settings.ensure_public_safe("token=another-value").is_err());
        Ok(())
    }

    #[test]
    fn home_environment_and_explicit_enablement_have_correct_precedence() -> TestResult {
        let bindings = vec![
            PlatformEnvBinding::new("home_channel", "PLUGIN_HOME", PlatformSettingKind::Text),
            PlatformEnvBinding::new("enabled", "PLUGIN_ENABLED", PlatformSettingKind::Boolean),
        ];
        let resolver = PlatformSettingsResolver::new(sample_spec(bindings)?)?;
        let saved = PlatformConfigInput {
            enabled: Some(false),
            ..PlatformConfigInput::default()
        };
        let environment = map_of(&[
            ("PLUGIN_HOME", "chat-9"),
            ("PLUGIN_HOME_NAME", "Scheduled"),
            ("PLUGIN_HOME_THREAD_ID", "thread-4"),
            ("PLUGIN_ENABLED", "true"),
        ]);
        let settings = resolver.resolve(
            &saved,
            &environment,
            PlatformActivation {
                configured: Some(false),
                requirements: PlatformRequirements::Missing,
            },
        )?;
        assert!(settings.enabled());
        assert_eq!(
            settings.source("enabled"),
            Some(PlatformSettingSource::Environment)
        );
        let Some(home) = settings.home_channel() else {
            return Err("home channel was not hydrated".into());
        };
        assert_eq!(home.chat_id, "chat-9");
        assert_eq!(home.name, "Scheduled");
        assert_eq!(home.thread_id.as_deref(), Some("thread-4"));

        let disabled = resolver.resolve(&saved, &BTreeMap::new(), PlatformActivation::default())?;
        assert!(!disabled.enabled());
        let automatic = PlatformConfigInput::default();
        assert!(
            resolver
                .resolve(
                    &automatic,
                    &BTreeMap::new(),
                    PlatformActivation {
                        configured: Some(true),
                        requirements: PlatformRequirements::Installable,
                    },
                )?
                .enabled()
        );
        assert!(
            !resolver
                .resolve(
                    &automatic,
                    &BTreeMap::new(),
                    PlatformActivation {
                        configured: Some(true),
                        requirements: PlatformRequirements::Missing,
                    },
                )?
                .enabled()
        );
        Ok(())
    }

    #[test]
    fn internal_enable_marker_prevents_automatic_enablement_without_a_typed_field() -> TestResult {
        let resolver = PlatformSettingsResolver::new(sample_spec(Vec::new())?)?;
        let mut saved = PlatformConfigInput::default();
        saved
            .extra
            .insert(INTERNAL_ENABLED_MARKER.to_owned(), json!(true));
        let settings = resolver.resolve(
            &saved,
            &BTreeMap::new(),
            PlatformActivation {
                configured: Some(true),
                requirements: PlatformRequirements::Met,
            },
        )?;
        assert!(!settings.enabled());
        assert_eq!(
            settings.source("enabled"),
            Some(PlatformSettingSource::ExplicitConfig)
        );
        assert!(!settings.extra().contains_key(INTERNAL_ENABLED_MARKER));
        Ok(())
    }

    #[test]
    fn owned_settings_require_the_current_plugin_registration() -> TestResult {
        let spec = sample_spec(vec![PlatformEnvBinding::secret("token", "PLUGIN_TOKEN")])?;
        let entry = PlatformRegistryEntry::plugin("owner", spec)?.with_enabled(false);
        let mut router = router_with(entry)?;
        let environment = map_of(&[("PLUGIN_TOKEN", "credential")]);
        let settings = router.resolve_owned_settings(
            "owner",
            "sample",
            &PlatformConfigInput::default(),
            &environment,
            PlatformActivation::default(),
        )?;
        assert_eq!(settings.token(), Some("credential"));
        assert!(
            router
                .resolve_owned_settings(
                    "other",
                    "sample",
                    &PlatformConfigInput::default(),
                    &environment,
                    PlatformActivation::default(),
                )
                .is_err()
        );
        router.retire("sample")?;
        assert!(
            router
                .resolve_owned_settings(
                    "owner",
                    "sample",
                    &PlatformConfigInput::default(),
                    &environment,
                    PlatformActivation::default(),
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn owned_route_resolves_fresh_settings_only_for_the_current_owner() -> TestResult {
        let spec = sample_spec(vec![PlatformEnvBinding::secret("token", "PLUGIN_TOKEN")])?;
        let entry = PlatformRegistryEntry::plugin("owner", spec)?
            .with_standalone_sender(PlatformStandaloneSender::new(20));
        let router = router_with(entry)?;
        let request = DeliverySendRequest::new("sample", "chat-1", "body");
        let first_environment = map_of(&[("PLUGIN_TOKEN", "first-credential")]);
        let first = router.route_with_owned_settings(
            "owner",
            &request,
            &PlatformConfigInput::default(),
            &first_environment,
            PlatformActivation::default(),
        )?;
        assert_eq!(first.settings().token(), Some("first-credential"));
        assert!(first.settings().enabled());
        let second_environment = map_of(&[("PLUGIN_TOKEN", "second-credential")]);
        let second = router.route_with_owned_settings(
            "owner",
            &request,
            &PlatformConfigInput::default(),
            &second_environment,
            PlatformActivation::default(),
        )?;
        assert_eq!(second.settings().token(), Some("second-credential"));
        assert_eq!(first.settings().token(), Some("first-credential"));
        assert!(
            router
                .route_with_owned_settings(
                    "other",
                    &request,
                    &PlatformConfigInput::default(),
                    &first_environment,
                    PlatformActivation::default(),
                )
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn send_policy_dependencies_and_media_limits_are_enforced() -> TestResult {
        let caption_only =
            StandaloneSendPolicy::default().with_capability(StandaloneSendCapability::Captionable);
        assert!(caption_only.is_err());
        let disabled_only = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::WhileDisabled);
        assert!(disabled_only.is_err());
        let policy = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::Media)?
            .with_capability(StandaloneSendCapability::Captionable)?
            .with_capability(StandaloneSendCapability::AllSends)?
            .with_capability(StandaloneSendCapability::WhileDisabled)?;
        assert!(policy.has(StandaloneSendCapability::Captionable));

        let policy = PluginMediaAttachmentPolicy::allow_all()
            .with_configured_inbound_limit(40)
            .require_announced_size(true);
        let accepted = PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-1")
            .with_announced_bytes(40);
        assert!(policy.validate(&[accepted]).is_ok());
        let oversized = PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-2")
            .with_announced_bytes(41);
        assert!(policy.validate(&[oversized]).is_err());
        let unknown = PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-3");
        assert!(policy.validate(&[unknown]).is_err());
        let unlimited = PluginMediaAttachmentPolicy::allow_all().with_configured_inbound_limit(-1);
        assert_eq!(unlimited.max_inbound_bytes(), 0);
        assert!(
            unlimited
                .validate(&[PluginMediaAttachment::new(
                    PluginMediaKind::Image,
                    "attachment-4"
                )])
                .is_ok()
        );

        let voice =
            PluginMediaAttachment::new(PluginMediaKind::Voice, "note.ogg").for_standalone(false);
        assert!(voice.voice_note);
        let forced = PluginMediaAttachment::new(PluginMediaKind::Voice, "note.ogg")
            .with_voice_note(true)
            .for_standalone(true);
        assert_eq!(forced.kind, PluginMediaKind::Document);
        assert!(!forced.voice_note);
        Ok(())
    }

    #[test]
    fn public_metadata_filters_routing_keys_and_rejects_credentials() -> TestResult {
        let metadata = BTreeMap::from([
            ("thread_id".to_owned(), json!("hidden-thread")),
            ("_private".to_owned(), json!("hidden-private")),
            ("public".to_owned(), json!({"count": 2, "plain": true})),
        ]);
        let request = DeliverySendRequest::new("sample", "chat-1", "body").with_metadata(metadata);
        request.validate()?;
        let public = request.public_metadata();
        assert_eq!(public.len(), 1);
        assert_eq!(
            public.get("public"),
            Some(&json!({"count": 2, "plain": true}))
        );
        let credential = DeliverySendRequest::new("sample", "chat-1", "body").with_metadata(
            BTreeMap::from([("access_token".to_owned(), json!("value"))]),
        );
        assert!(credential.validate().is_err());
        let nested_credential = DeliverySendRequest::new("sample", "chat-1", "body").with_metadata(
            BTreeMap::from([("public".to_owned(), json!({"nested_secret": "value"}))]),
        );
        assert!(nested_credential.validate().is_err());
        Ok(())
    }

    #[test]
    fn built_in_and_plugin_entries_share_fail_closed_routing() -> TestResult {
        let sender = PlatformStandaloneSender::new(20);
        let built_in =
            PlatformRegistryEntry::new("builtin")?.with_standalone_sender(sender.clone());
        let plugin = PlatformRegistryEntry::plugin(
            "owner",
            PlatformPluginConfigSpec::new("sample", "Sample platform", Vec::new())?,
        )?
        .with_standalone_sender(sender);
        let mut router = StandaloneDeliveryRouter::default();
        router.register(built_in.clone())?;
        router.register(plugin)?;
        for platform in ["builtin", "sample"] {
            let request = DeliverySendRequest::new(platform, "chat-1", "body");
            let route = router.route(&request)?;
            assert_eq!(route.transport, StandaloneTransport::StandaloneSender);
            assert_eq!(route.max_message_length, 20);
            assert!(route.settings().enabled());
        }
        assert!(router.register(built_in).is_err());
        assert!(
            router
                .route(&DeliverySendRequest::new("missing", "chat-1", "body"))
                .is_err()
        );
        router.set_enabled("builtin", false)?;
        assert!(
            router
                .route(&DeliverySendRequest::new("builtin", "chat-1", "body"))
                .is_err()
        );
        router.retire("sample")?;
        assert!(
            router
                .route(&DeliverySendRequest::new("sample", "chat-1", "body"))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn disabled_standalone_exception_needs_explicit_policy_and_configuration() -> TestResult {
        let policy = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::AllSends)?
            .with_capability(StandaloneSendCapability::WhileDisabled)?;
        let entry = PlatformRegistryEntry::new("sample")?
            .with_enabled(false)
            .with_configured(true)
            .with_standalone_sender(PlatformStandaloneSender::new(20))
            .with_send_policy(policy.clone());
        let router = router_with(entry)?;
        let request = DeliverySendRequest::new("sample", "chat-1", "body");
        let route = router.route(&request)?;
        assert_eq!(route.transport, StandaloneTransport::StandaloneSender);
        assert!(route.settings().enabled());
        let unconfigured = PlatformRegistryEntry::new("other")?
            .with_enabled(false)
            .with_configured(false)
            .with_standalone_sender(PlatformStandaloneSender::new(20))
            .with_send_policy(policy);
        let other_router = router_with(unconfigured)?;
        assert!(
            other_router
                .route(&DeliverySendRequest::new("other", "chat-1", "body"))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn transport_selection_precedes_splitting_with_distinct_limits() -> TestResult {
        let entry = PlatformRegistryEntry::new("sample")?
            .with_live_sender(PlatformLiveSender::new(3))
            .with_standalone_sender(PlatformStandaloneSender::new(5));
        let live_router = router_with(entry.clone())?;
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdefghijk");
        let live_route = live_router.route(&request)?;
        assert_eq!(live_route.transport, StandaloneTransport::LiveAdapter);
        let live_chunks = bounded_delivery_chunks(&request, &live_route)?;
        assert_eq!(
            live_chunks
                .iter()
                .map(|chunk| chunk.text.as_str())
                .collect::<Vec<_>>(),
            vec!["abc", "def", "ghi", "jk"]
        );
        let policy =
            StandaloneSendPolicy::default().with_capability(StandaloneSendCapability::AllSends)?;
        let standalone_router = router_with(entry.with_send_policy(policy))?;
        let standalone_route = standalone_router.route(&request)?;
        assert_eq!(
            standalone_route.transport,
            StandaloneTransport::StandaloneSender
        );
        let chunks = bounded_delivery_chunks(&request, &standalone_route)?;
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.text.as_str())
                .collect::<Vec<_>>(),
            vec!["abcde", "fghij", "k"]
        );
        Ok(())
    }

    #[test]
    fn media_routes_never_drop_attachments_or_bypass_adapter_policy() -> TestResult {
        let attachment = PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-1");
        let request =
            DeliverySendRequest::new("sample", "chat-1", "caption").with_media(vec![attachment]);
        let denied = PlatformRegistryEntry::new("sample")?
            .with_standalone_sender(PlatformStandaloneSender::new(20));
        assert!(router_with(denied)?.route(&request).is_err());

        let policy = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::MediaViaAdapter)?;
        let requires_live = PlatformRegistryEntry::new("sample")?
            .with_standalone_sender(
                PlatformStandaloneSender::new(20)
                    .with_media_policy(PluginMediaAttachmentPolicy::allow_all()),
            )
            .with_send_policy(policy);
        assert!(router_with(requires_live)?.route(&request).is_err());

        let live = PlatformRegistryEntry::new("sample")?.with_live_sender(
            PlatformLiveSender::new(20).with_media_policy(PluginMediaAttachmentPolicy::allow_all()),
        );
        let route = router_with(live)?.route(&request)?;
        assert_eq!(route.transport, StandaloneTransport::LiveAdapter);
        assert!(route.media_policy.accepts_media());
        let chunks = bounded_delivery_chunks(&request, &route)?;
        assert!(chunks.last().is_some_and(|chunk| chunk.media.len() == 1));
        Ok(())
    }

    #[test]
    fn unicode_chunks_are_bounded_and_concatenate_losslessly() -> TestResult {
        let text = "é🦀ab\n".repeat(12);
        let request = DeliverySendRequest::new("sample", "chat-1", &text);
        let route = standalone_route(&request, 4)?;
        let chunks = bounded_delivery_chunks(&request, &route)?;
        assert!(chunks.len() > 3);
        assert!(chunks.iter().all(|chunk| chunk.text.chars().count() <= 4));
        assert_eq!(
            chunks
                .iter()
                .map(|chunk| chunk.text.as_str())
                .collect::<String>(),
            text
        );
        for (index, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, index);
            assert_eq!(chunk.is_last, index.saturating_add(1) == chunks.len());
        }

        let media_request = DeliverySendRequest::new("sample", "chat-1", "").with_media(vec![
            PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-1"),
        ]);
        let media_route = standalone_route(&media_request, 4)?;
        let media_chunks = bounded_delivery_chunks(&media_request, &media_route)?;
        assert_eq!(media_chunks.len(), 1);
        assert!(media_chunks.first().is_some_and(|chunk| {
            chunk.text.is_empty() && chunk.is_last && chunk.media.len() == 1
        }));
        Ok(())
    }

    #[test]
    fn logical_send_validation_rejects_empty_and_malformed_requests() {
        assert!(
            DeliverySendRequest::new("sample", "chat-1", "")
                .validate()
                .is_err()
        );
        assert!(
            DeliverySendRequest::new("Invalid", "chat-1", "body")
                .validate()
                .is_err()
        );
        assert!(
            DeliverySendRequest::new("sample", "", "body")
                .validate()
                .is_err()
        );
        assert!(
            DeliverySendRequest::new("sample", "chat-1", "body")
                .with_thread("")
                .validate()
                .is_err()
        );
        assert!(
            DeliverySendRequest::new("sample", "chat-1", "body")
                .with_schedule(true, "")
                .validate()
                .is_err()
        );
    }

    #[test]
    fn transport_receives_public_metadata_and_only_first_chunk_mentions() -> TestResult {
        let mut request =
            DeliverySendRequest::new("sample", "chat-1", "abcdef").with_metadata(BTreeMap::from([
                ("public".to_owned(), json!({"value": 3})),
                ("_private".to_owned(), json!("hidden")),
                ("thread_id".to_owned(), json!("metadata-thread")),
            ]));
        request.mentions = vec!["mention-1".to_owned(), "mention-2".to_owned()];
        let route = standalone_route(&request, 2)?;
        let mut hooks = ScriptedHooks::default();
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Complete);
        assert_eq!(hooks.chunks.len(), 3);
        assert_eq!(hooks.metadata_observations.len(), 3);
        for metadata in &hooks.metadata_observations {
            assert_eq!(metadata.len(), 1);
            assert_eq!(metadata.get("public"), Some(&json!({"value": 3})));
            assert!(!metadata.contains_key("_private"));
            assert!(!metadata.contains_key("thread_id"));
        }
        assert_eq!(
            hooks.mention_observations,
            vec![
                vec!["mention-1".to_owned(), "mention-2".to_owned()],
                Vec::new(),
                Vec::new(),
            ]
        );
        Ok(())
    }

    #[test]
    fn zero_transport_limit_keeps_one_globally_bounded_message() -> TestResult {
        let text = "x".repeat(64_001);
        let request = DeliverySendRequest::new("sample", "chat-1", &text);
        let route = standalone_route(&request, 0)?;
        let chunks = bounded_delivery_chunks(&request, &route)?;
        assert_eq!(chunks.len(), 1);
        assert!(chunks.first().is_some_and(|chunk| chunk.text == text));
        Ok(())
    }

    #[test]
    fn delivery_hooks_run_in_order_and_receive_scheduler_facts() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "body")
            .with_thread("thread-1")
            .with_schedule(true, "job-17");
        let route = standalone_route(&request, 20)?;
        let mut hooks = ScriptedHooks::default();
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Complete);
        assert_eq!(
            hooks.events,
            vec![
                TestEvent::Before,
                TestEvent::Progress(DeliveryProgress::Started { total_chunks: 1 }),
                TestEvent::Progress(DeliveryProgress::ChunkStarted { index: 0 }),
                TestEvent::Send(0),
                TestEvent::Progress(DeliveryProgress::ChunkAccepted { index: 0 }),
                TestEvent::After(DeliveryStatus::Complete),
                TestEvent::Progress(DeliveryProgress::Finished {
                    status: DeliveryStatus::Complete,
                }),
            ]
        );
        assert_eq!(
            hooks.schedule_facts,
            vec![(Some(true), Some("job-17".to_owned()))]
        );
        Ok(())
    }

    #[test]
    fn transport_owned_acceptance_is_complete_and_keeps_every_id() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "body");
        let route = standalone_route(&request, 20)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([DeliveryTransportOutcome::accepted(None)
                .with_delivered_ids(&["part-a", "part-b"])
                .transport_owned(true)]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Complete);
        assert!(result.transport_owned);
        assert_eq!(result.delivered_ids, vec!["part-a", "part-b"]);
        assert_eq!(result.sent_chunks, 1);
        assert_eq!(result.failed_chunk_index, None);
        Ok(())
    }

    #[test]
    fn second_chunk_failure_reports_partial_text_ids_and_index() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdefg");
        let route = standalone_route(&request, 3)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(Some("first-id")),
                DeliveryTransportOutcome::failed("second chunk rejected")
                    .with_delivered_ids(&["fragment-id"])
                    .with_delivered_text("de"),
            ]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.sent_chunks, 1);
        assert_eq!(result.total_chunks, 3);
        assert_eq!(result.failed_chunk_index, Some(1));
        assert_eq!(result.delivered_ids, vec!["first-id", "fragment-id"]);
        assert_eq!(result.delivered_text.as_deref(), Some("abcde"));
        assert!(!result.retry_allowed());
        assert_eq!(hooks.chunks.len(), 2);
        Ok(())
    }

    #[test]
    fn progress_interruption_after_acceptance_names_next_unsent_chunk() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdefg");
        let route = standalone_route(&request, 3)?;
        let mut hooks = ScriptedHooks {
            reject_accepted_chunk: Some(0),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.sent_chunks, 1);
        assert_eq!(result.failed_chunk_index, Some(1));
        assert_eq!(result.delivered_text.as_deref(), Some("abc"));
        assert_eq!(hooks.chunks.len(), 1);
        assert!(result.hook_error.is_some());
        Ok(())
    }

    #[test]
    fn visible_fragment_on_first_failure_is_partial_not_plain_failure() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdef");
        let route = standalone_route(&request, 20)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([DeliveryTransportOutcome::failed("write stopped")
                .with_delivered_ids(&["fragment-id"])
                .with_delivered_text("abc")]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.sent_chunks, 0);
        assert_eq!(result.failed_chunk_index, Some(0));
        assert_eq!(result.delivered_text.as_deref(), Some("abc"));
        assert!(!result.never_sent);
        assert!(!result.retry_allowed());
        Ok(())
    }

    #[test]
    fn accepted_id_overflow_returns_uncertain_partial_through_common_hooks() -> TestResult {
        let identifiers: Vec<String> = (0..MAX_DELIVERED_IDS)
            .map(|index| format!("message-{index}"))
            .collect();
        let identifier_refs: Vec<&str> = identifiers.iter().map(String::as_str).collect();
        let request = DeliverySendRequest::new("sample", "chat-1", "abcd");
        let route = standalone_route(&request, 2)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(None).with_delivered_ids(&identifier_refs),
                DeliveryTransportOutcome::accepted(None).with_delivered_ids(&["overflow-id"]),
            ]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert!(result.uncertain);
        assert_eq!(result.sent_chunks, 1);
        assert_eq!(result.failed_chunk_index, Some(1));
        assert_eq!(result.delivered_ids.len(), MAX_DELIVERED_IDS);
        assert_eq!(result.delivered_text.as_deref(), Some("abcd"));
        assert!(
            result
                .error
                .as_deref()
                .is_some_and(|error| error.contains("bound"))
        );
        assert!(
            hooks
                .events
                .iter()
                .any(|event| { matches!(event, TestEvent::After(DeliveryStatus::Partial)) })
        );
        assert!(hooks.events.iter().any(|event| {
            matches!(
                event,
                TestEvent::Progress(DeliveryProgress::Finished {
                    status: DeliveryStatus::Partial,
                })
            )
        }));
        Ok(())
    }

    #[test]
    fn uncertainty_is_partial_and_explicitly_never_blindly_retried() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "body");
        let route = standalone_route(&request, 20)?;
        let mut uncertain_hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::failed("transport timeout").uncertain(true)
            ]),
            ..ScriptedHooks::default()
        };
        let uncertain = run_platform_delivery(&mut uncertain_hooks, &request, &route)?;
        assert_eq!(uncertain.status, DeliveryStatus::Partial);
        assert!(uncertain.uncertain);
        assert!(!uncertain.retry_allowed());

        let mut clean_hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::failed("connection was refused").never_sent(true)
            ]),
            ..ScriptedHooks::default()
        };
        let clean = run_platform_delivery(&mut clean_hooks, &request, &route)?;
        assert_eq!(clean.status, DeliveryStatus::Failed);
        assert_eq!(clean.sent_chunks, 0);
        assert_eq!(clean.delivered_ids, Vec::<String>::new());
        assert!(clean.never_sent);
        assert!(clean.retry_allowed());

        let mut ambiguous_failure_hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::failed("transport timeout").uncertain(false)
            ]),
            ..ScriptedHooks::default()
        };
        let ambiguous_failure =
            run_platform_delivery(&mut ambiguous_failure_hooks, &request, &route)?;
        assert_eq!(ambiguous_failure.status, DeliveryStatus::Failed);
        assert!(!ambiguous_failure.retry_allowed());
        Ok(())
    }

    #[test]
    fn after_send_rejection_cannot_rewrite_transport_accounting() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdef");
        let route = standalone_route(&request, 2)?;
        let mut complete_hooks = ScriptedHooks {
            after_reject: Some("post-processing failed".to_owned()),
            ..ScriptedHooks::default()
        };
        let complete = run_platform_delivery(&mut complete_hooks, &request, &route)?;
        assert_eq!(complete.status, DeliveryStatus::Complete);
        assert_eq!(complete.sent_chunks, 3);
        assert_eq!(complete.failed_chunk_index, None);
        assert!(complete.hook_error.is_some());

        let mut partial_hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(Some("first")),
                DeliveryTransportOutcome::failed("stopped")
                    .with_delivered_ids(&["fragment"])
                    .with_delivered_text("c"),
            ]),
            after_reject: Some("post-processing also failed".to_owned()),
            ..ScriptedHooks::default()
        };
        let partial = run_platform_delivery(&mut partial_hooks, &request, &route)?;
        assert_eq!(partial.status, DeliveryStatus::Partial);
        assert_eq!(partial.sent_chunks, 1);
        assert_eq!(partial.delivered_text.as_deref(), Some("abc"));
        assert!(partial.hook_error.is_some());
        Ok(())
    }

    #[test]
    fn transport_errors_and_debug_output_do_not_leak_credentials() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "private body");
        let mut route = standalone_route(&request, 20)?;
        let settings = PlatformSettingsResolver::new(sample_spec(Vec::new())?)?.resolve(
            &PlatformConfigInput {
                token: Some("credential-value-123".to_owned()),
                ..PlatformConfigInput::default()
            },
            &BTreeMap::new(),
            PlatformActivation::default(),
        )?;
        route.settings = settings.clone();
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([DeliveryTransportOutcome::failed(
                "write failed for credential-value-123",
            )]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        let Some(error) = result.error else {
            return Err("failed delivery lost its error".into());
        };
        assert!(!error.contains("credential-value-123"));
        assert!(!format!("{route:?}").contains("credential-value-123"));
        assert!(!format!("{request:?}").contains("private body"));
        assert!(!format!("{settings:?}").contains("credential-value-123"));

        for credential in ["x", "xy", "xyz"] {
            route.settings = PlatformSettingsResolver::new(sample_spec(Vec::new())?)?.resolve(
                &PlatformConfigInput {
                    token: Some(credential.to_owned()),
                    ..PlatformConfigInput::default()
                },
                &BTreeMap::new(),
                PlatformActivation::default(),
            )?;
            let mut short_hooks = ScriptedHooks {
                outcomes: VecDeque::from([DeliveryTransportOutcome::failed(&format!(
                    "write failed for {credential}"
                ))]),
                ..ScriptedHooks::default()
            };
            let short_result = run_platform_delivery(&mut short_hooks, &request, &route)?;
            assert!(
                !short_result
                    .error
                    .as_deref()
                    .is_some_and(|error| error.contains(credential))
            );
        }
        Ok(())
    }

    #[test]
    fn malformed_receipt_preserves_previously_confirmed_chunks() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdef");
        let route = standalone_route(&request, 3)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(Some("first")),
                DeliveryTransportOutcome::failed("bad receipt")
                    .with_delivered_text("not-the-chunk-prefix"),
            ]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert_eq!(result.sent_chunks, 1);
        assert_eq!(result.failed_chunk_index, Some(1));
        assert_eq!(result.delivered_ids, vec!["first"]);
        assert_eq!(result.delivered_text.as_deref(), Some("abc"));
        assert!(result.error.is_some());
        Ok(())
    }

    #[test]
    fn malformed_accepted_partial_prefix_is_not_reported_complete() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdef");
        let route = standalone_route(&request, 20)?;
        let mut hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(Some("partial")).with_delivered_text("abc")
            ]),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Partial);
        assert!(result.uncertain);
        assert_eq!(result.failed_chunk_index, Some(0));
        Ok(())
    }

    #[test]
    fn one_short_text_and_one_attachment_can_share_a_caption() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "short").with_media(vec![
            PluginMediaAttachment::new(PluginMediaKind::Image, "attachment-1"),
        ]);
        let policy = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::Media)?
            .with_capability(StandaloneSendCapability::Captionable)?;
        let entry = PlatformRegistryEntry::new("sample")?
            .with_standalone_sender(
                PlatformStandaloneSender::new(10)
                    .with_media_policy(PluginMediaAttachmentPolicy::allow_all()),
            )
            .with_send_policy(policy);
        let route = router_with(entry)?.route(&request)?;
        let chunks = bounded_delivery_chunks(&request, &route)?;
        assert_eq!(chunks.len(), 1);
        assert!(
            chunks.first().is_some_and(|chunk| {
                chunk.captioned && chunk.is_last && chunk.media.len() == 1
            })
        );
        Ok(())
    }

    #[test]
    fn attachments_ride_only_final_chunk_without_long_text_caption() -> TestResult {
        let attachment =
            PluginMediaAttachment::new(PluginMediaKind::Voice, "note.ogg").with_voice_note(true);
        let request = DeliverySendRequest {
            force_document: true,
            ..DeliverySendRequest::new("sample", "chat-1", "abcde").with_media(vec![attachment])
        };
        let policy = StandaloneSendPolicy::default()
            .with_capability(StandaloneSendCapability::Media)?
            .with_capability(StandaloneSendCapability::Captionable)?;
        let entry = PlatformRegistryEntry::new("sample")?
            .with_standalone_sender(
                PlatformStandaloneSender::new(2)
                    .with_media_policy(PluginMediaAttachmentPolicy::allow_all()),
            )
            .with_send_policy(policy);
        let route = router_with(entry)?.route(&request)?;
        let chunks = bounded_delivery_chunks(&request, &route)?;
        assert_eq!(chunks.len(), 3);
        assert!(
            chunks
                .iter()
                .take(2)
                .all(|chunk| { chunk.media.is_empty() && !chunk.is_last && !chunk.captioned })
        );
        assert!(chunks.last().is_some_and(|chunk| {
            chunk.is_last
                && !chunk.captioned
                && chunk.media.len() == 1
                && chunk
                    .media
                    .iter()
                    .all(|media| media.kind == PluginMediaKind::Document && !media.voice_note)
        }));
        Ok(())
    }

    #[test]
    fn before_send_rejection_performs_no_transport_work() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "body");
        let route = standalone_route(&request, 20)?;
        let mut hooks = ScriptedHooks {
            before_reject: Some("request refused".to_owned()),
            ..ScriptedHooks::default()
        };
        let result = run_platform_delivery(&mut hooks, &request, &route)?;
        assert_eq!(result.status, DeliveryStatus::Failed);
        assert!(result.never_sent);
        assert_eq!(hooks.chunks, Vec::new());
        assert_eq!(hooks.events, vec![TestEvent::Before]);
        Ok(())
    }

    #[test]
    fn progress_generations_reject_duplicate_stale_and_late_work() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.set_heads_delivered(true);
        let first = TurnProgressUpdate::new(0, Some("message-1"), "first");
        let directive = state.run_turn_progress(&first)?;
        let ProgressDirective::Apply(edit) = directive else {
            return Err("first progress update was not applied".into());
        };
        assert_eq!(edit.revision, 0);
        assert!(edit.is_edit());
        assert_eq!(
            state.run_turn_progress(&first)?,
            ProgressDirective::IgnoreDuplicate
        );
        assert_eq!(
            state.settle_turn_progress(0, &complete_result())?,
            ProgressDirective::Settled
        );
        assert_eq!(
            state.run_turn_progress(&first)?,
            ProgressDirective::IgnoreDuplicate
        );
        let third = TurnProgressUpdate::new(2, Some("message-1"), "third");
        assert!(matches!(
            state.run_turn_progress(&third)?,
            ProgressDirective::Apply(_)
        ));
        let second = TurnProgressUpdate::new(1, Some("message-1"), "second");
        assert_eq!(
            state.run_turn_progress(&second)?,
            ProgressDirective::IgnoreStale
        );
        assert_eq!(
            state.settle_turn_progress(0, &complete_result())?,
            ProgressDirective::IgnoreStale
        );
        Ok(())
    }

    #[test]
    fn unconfirmed_progress_retries_same_message_boundedly() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let update = TurnProgressUpdate::new(1, Some("message-1"), "working");
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        let uncertain = PartialSendResult {
            delivered_ids: Vec::new(),
            ..partial_result(None, true)
        };
        for expected_attempt in 1..MAX_UNCONFIRMED_PROGRESS_EDITS {
            let directive = state.settle_turn_progress(1, &uncertain)?;
            let ProgressDirective::Retry(edit) = directive else {
                return Err("unconfirmed edit was not retried".into());
            };
            assert_eq!(edit.message_id.as_deref(), Some("message-1"));
            assert_eq!(state.unconfirmed_edits(), expected_attempt);
        }
        assert_eq!(
            state.settle_turn_progress(1, &uncertain)?,
            ProgressDirective::RecoveryRequired
        );
        assert!(state.needs_recovery());
        assert_eq!(state.unconfirmed_edits(), MAX_UNCONFIRMED_PROGRESS_EDITS);

        let mut recovered = StreamConsumerDeliveryState::new();
        assert!(matches!(
            recovered.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert!(matches!(
            recovered.settle_turn_progress(1, &uncertain)?,
            ProgressDirective::Retry(_)
        ));
        assert_eq!(
            recovered.settle_turn_progress(1, &complete_result())?,
            ProgressDirective::Settled
        );
        assert_eq!(recovered.unconfirmed_edits(), 0);
        Ok(())
    }

    #[test]
    fn partial_edit_sends_only_the_unseen_tail() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "abcdef");
        update.turn_final = true;
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        let partial = partial_result(Some("abc"), false);
        assert_eq!(
            state.settle_turn_progress(1, &partial)?,
            ProgressDirective::SendFallback {
                text: "def".to_owned()
            }
        );
        assert_eq!(state.visible_text(), "abc");
        Ok(())
    }

    #[test]
    fn partial_edit_blocks_cosmetic_cursor_completion() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.set_heads_delivered(true);
        state.record_stream_send("answer|", &complete_result())?;
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "answer");
        update.turn_final = true;
        update.final_edit = true;
        update.cursor = Some("|".to_owned());
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        let partial = partial_result(Some("ans"), false);
        assert_eq!(
            state.settle_turn_progress(1, &partial)?,
            ProgressDirective::SendFallback {
                text: "wer".to_owned()
            }
        );
        assert!(!state.final_response_sent());

        let mut cosmetic = StreamConsumerDeliveryState::new();
        cosmetic.set_heads_delivered(true);
        cosmetic.record_stream_send("answer|", &complete_result())?;
        assert!(matches!(
            cosmetic.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert_eq!(
            cosmetic.settle_turn_progress(1, &failed_result(false))?,
            ProgressDirective::Settled
        );
        assert!(cosmetic.final_response_sent());
        Ok(())
    }

    #[test]
    fn explicit_uncertainty_false_overrides_timeout_error_wording() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "abcdef");
        update.turn_final = true;
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert_eq!(
            state.settle_turn_progress(1, &failed_result(false))?,
            ProgressDirective::SendFallback {
                text: "abcdef".to_owned()
            }
        );

        let mut uncertain_state = StreamConsumerDeliveryState::new();
        update.final_edit = true;
        assert!(matches!(
            uncertain_state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert_eq!(
            uncertain_state.settle_turn_progress(1, &failed_result(true))?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(uncertain_state.visible_text(), "abcdef");
        assert!(uncertain_state.needs_recovery());
        Ok(())
    }

    #[test]
    fn final_ambiguous_edit_never_posts_a_duplicate_tail() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "complete answer");
        update.turn_final = true;
        update.final_edit = true;
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert_eq!(
            state.settle_turn_progress(1, &failed_result(true))?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(
            state.stream_consumer_final("complete answer"),
            ProgressDirective::RecoveryRequired
        );
        assert!(!matches!(
            state.stream_consumer_final("complete answer"),
            ProgressDirective::SendFallback { .. }
        ));
        Ok(())
    }

    #[test]
    fn uncertain_first_stream_send_holds_for_recovery() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.record_stream_send("answer", &partial_result(None, true))?;
        assert_eq!(
            state.stream_consumer_final("answer"),
            ProgressDirective::RecoveryRequired
        );
        assert!(!state.final_response_sent());
        Ok(())
    }

    #[test]
    fn fallback_partial_result_appends_to_the_previously_visible_head() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.set_heads_delivered(true);
        state.record_stream_send("abcdef", &partial_result(Some("abc"), false))?;
        assert_eq!(
            state.stream_consumer_final("abcdef"),
            ProgressDirective::SendFallback {
                text: "def".to_owned()
            }
        );
        let fallback_partial = partial_result(Some("de"), false);
        assert_eq!(
            state.record_fallback_send("abcdef", &fallback_partial)?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(state.visible_text(), "abcde");

        let mut completed = StreamConsumerDeliveryState::new();
        completed.set_heads_delivered(true);
        completed.record_stream_send("abcdef", &partial_result(Some("abc"), false))?;
        assert!(matches!(
            completed.stream_consumer_final("abcdef"),
            ProgressDirective::SendFallback { .. }
        ));
        assert_eq!(
            completed.record_fallback_send("abcdef", &complete_result())?,
            ProgressDirective::Settled
        );
        assert_eq!(completed.visible_text(), "abcdef");
        assert!(completed.final_response_sent());
        assert_eq!(
            completed.stream_consumer_final("abcdef"),
            ProgressDirective::IgnoreDuplicate
        );
        Ok(())
    }

    #[test]
    fn stream_completion_requires_heads_and_never_duplicates_a_visible_answer() -> TestResult {
        let request_text = "answer";
        let mut missing_heads = StreamConsumerDeliveryState::new();
        missing_heads.record_stream_send(request_text, &complete_result())?;
        assert_eq!(
            missing_heads.stream_consumer_final(request_text),
            ProgressDirective::RecoveryRequired
        );
        assert!(!missing_heads.final_response_sent());

        let mut complete = StreamConsumerDeliveryState::new();
        complete.set_heads_delivered(true);
        complete.record_stream_send(request_text, &complete_result())?;
        assert_eq!(
            complete.stream_consumer_final(request_text),
            ProgressDirective::Settled
        );
        assert!(complete.final_response_sent());
        assert_eq!(
            complete.stream_consumer_final(request_text),
            ProgressDirective::IgnoreDuplicate
        );
        Ok(())
    }

    #[test]
    fn recovery_after_bounded_edit_never_emits_a_speculative_tail() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.record_stream_send("old ", &complete_result())?;
        let update = TurnProgressUpdate::new(1, Some("message-1"), "old answer");
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        let uncertain = PartialSendResult {
            delivered_ids: Vec::new(),
            ..partial_result(None, true)
        };
        for _ in 1..MAX_UNCONFIRMED_PROGRESS_EDITS {
            assert!(matches!(
                state.settle_turn_progress(1, &uncertain)?,
                ProgressDirective::Retry(_)
            ));
        }
        assert_eq!(
            state.settle_turn_progress(1, &uncertain)?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(
            state.stream_consumer_final("old answer"),
            ProgressDirective::RecoveryRequired
        );
        Ok(())
    }

    #[test]
    fn accepted_but_uncertain_final_edit_is_not_reported_fully_sent() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        state.set_heads_delivered(true);
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "answer");
        update.turn_final = true;
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        let accepted = PartialSendResult {
            uncertain: true,
            ..complete_result()
        };
        assert_eq!(
            state.settle_turn_progress(1, &accepted)?,
            ProgressDirective::RecoveryRequired
        );
        assert!(state.needs_recovery());
        assert!(!state.final_response_sent());
        Ok(())
    }

    #[test]
    fn failed_ids_without_prefix_are_explicitly_uncertain() -> TestResult {
        let request = DeliverySendRequest::new("sample", "chat-1", "abcdef");
        let route = standalone_route(&request, 20)?;
        let mut first_hooks = ScriptedHooks {
            outcomes: VecDeque::from([DeliveryTransportOutcome::failed(
                "accepted part is unknown",
            )
            .with_delivered_ids(&["fragment-id"])]),
            ..ScriptedHooks::default()
        };
        let first = run_platform_delivery(&mut first_hooks, &request, &route)?;
        assert_eq!(first.status, DeliveryStatus::Partial);
        assert!(first.uncertain);
        assert!(!first.retry_allowed());

        let later_route = standalone_route(&request, 3)?;
        let mut later_hooks = ScriptedHooks {
            outcomes: VecDeque::from([
                DeliveryTransportOutcome::accepted(Some("first")),
                DeliveryTransportOutcome::failed("accepted part is unknown")
                    .with_delivered_ids(&["fragment-id"]),
            ]),
            ..ScriptedHooks::default()
        };
        let later = run_platform_delivery(&mut later_hooks, &request, &later_route)?;
        assert_eq!(later.status, DeliveryStatus::Partial);
        assert!(later.uncertain);
        assert_eq!(later.delivered_text.as_deref(), Some("abc"));
        Ok(())
    }

    #[test]
    fn full_delivered_prefix_never_causes_a_duplicate_fallback() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let delivered = partial_result(Some("answer"), false);
        state.record_stream_send("answer", &delivered)?;
        assert_eq!(state.visible_text(), "answer");
        assert!(state.needs_recovery());
        assert_eq!(
            state.stream_consumer_final("answer"),
            ProgressDirective::RecoveryRequired
        );

        let mut edit_state = StreamConsumerDeliveryState::new();
        let mut update = TurnProgressUpdate::new(1, Some("message-1"), "answer");
        update.turn_final = true;
        assert!(matches!(
            edit_state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        assert_eq!(
            edit_state.settle_turn_progress(1, &delivered)?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(edit_state.visible_text(), "answer");
        Ok(())
    }

    #[test]
    fn ambiguous_fresh_send_is_never_retried_or_assumed_visible() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let mut update = TurnProgressUpdate::new(1, None, "answer");
        update.turn_final = true;
        update.final_edit = true;
        let directive = state.run_turn_progress(&update)?;
        let ProgressDirective::Apply(operation) = directive else {
            return Err("fresh send was not applied".into());
        };
        assert!(!operation.is_edit());
        let ambiguous = PartialSendResult {
            delivered_ids: Vec::new(),
            ..partial_result(None, true)
        };
        assert_eq!(
            state.settle_turn_progress(1, &ambiguous)?,
            ProgressDirective::RecoveryRequired
        );
        assert_ne!(state.visible_text(), "answer");
        assert!(state.needs_recovery());
        Ok(())
    }

    #[test]
    fn ambiguous_edit_with_delivery_evidence_does_not_use_edit_retry() -> TestResult {
        for result in [
            partial_result(None, true),
            partial_result(Some("working"), true),
        ] {
            let mut state = StreamConsumerDeliveryState::new();
            let update = TurnProgressUpdate::new(1, Some("message-1"), "working now");
            assert!(matches!(
                state.run_turn_progress(&update)?,
                ProgressDirective::Apply(_)
            ));
            let directive = state.settle_turn_progress(1, &result)?;
            assert!(!matches!(directive, ProgressDirective::Retry(_)));
        }
        Ok(())
    }

    #[test]
    fn confirmed_no_write_failure_has_a_separate_bounded_retry_path() -> TestResult {
        let safe_failure = PartialSendResult {
            status: DeliveryStatus::Failed,
            failed_chunk_index: Some(0),
            total_chunks: 1,
            error: Some("nothing was written".to_owned()),
            never_sent: true,
            ..PartialSendResult::default()
        };
        let mut state = StreamConsumerDeliveryState::new();
        let update = TurnProgressUpdate::new(1, None, "answer");
        assert!(matches!(
            state.run_turn_progress(&update)?,
            ProgressDirective::Apply(_)
        ));
        for _ in 1..MAX_UNCONFIRMED_PROGRESS_EDITS {
            let directive = state.settle_turn_progress(1, &safe_failure)?;
            let ProgressDirective::Retry(operation) = directive else {
                return Err("safe no-write operation was not retried".into());
            };
            assert!(!operation.is_edit());
        }
        assert_eq!(
            state.settle_turn_progress(1, &safe_failure)?,
            ProgressDirective::RecoveryRequired
        );
        assert_eq!(state.unconfirmed_edits(), 0);
        Ok(())
    }

    #[test]
    fn fresh_send_id_and_deferred_update_flow_into_the_next_edit() -> TestResult {
        let mut state = StreamConsumerDeliveryState::new();
        let first = TurnProgressUpdate::new(1, None, "first");
        let ProgressDirective::Apply(initial) = state.run_turn_progress(&first)? else {
            return Err("initial send was not applied".into());
        };
        assert!(!initial.is_edit());
        let second = TurnProgressUpdate::new(2, None, "second");
        assert_eq!(
            state.run_turn_progress(&second)?,
            ProgressDirective::Deferred
        );
        let directive = state.settle_turn_progress(1, &complete_result())?;
        let ProgressDirective::Apply(next) = directive else {
            return Err("deferred update was not released".into());
        };
        assert_eq!(next.revision, 2);
        assert!(next.is_edit());
        assert_eq!(next.message_id.as_deref(), Some("message-0"));

        let malformed_stale = PartialSendResult {
            status: DeliveryStatus::Complete,
            total_chunks: 2,
            sent_chunks: 1,
            ..PartialSendResult::default()
        };
        assert_eq!(
            state.settle_turn_progress(1, &malformed_stale)?,
            ProgressDirective::IgnoreStale
        );
        assert_eq!(
            state.run_turn_progress(&second)?,
            ProgressDirective::IgnoreDuplicate
        );
        Ok(())
    }

    #[test]
    fn stream_state_rejects_inconsistent_accounting_fail_closed() {
        let invalid_partial = PartialSendResult {
            status: DeliveryStatus::Partial,
            failed_chunk_index: Some(0),
            ..PartialSendResult::default()
        };
        let mut state = StreamConsumerDeliveryState::new();
        assert!(state.record_stream_send("body", &invalid_partial).is_err());
        let invalid_complete = PartialSendResult {
            status: DeliveryStatus::Complete,
            total_chunks: 2,
            sent_chunks: 1,
            ..PartialSendResult::default()
        };
        assert!(state.record_stream_send("body", &invalid_complete).is_err());
        let invalid_later_failure = PartialSendResult {
            status: DeliveryStatus::Failed,
            total_chunks: 3,
            sent_chunks: 0,
            failed_chunk_index: Some(2),
            never_sent: true,
            ..PartialSendResult::default()
        };
        assert!(
            state
                .record_stream_send("body", &invalid_later_failure)
                .is_err()
        );
    }
}
