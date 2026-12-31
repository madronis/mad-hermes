//! Typed configuration interpolation, generated settings rows, compression
//! display, compact token formatting, Reflection Beam replay, actionable
//! truncation copy, and safe Claude Code Keychain decoding.
//!
//! These helpers are the pure-Rust Wave 17A parity API, ready for direct wiring
//! in configuration, CLI, provider, and authentication callers.
//!
//! Whole-value `${VAR}` references are resolved with the declared setting type.
//! In particular, an optional setting keeps the explicit string `"none"` rather
//! than turning it into a null value that a reader could mistake for "unset".

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::fmt::Write as _;

use serde_json::{Number, Value};
use url::Url;

/// Explicit unlimited marker for an optional numeric setting.
pub const EXPLICIT_NO_LIMIT: &str = "none";

/// Runtime settings accepted in addition to the upstream default-key registry.
pub const CORE_RUNTIME_KEYS: &[&str] = &[
    "agent.reasoning_effort",
    "display.busy_ack_enabled",
    "display.busy_text_mode",
    "terminal.docker_orphan_reaper",
    "terminal.docker_persist_across_processes",
    "terminal.lifetime_seconds",
    "terminal.sandbox_dir",
    "terminal.ssh_host",
    "terminal.ssh_key",
    "terminal.ssh_port",
    "terminal.ssh_user",
];

/// Model-section fields that cannot be discovered by walking a string default.
pub const MODEL_FIELDS: &[&str] = &[
    "aliases",
    "api_key",
    "api_mode",
    "auth_mode",
    "base_url",
    "codex_bin",
    "context_length",
    "default",
    "default_headers",
    "entra",
    "extra_headers",
    "key_env",
    "lmstudio_load_mode",
    "ollama_num_ctx",
    "openai_runtime",
    "persist_switch_by_default",
    "provider",
    "reasoning_efforts",
    "streaming",
    "supports_vision",
    "switch_context_confirm_tokens",
];

/// Declared type of one setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettingType {
    /// Boolean setting, including environment values `1` and `0`.
    Boolean,
    /// Signed integer setting.
    Integer,
    /// Floating-point setting.
    Float,
    /// Verbatim string setting.
    String,
    /// Optional integer setting whose explicit `"none"` means no limit.
    OptionalInteger,
    /// YAML or JSON list setting.
    StringList,
    /// Structured setting that accepts YAML or JSON through `config set`.
    Json,
    /// Runtime-only setting with no declared scalar default.
    Any,
}

impl SettingType {
    fn parse(self, text: &str) -> Result<Value, ()> {
        let trimmed = text.trim();
        if let Some(null) = null_word_value(trimmed, self) {
            return Ok(null);
        }
        match self {
            Self::Boolean => parse_bool(trimmed).map(Value::Bool).ok_or(()),
            Self::Integer => trimmed.parse::<i64>().map(Value::from).map_err(|_| ()),
            Self::Float => parse_float(trimmed).ok_or(()),
            Self::OptionalInteger => Self::Integer.parse(trimmed),
            Self::String | Self::StringList | Self::Json | Self::Any => Err(()),
        }
    }
}

fn null_word_value(text: &str, kind: SettingType) -> Option<Value> {
    if !matches!(text.to_ascii_lowercase().as_str(), "none" | "null" | "~") {
        return None;
    }
    Some(if kind == SettingType::OptionalInteger {
        Value::String(EXPLICIT_NO_LIMIT.to_owned())
    } else {
        Value::Null
    })
}

#[derive(Debug, Clone)]
struct SettingDefinition {
    kind: SettingType,
    default: Option<Value>,
    explanation: String,
}

/// Settings accepted by `config set` and emitted by the reference generator.
#[derive(Debug, Clone, Default)]
pub struct SettingsSchema {
    definitions: BTreeMap<String, SettingDefinition>,
}

impl SettingsSchema {
    /// Construct an empty schema.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Define a setting. `None` means no shipped default; `Some(Value::Null)`
    /// means a shipped unset value.
    pub fn define(&mut self, key: impl Into<String>, kind: SettingType, default: Option<Value>) {
        self.definitions.insert(
            key.into(),
            SettingDefinition {
                kind,
                default,
                explanation: String::new(),
            },
        );
    }

    /// Attach explanatory Markdown to a generated settings row.
    pub fn explain(&mut self, key: &str, explanation: impl Into<String>) {
        if let Some(definition) = self.definitions.get_mut(key) {
            definition.explanation = explanation.into();
        }
    }

    /// Whether `config set` recognizes this key.
    #[must_use]
    pub fn accepts(&self, key: &str) -> bool {
        self.definitions.contains_key(key)
            || key == "model"
            || CORE_RUNTIME_KEYS.contains(&key)
            || hermes_core::config::UPSTREAM_CONFIG_KEYS
                .binary_search(&key)
                .is_ok()
    }

    /// Every accepted key in deterministic order.
    #[must_use]
    pub fn keys(&self) -> Vec<&str> {
        let mut keys = self
            .definitions
            .keys()
            .map(String::as_str)
            .chain(std::iter::once("model"))
            .chain(CORE_RUNTIME_KEYS.iter().copied())
            .chain(hermes_core::config::UPSTREAM_CONFIG_KEYS.iter().copied())
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        keys
    }

    /// Return the keys among `listed` that `config set` would reject.
    #[must_use]
    pub fn unrecognized<'a>(&self, listed: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        listed
            .into_iter()
            .filter(|key| !self.accepts(key))
            .map(str::to_owned)
            .collect()
    }

    /// Return a schema containing the ported defaults, model fields, and
    /// runtime-only settings covered by this module.
    #[must_use]
    pub fn ported() -> Self {
        let mut schema = Self::new();
        define_ported_defaults(&mut schema);
        define_runtime_only_settings(&mut schema);
        for field in MODEL_FIELDS {
            schema.define(format!("model.{field}"), model_field_type(field), None);
        }
        schema
    }
}

fn define_ported_defaults(schema: &mut SettingsSchema) {
    let defaults = [
        (
            "checkpoints.enabled",
            SettingType::Boolean,
            Value::Bool(false),
        ),
        (
            "checkpoints.max_snapshots",
            SettingType::Integer,
            Value::from(20),
        ),
        (
            "compression.threshold",
            SettingType::Float,
            Value::from(0.75),
        ),
        (
            "approvals.deny",
            SettingType::StringList,
            Value::Array(Vec::new()),
        ),
        (
            "approvals.mode",
            SettingType::String,
            Value::String("auto".to_owned()),
        ),
        ("agent.max_turns", SettingType::OptionalInteger, Value::Null),
        (
            "agent.codex_websocket",
            SettingType::Boolean,
            Value::Bool(true),
        ),
        (
            "session_search.allow_cross_profile",
            SettingType::Boolean,
            Value::Bool(true),
        ),
    ];
    for (key, kind, default) in defaults {
        schema.define(key, kind, Some(default));
    }
}

fn define_runtime_only_settings(schema: &mut SettingsSchema) {
    let runtime = [
        ("agent.reasoning_effort", SettingType::String),
        ("display.busy_ack_enabled", SettingType::Boolean),
        ("display.busy_text_mode", SettingType::String),
        ("terminal.docker_orphan_reaper", SettingType::Boolean),
        (
            "terminal.docker_persist_across_processes",
            SettingType::Boolean,
        ),
        ("terminal.lifetime_seconds", SettingType::OptionalInteger),
        ("terminal.sandbox_dir", SettingType::String),
        ("terminal.ssh_host", SettingType::String),
        ("terminal.ssh_key", SettingType::String),
        ("terminal.ssh_port", SettingType::Integer),
        ("terminal.ssh_user", SettingType::String),
    ];
    for (key, kind) in runtime {
        schema.define(key, kind, None);
    }
}

fn model_field_type(field: &str) -> SettingType {
    match field {
        "context_length" | "ollama_num_ctx" | "switch_context_confirm_tokens" => {
            SettingType::Integer
        }
        "persist_switch_by_default" | "streaming" | "supports_vision" => SettingType::Boolean,
        "reasoning_efforts" => SettingType::StringList,
        "aliases" | "default_headers" | "entra" | "extra_headers" => SettingType::Json,
        _ => SettingType::Any,
    }
}

fn parse_bool(text: &str) -> Option<bool> {
    let unquoted = text
        .strip_prefix(['\'', '"'])
        .and_then(|value| value.strip_suffix(text.chars().next()?))
        .unwrap_or(text);
    match unquoted.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Some(true),
        "false" | "no" | "off" | "0" => Some(false),
        _ => None,
    }
}

#[derive(Debug, PartialEq, Eq)]
struct DecimalParts {
    negative: bool,
    digits: String,
    exponent: i64,
}

fn normalized_decimal_parts(text: &str) -> Option<DecimalParts> {
    let (negative, unsigned) = text
        .strip_prefix('-')
        .map_or((false, text), |unsigned| (true, unsigned));
    let unsigned = unsigned.strip_prefix('+').unwrap_or(unsigned);
    let mut exponent_parts = unsigned.split(['e', 'E']);
    let mantissa = exponent_parts.next()?;
    let explicit_exponent = exponent_parts
        .next()
        .map(str::parse::<i64>)
        .transpose()
        .ok()?
        .unwrap_or(0);
    if exponent_parts.next().is_some() {
        return None;
    }
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if fraction.contains('.')
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|byte| byte.is_ascii_digit())
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .any(|byte| byte.is_ascii_digit())
    {
        return None;
    }

    let mut combined = String::with_capacity(whole.len() + fraction.len());
    combined.push_str(whole);
    combined.push_str(fraction);
    let mut exponent = explicit_exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
    let mut digits = combined.trim_start_matches('0').to_owned();
    if digits.is_empty() {
        return Some(DecimalParts {
            negative: false,
            digits: "0".to_owned(),
            exponent: 0,
        });
    }
    let without_trailing_zeroes = digits.trim_end_matches('0').len();
    let trailing_zeroes = digits.len() - without_trailing_zeroes;
    digits.truncate(without_trailing_zeroes);
    exponent = exponent.checked_add(i64::try_from(trailing_zeroes).ok()?)?;
    Some(DecimalParts {
        negative,
        digits,
        exponent,
    })
}

fn parse_float(text: &str) -> Option<Value> {
    let value = text.parse::<f64>().ok()?;
    let number = Number::from_f64(value)?;
    let round_trips = normalized_decimal_parts(text)
        .is_some_and(|source| Some(source) == normalized_decimal_parts(&value.to_string()));
    round_trips.then_some(Value::Number(number))
}

fn parse_yaml_value(text: &str) -> Result<Value, serde_yaml_ng::Error> {
    serde_yaml_ng::from_str(text)
}

fn looks_structured(text: &str) -> bool {
    if !text.contains('\n') {
        return false;
    }
    let trimmed = text.trim_start();
    trimmed.starts_with(['[', '{'])
        || text.lines().any(|line| {
            let item = line.trim();
            if item == "-" || item.starts_with("- ") {
                return true;
            }
            let Some((head, tail)) = item.split_once(':') else {
                return false;
            };
            !head.is_empty()
                && !head.starts_with('#')
                && !head.chars().any(char::is_whitespace)
                && (!tail.is_empty() || !item.ends_with(" :"))
        })
}

/// A rejected `config set` operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigSetError {
    /// The key is not in the settings schema.
    UnknownSetting(String),
    /// A list or mapping literal could not be decoded.
    MalformedStructuredValue(String),
}

impl fmt::Display for ConfigSetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSetting(key) => write!(formatter, "not a recognized config key: {key}"),
            Self::MalformedStructuredValue(key) => {
                write!(formatter, "invalid list or mapping for {key}")
            }
        }
    }
}

impl Error for ConfigSetError {}

/// Parse one `config set` value using the setting's declared type.
///
/// # Errors
///
/// Returns an error for an unknown key or malformed structured literal.
pub fn config_set_value(
    schema: &SettingsSchema,
    key: &str,
    text: &str,
) -> Result<Value, ConfigSetError> {
    if !schema.accepts(key) {
        return Err(ConfigSetError::UnknownSetting(key.to_owned()));
    }
    let kind = schema
        .definitions
        .get(key)
        .map_or(SettingType::Any, |definition| definition.kind);
    if let Some(null) = null_word_value(text.trim(), kind) {
        return Ok(null);
    }
    match kind {
        SettingType::String | SettingType::Any => Ok(Value::String(text.to_owned())),
        SettingType::StringList | SettingType::Json => parse_config_structure(key, text, kind),
        kind => Ok(kind
            .parse(text)
            .unwrap_or_else(|()| Value::String(text.to_owned()))),
    }
}

fn parse_config_structure(
    key: &str,
    text: &str,
    kind: SettingType,
) -> Result<Value, ConfigSetError> {
    match parse_yaml_value(text) {
        Ok(value @ Value::Array(_)) if kind == SettingType::StringList => Ok(value),
        Ok(value @ (Value::Array(_) | Value::Object(_))) if kind == SettingType::Json => Ok(value),
        Err(_) if looks_structured(text) => {
            Err(ConfigSetError::MalformedStructuredValue(key.to_owned()))
        }
        _ => Ok(Value::String(text.to_owned())),
    }
}

/// Return the variable name when `text` is exactly one `${VAR}` or `${env:VAR}`.
#[must_use]
pub fn whole_env_ref(text: &str) -> Option<&str> {
    let inner = text.strip_prefix("${")?.strip_suffix('}')?.trim();
    let name = inner.strip_prefix("env:").unwrap_or(inner).trim();
    (!name.is_empty() && !name.contains(['$', '{', '}'])).then_some(name)
}

/// Expand environment references without recursively expanding values.
#[must_use]
pub fn expand_env_vars(text: &str, environment: &BTreeMap<String, String>) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        let Some(end) = after_start.find('}') else {
            output.push_str(&rest[start..]);
            return output;
        };
        let name = after_start[..end].trim();
        let lookup = name.strip_prefix("env:").unwrap_or(name).trim();
        let whole_end = start + 2 + end + 1;
        if lookup.is_empty() {
            output.push_str(&rest[start..whole_end]);
        } else if let Some(value) = environment.get(lookup) {
            output.push_str(value);
        } else {
            output.push_str(&rest[start..whole_end]);
        }
        rest = &after_start[end + 1..];
    }
    output.push_str(rest);
    output
}

fn coerce_environment_value(text: &str, kind: SettingType) -> Value {
    if let Some(null) = null_word_value(text.trim(), kind) {
        return null;
    }
    match kind {
        SettingType::StringList => match parse_yaml_value(text) {
            Ok(value @ Value::Array(_)) => value,
            Ok(_) | Err(_) => Value::String(text.to_owned()),
        },
        SettingType::String | SettingType::Json | SettingType::Any => {
            Value::String(text.to_owned())
        }
        kind => kind
            .parse(text)
            .unwrap_or_else(|()| Value::String(text.to_owned())),
    }
}

/// Expand every reference in one configuration tree and type resolved
/// whole-value references using `schema`.
#[must_use]
pub fn expand_config_refs(
    config: &Value,
    schema: &SettingsSchema,
    environment: &BTreeMap<String, String>,
) -> Value {
    expand_config_node(config, &mut Vec::new(), schema, environment)
}

fn expand_config_node(
    node: &Value,
    path: &mut Vec<String>,
    schema: &SettingsSchema,
    environment: &BTreeMap<String, String>,
) -> Value {
    match node {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| {
                    path.push(key.clone());
                    let expanded = expand_config_node(value, path, schema, environment);
                    path.pop();
                    (key.clone(), expanded)
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| expand_array_node(item, environment))
                .collect(),
        ),
        Value::String(template) => {
            let expanded = expand_env_vars(template, environment);
            let kind = schema
                .definitions
                .get(&spell_setting_key(path))
                .filter(|definition| definition.default.is_some())
                .map(|definition| definition.kind);
            match (
                whole_env_ref(template),
                environment.get(whole_env_ref(template).unwrap_or("")),
                kind,
            ) {
                (Some(_), Some(_), Some(kind)) => coerce_environment_value(&expanded, kind),
                _ => Value::String(expanded),
            }
        }
        scalar => scalar.clone(),
    }
}

fn expand_array_node(node: &Value, environment: &BTreeMap<String, String>) -> Value {
    match node {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(key, value)| (key.clone(), expand_array_node(value, environment)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| expand_array_node(item, environment))
                .collect(),
        ),
        Value::String(template) => Value::String(expand_env_vars(template, environment)),
        scalar => scalar.clone(),
    }
}

/// Whether a typed value still corresponds to its original whole-value
/// reference, allowing persistence to retain the reference instead of its value.
#[must_use]
pub fn typed_ref_unchanged(
    current: &Value,
    raw: &str,
    loaded: Option<&Value>,
    kind: SettingType,
    environment: &BTreeMap<String, String>,
) -> bool {
    if current.is_string() {
        return false;
    }
    let Some(name) = whole_env_ref(raw) else {
        return false;
    };
    let now = environment
        .get(name)
        .map(|value| coerce_environment_value(value, kind));
    let loaded_matches = loaded.is_some_and(|previous| previous == current);
    now.as_ref() == Some(current) || loaded_matches
}

/// Spell a setting path as accepted by `config set`, escaping literal dots.
#[must_use]
pub fn spell_setting_key<S: AsRef<str>>(parts: &[S]) -> String {
    parts
        .iter()
        .map(|part| part.as_ref().replace('.', "\\."))
        .collect::<Vec<_>>()
        .join(".")
}

/// Escape a config path for percent-formatted command help.
#[must_use]
pub fn help_safe_config_path(hermes_home: &str) -> String {
    format!("{hermes_home}/config.yaml").replace('%', "%%")
}

/// How an environment variable interacts with `config.yaml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvironmentPrecedence {
    /// Used when the config file does not supply a value.
    Fallback,
    /// Always overrides the config file.
    Wins,
    /// Can enable but cannot disable the setting.
    CanOnlyEnable,
    /// Wins for terminal-command execution.
    WinsInTerminalCommands,
    /// A reloaded `.env` wins after the gateway's first message.
    ReloadedAfterFirstMessage,
    /// Applies unless the config names a real working directory.
    UnlessRealWorkingDirectory,
    /// Wins outside gateway execution.
    WinsOutsideGateway,
    /// Wins except when the gateway serves the active profile.
    WinsExceptServedProfile,
}

impl EnvironmentPrecedence {
    fn rendered(self) -> Option<&'static str> {
        match self {
            Self::Fallback => None,
            Self::Wins => Some("wins"),
            Self::CanOnlyEnable => Some("can only turn it on"),
            Self::WinsInTerminalCommands => Some("wins in terminal commands"),
            Self::ReloadedAfterFirstMessage => Some(
                "a value in `.env` wins again after the gateway's first message, unless it serves several profiles",
            ),
            Self::UnlessRealWorkingDirectory => {
                Some("used unless `config.yaml` names a real folder")
            }
            Self::WinsOutsideGateway => Some("wins outside the gateway"),
            Self::WinsExceptServedProfile => {
                Some("wins, except in a profile the gateway also serves")
            }
        }
    }
}

/// One environment-variable row in the settings reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvironmentOverride<'a> {
    /// Setting key.
    pub setting: &'a str,
    /// Environment variable.
    pub variable: &'a str,
    /// Override behavior.
    pub precedence: EnvironmentPrecedence,
}

/// One launch-flag row in the settings reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlagOverride<'a> {
    /// Command-line flag.
    pub flag: &'a str,
    /// Setting key.
    pub setting: &'a str,
}

fn markdown_code(text: &str) -> String {
    let fence = if text.contains('`') { "``" } else { "`" };
    let padding = if fence == "``" { " " } else { "" };
    format!(
        "{fence}{padding}{}{padding}{fence}",
        text.replace('|', "\\|")
    )
}

fn rendered_default(default: Option<&Value>) -> String {
    match default {
        None => "no default".to_owned(),
        Some(Value::Null) => "unset".to_owned(),
        Some(Value::String(text)) if text.is_empty() => "empty".to_owned(),
        Some(Value::Array(items)) if items.is_empty() => "empty".to_owned(),
        Some(Value::Object(items)) if items.is_empty() => "empty".to_owned(),
        Some(value) => markdown_code(&match serde_json::to_string(value) {
            Ok(text) => text,
            Err(_) => "null".to_owned(),
        }),
    }
}

fn environment_cell(setting: &str, overrides: &[EnvironmentOverride<'_>]) -> String {
    overrides
        .iter()
        .filter(|item| item.setting == setting)
        .map(|item| {
            let mut text = markdown_code(item.variable);
            if let Some(note) = item.precedence.rendered() {
                let _ = write!(&mut text, " **({note})**");
            }
            text
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn flags_cell(setting: &str, overrides: &[FlagOverride<'_>]) -> String {
    overrides
        .iter()
        .filter(|item| item.setting == setting)
        .map(|item| markdown_code(item.flag))
        .collect::<Vec<_>>()
        .join(", ")
}

fn settings_row(
    key: &str,
    definition: &SettingDefinition,
    environment: &[EnvironmentOverride<'_>],
    flags: &[FlagOverride<'_>],
) -> String {
    format!(
        "| {} | {} | {} | {} | {} |",
        markdown_code(key),
        rendered_default(definition.default.as_ref()),
        environment_cell(key, environment),
        flags_cell(key, flags),
        definition.explanation
    )
}

/// Generate one Markdown reference containing every accepted setting.
#[must_use]
pub fn render_settings_reference(
    schema: &SettingsSchema,
    environment: &[EnvironmentOverride<'_>],
    flags: &[FlagOverride<'_>],
) -> String {
    let keys = schema.keys();
    let defaulted = schema
        .definitions
        .iter()
        .filter(|(_, definition)| definition.default.is_some())
        .count();
    let without_default = keys.len().saturating_sub(defaulted);
    let mut output = format!(
        "# All Settings\n\n{defaulted} settings, plus {without_default} without a default.\n\n| Setting | Default | Environment | Flag | Explained in |\n|---|---|---|---|---|\n"
    );
    let fallback = SettingDefinition {
        kind: SettingType::Any,
        default: None,
        explanation: String::new(),
    };
    for key in keys {
        let definition = schema.definitions.get(key).unwrap_or(&fallback);
        output.push_str(&settings_row(key, definition, environment, flags));
        output.push('\n');
    }
    output
}

/// Strip a UTF-8 BOM from a source file, including files written on Windows.
#[must_use]
pub fn strip_utf8_bom(source: &str) -> &str {
    source.strip_prefix('\u{feff}').unwrap_or(source)
}

/// Remove only the generated `Explained in` column for freshness comparisons.
#[must_use]
pub fn without_explanatory_links(page: &str) -> String {
    let mut output = String::with_capacity(page.len());
    for segment in page.split_inclusive('\n') {
        let has_newline = segment.ends_with('\n');
        let line = segment.strip_suffix('\n').unwrap_or(segment);
        let has_carriage_return = line.ends_with('\r');
        let line = line.strip_suffix('\r').unwrap_or(line);
        let without_link = if line.starts_with("| `") {
            line.rsplit_once(" | ")
                .map_or(line, |(head, _)| &line[..head.len() + 2])
        } else {
            line
        };
        output.push_str(without_link);
        if has_carriage_return {
            output.push('\r');
        }
        if has_newline {
            output.push('\n');
        }
    }
    output
}

/// Compression tail policy shown by `config show`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionTailMode {
    /// Tail size comes from the model context window.
    Lean,
    /// Tail size comes from `target_ratio`.
    Legacy,
}

impl CompressionTailMode {
    /// Parse the configured spelling; unknown values fall back to lean.
    #[must_use]
    pub fn parse(configured: Option<&str>) -> Self {
        match configured
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("legacy") => Self::Legacy,
            _ => Self::Lean,
        }
    }

    /// Stable lowercase spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lean => "lean",
            Self::Legacy => "legacy",
        }
    }
}

/// Render compression tail lines with the ratio's role in the active mode.
#[must_use]
pub fn compression_tail_display(mode: CompressionTailMode, target_ratio: f64) -> String {
    let percent = target_ratio * 100.0;
    match mode {
        CompressionTailMode::Lean => format!(
            "  Tail mode:    lean (kept tail sized from the context window)\n  Target ratio: {percent:.0}% of threshold (re-compaction floor, not tail size)"
        ),
        CompressionTailMode::Legacy => {
            format!("  Tail mode:    legacy\n  Target ratio: {percent:.0}% of threshold preserved")
        }
    }
}

const TOKEN_UNITS: &[(u128, &str)] = &[(1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")];

#[derive(Debug, Clone, Copy)]
struct Mantissa {
    whole: u128,
    fraction: u128,
    decimals: usize,
}

fn rounded_mantissa(value: u128, divisor: u128, decimals: usize) -> Mantissa {
    let numeric_value = value.to_string().parse::<f64>().unwrap_or(f64::MAX);
    let numeric_divisor = f64::from(u32::try_from(divisor).unwrap_or(u32::MAX));
    let quotient = numeric_value / numeric_divisor;
    let text = format!("{quotient:.decimals$}");
    let (whole, fraction) = text.split_once('.').unwrap_or((text.as_str(), ""));
    Mantissa {
        whole: whole.parse().unwrap_or(0),
        fraction: fraction.parse().unwrap_or(0),
        decimals,
    }
}

fn mantissa_text(mantissa: Mantissa, trim_zeroes: bool) -> String {
    if mantissa.decimals == 0 {
        return mantissa.whole.to_string();
    }
    let mut text = format!(
        "{}.{:0width$}",
        mantissa.whole,
        mantissa.fraction,
        width = mantissa.decimals
    );
    if trim_zeroes {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    text
}

fn promoted_mantissa(value: u128, decimals: usize, minimum_unit: usize) -> (usize, Mantissa) {
    let mut unit = initial_token_unit(value).max(minimum_unit);
    while let Some((divisor, _)) = TOKEN_UNITS.get(unit) {
        let mantissa = rounded_mantissa(value, *divisor, decimals);
        if mantissa.whole < 1_000 {
            return (unit, mantissa);
        }
        if unit <= minimum_unit {
            break;
        }
        unit -= 1;
    }
    let divisor = TOKEN_UNITS
        .get(minimum_unit)
        .map_or(1_000, |(divisor, _)| *divisor);
    (minimum_unit, rounded_mantissa(value, divisor, decimals))
}

fn initial_token_unit(value: u128) -> usize {
    TOKEN_UNITS
        .iter()
        .position(|(divisor, _)| value >= *divisor)
        .unwrap_or(TOKEN_UNITS.len().saturating_sub(1))
}

fn fixed_compact(value: u128, decimals: usize, trim_zeroes: bool) -> String {
    let (unit, mantissa) = promoted_mantissa(value, decimals, 1);
    let suffix = TOKEN_UNITS.get(unit).map_or("", |(_, suffix)| *suffix);
    format!("{}{suffix}", mantissa_text(mantissa, trim_zeroes))
}

/// Format a token count with adaptive precision and unit promotion after rounding.
#[must_use]
pub fn format_token_count_compact(value: i64) -> String {
    let absolute = u128::from(value.unsigned_abs());
    if absolute < 1_000 {
        return value.to_string();
    }
    let unit = initial_token_unit(absolute);
    let divisor = TOKEN_UNITS.get(unit).map_or(1_000, |(divisor, _)| *divisor);
    let decimals = match absolute / divisor {
        0..=9 => 2,
        10..=99 => 1,
        _ => 0,
    };
    let (promoted, mantissa) = promoted_mantissa(absolute, decimals, 0);
    let suffix = TOKEN_UNITS.get(promoted).map_or("", |(_, suffix)| *suffix);
    let sign = if value < 0 { "-" } else { "" };
    format!("{sign}{}{suffix}", mantissa_text(mantissa, true))
}

/// Format a count with one retained decimal, promoting rounded units through M.
#[must_use]
pub fn format_token_count_one_decimal(value: u64) -> String {
    let absolute = u128::from(value);
    if absolute < 1_000 {
        value.to_string()
    } else {
        fixed_compact(absolute, 1, false)
    }
}

/// Format a context length with one decimal and insignificant zeroes removed.
#[must_use]
pub fn format_context_length(tokens: u64) -> String {
    let absolute = u128::from(tokens);
    if absolute < 1_000 {
        tokens.to_string()
    } else {
        fixed_compact(absolute, 1, true)
    }
}

/// Format nonzero turn-summary token flow, using the same promoted M boundary.
#[must_use]
pub fn format_token_flow(output_tokens: Option<u64>, arrow: &str) -> String {
    let Some(tokens) = output_tokens else {
        return String::new();
    };
    if tokens == 0 {
        return String::new();
    }
    if tokens < 1_000 {
        format!("{arrow} {tokens} tok")
    } else {
        let absolute = u128::from(tokens);
        let (unit, mantissa) = promoted_mantissa(absolute, 1, 1);
        let suffix = match TOKEN_UNITS.get(unit).map_or("", |(_, suffix)| *suffix) {
            "K" => "k",
            other => other,
        };
        format!("{arrow} {}{suffix} tok", mantissa_text(mantissa, false))
    }
}

/// Format the TUI subagent token label, including its zero-decimal middle rung.
#[must_use]
pub fn format_subagent_tokens(tokens: u64) -> String {
    let absolute = u128::from(tokens);
    if absolute < 1_000 {
        return tokens.to_string();
    }
    if absolute < 9_950 {
        let mantissa = rounded_mantissa(absolute, 1_000, 1);
        return format!("{}k", mantissa_text(mantissa, false));
    }
    if absolute < 999_500 {
        let mantissa = rounded_mantissa(absolute, 1_000, 0);
        return format!("{}k", mantissa_text(mantissa, false));
    }
    let mantissa = rounded_mantissa(absolute, 1_000_000, 1);
    format!("{}M", mantissa_text(mantissa, true))
}

fn is_reflection_api_host(base_url: &str) -> bool {
    let trimmed = base_url.trim();
    let parsed = if trimmed.starts_with("//") {
        Url::parse(&format!("https:{trimmed}"))
    } else {
        Url::parse(trimmed)
    };
    let Ok(url) = parsed else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.strip_suffix('.').unwrap_or(host).to_ascii_lowercase();
    host == "api.reflection.ai" || host.ends_with(".api.reflection.ai")
}

/// Whether a route requires a reasoning placeholder on every assistant turn.
#[must_use]
pub fn must_echo_reflection_beam(provider: &str, base_url: &str, model: &str) -> bool {
    let provider = provider.trim().to_ascii_lowercase();
    let model = model.trim().to_ascii_lowercase();
    provider == "reflection"
        || is_reflection_api_host(base_url)
        || [
            "reflection/beam",
            "reflection-ai/beam",
            "reflection-beam",
            "beam-1.0",
            "beam-free",
        ]
        .iter()
        .any(|name| model.contains(name))
}

/// Reasoning carrier behavior of the provider route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningRoute {
    /// Chat Completions routes that read `reasoning_content`.
    ChatCompletions,
    /// Strict routes that must never receive a reasoning key.
    Strict,
}

/// Pad missing or empty assistant `reasoning_content` for Reflection Beam.
///
/// Returns the number of changed turns. Existing non-empty reasoning is kept,
/// user turns are untouched, and strict routes remove both reasoning keys.
pub fn pad_reflection_beam_reasoning(
    messages: &mut [Value],
    provider: &str,
    base_url: &str,
    model: &str,
    route: ReasoningRoute,
) -> usize {
    let mut changed = 0;
    if route == ReasoningRoute::Strict {
        for message in messages {
            let Some(object) = message.as_object_mut() else {
                continue;
            };
            if object.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            let removed =
                object.remove("reasoning_content").is_some() | object.remove("reasoning").is_some();
            if removed {
                changed += 1;
            }
        }
        return changed;
    }
    if !must_echo_reflection_beam(provider, base_url, model) {
        return 0;
    }
    for message in messages {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let needs_pad = object
            .get("reasoning_content")
            .is_none_or(|value| value.is_null() || value.as_str() == Some(""));
        if needs_pad {
            object.insert(
                "reasoning_content".to_owned(),
                Value::String(" ".to_owned()),
            );
            changed += 1;
        }
    }
    changed
}

/// User-facing truncated-turn failure copy with an available recovery lever.
pub const TRUNCATED_FAILURE_COPY: &str = "The model's reply was cut off before it finished (it hit its output length limit), so Hermes didn't run the incomplete action. Nothing was changed. Send `continue`, ask for the work in smaller steps, or lower reasoning effort with `/reasoning low`.";

/// Detailed thinking-budget exhaustion guidance.
pub const THINKING_EXHAUSTED_GUIDANCE_COPY: &str = "Output token limit reached during reasoning. Lower reasoning effort with `/reasoning low` or `/reasoning minimal`, or switch to a larger or non-reasoning model with `/model`.";

/// Copy for a short thinking-budget exhaustion surface.
pub const THINKING_EXHAUSTED_COPY: &str = "Model used all output tokens on reasoning with none left for the response. Try lowering reasoning effort.";

/// All thinking-exhausted surfaces.
pub const THINKING_EXHAUSTED_COPY_VARIANTS: &[&str] =
    &[THINKING_EXHAUSTED_GUIDANCE_COPY, THINKING_EXHAUSTED_COPY];

/// Copy when repeated continuations produce no visible answer.
pub const CEILING_NO_TEXT_COPY: &str = "No visible answer was produced. The model hit its output-token limit on every continuation attempt; its reasoning consumed the entire budget each time. Lower reasoning effort with `/reasoning low` or `/reasoning none`, or switch to a different model with `/model`.";

/// Failure-code copy emitted by the turn engine.
pub const FAILURE_CODE_COPY: &[(&str, &str)] = &[
    (
        "context_overflow",
        "This conversation has grown too long for {model} to read, and Hermes couldn't shrink it enough automatically. Start a new session with /new (your history is kept), or try /compress once more. Switching to a model with a bigger context window also works.",
    ),
    (
        "malformed_tool_call",
        "{model} kept sending tool calls whose arguments were not valid JSON objects, so those malformed calls did not run, even after being shown the error. Earlier actions in this turn may have completed. Switch to a different model with /model, or ask for the work in smaller steps.",
    ),
    ("truncated", TRUNCATED_FAILURE_COPY),
    (
        "invalid_response",
        "{label} sent back an empty or broken reply {attempts} times - it is probably overloaded or rate-limiting you. Wait a minute and send /retry, or switch models with /model.\n\nDetails: {detail}",
    ),
    (
        "loop_error",
        "Hermes hit repeated errors and stopped this turn so it wouldn't keep retrying. Your message is saved. Send `continue` to try again, or start a new session with /new. If it happens again, run `hermes doctor` and share the error details.\n\nDetails: {detail}",
    ),
    (
        "interpreter_shutdown",
        "Hermes was shutting down and stopped this turn. Your conversation is saved - reopen it{resume} and send your message again.",
    ),
    (
        "timeout",
        "The provider did not answer in time. Retry or switch model with `/model`.",
    ),
];

/// Look up user-facing copy for a failure code.
#[must_use]
pub fn failure_code_copy(code: &str) -> Option<&'static str> {
    FAILURE_CODE_COPY
        .iter()
        .find_map(|(candidate, copy)| (*candidate == code).then_some(*copy))
}

/// A Claude Code OAuth login decoded from macOS Keychain output.
#[derive(Clone, PartialEq, Eq)]
pub struct ClaudeCodeKeychainLogin {
    access_token: String,
    refresh_token: String,
    expires_at: i64,
    organization_name: Option<String>,
}

impl ClaudeCodeKeychainLogin {
    /// OAuth access token. Callers must not log the returned value.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// OAuth refresh token, possibly empty. Callers must not log the returned value.
    #[must_use]
    pub fn refresh_token(&self) -> &str {
        &self.refresh_token
    }

    /// Expiry in milliseconds: zero means absent or zero, and minus one means corrupt.
    #[must_use]
    pub const fn expires_at(&self) -> i64 {
        self.expires_at
    }

    /// Optional organization display name.
    #[must_use]
    pub fn organization_name(&self) -> Option<&str> {
        self.organization_name.as_deref()
    }
}

fn normalized_expiry_number(value: f64) -> i64 {
    if !value.is_finite() {
        return -1;
    }
    let truncated = value.trunc();
    if truncated == 0.0 {
        return 0;
    }
    truncated.to_string().parse::<i64>().unwrap_or(-1)
}

fn normalized_expiry_text(text: &str) -> i64 {
    let trimmed = text.trim();
    if let Ok(integer) = trimmed.parse::<i64>() {
        return integer;
    }
    trimmed.parse::<f64>().map_or(-1, normalized_expiry_number)
}

fn normalized_expiry(value: Option<&Value>) -> i64 {
    match value {
        None => 0,
        Some(Value::Number(number)) => {
            if let Some(integer) = number.as_i64() {
                integer
            } else if let Some(integer) = number.as_u64() {
                i64::try_from(integer).unwrap_or(-1)
            } else {
                number.as_f64().map_or(-1, normalized_expiry_number)
            }
        }
        Some(Value::String(text)) => normalized_expiry_text(text),
        Some(_) => -1,
    }
}

impl fmt::Debug for ClaudeCodeKeychainLogin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ClaudeCodeKeychainLogin")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .field("expires_at", &self.expires_at)
            .field("organization_name", &self.organization_name)
            .finish()
    }
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn is_bare_hex(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len().is_multiple_of(2)
        && raw.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn decode_hex_utf8(raw: &str) -> Option<String> {
    if !is_bare_hex(raw) {
        return None;
    }
    let mut bytes = Vec::with_capacity(raw.len() / 2);
    let (chunks, remainder) = raw.as_bytes().as_chunks::<2>();
    if !remainder.is_empty() {
        return None;
    }
    for &[high, low] in chunks {
        bytes.push((hex_nibble(high)? << 4) | hex_nibble(low)?);
    }
    String::from_utf8(bytes).ok()
}

/// Decode plain JSON or the bare hex emitted by `security find-generic-password -w`.
#[must_use]
pub fn decode_claude_code_keychain_login(raw: &str) -> Option<ClaudeCodeKeychainLogin> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let decoded = if is_bare_hex(raw) {
        decode_hex_utf8(raw)?
    } else {
        raw.to_owned()
    };
    let payload: Value = serde_json::from_str(&decoded).ok()?;
    let oauth = payload.get("claudeAiOauth")?.as_object()?;
    let access_token = oauth.get("accessToken")?.as_str()?.to_owned();
    let refresh_token = oauth
        .get("refreshToken")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    if access_token.is_empty() {
        return None;
    }
    Some(ClaudeCodeKeychainLogin {
        access_token,
        refresh_token,
        expires_at: normalized_expiry(oauth.get("expiresAt").or_else(|| oauth.get("expires_at"))),
        organization_name: payload
            .get("organizationName")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

/// `auxiliary_metadata` key that asks a chat-completions route to pad the assistant rows of an
/// auxiliary request with `reasoning_content`.
pub const REASONING_ECHO_PAD_KEY: &str = "reasoning_echo_pad";

/// Auxiliary metadata asking every request of one route for the reasoning-echo pad.
#[must_use]
pub fn reasoning_echo_pad_metadata() -> Value {
    serde_json::json!({ REASONING_ECHO_PAD_KEY: true })
}

/// The endpoint a config entry names: its normalized base URL and its sorted query parameters.
type RouteEndpoint = (String, Vec<(String, String)>);

/// The `model:` entry and every fallback entry of `config`, in chain order.
fn route_entries(config: &Value) -> Vec<&Value> {
    let mut entries = Vec::new();
    if let Some(model) = config.get("model").filter(|value| value.is_object()) {
        entries.push(model);
    }
    for key in ["fallback_providers", "fallback_model"] {
        match config.get(key) {
            Some(Value::Array(items)) => {
                entries.extend(items.iter().filter(|item| item.is_object()));
            }
            Some(entry @ Value::Object(_)) => entries.push(entry),
            _ => {}
        }
    }
    entries
}

/// The `base_url` of an entry, or the one of the custom provider it names.
fn entry_base_url<'a>(entry: &'a Value, config: &'a Value) -> Option<&'a str> {
    let own = entry
        .get("base_url")
        .and_then(Value::as_str)
        .filter(|url| !url.is_empty());
    own.or_else(|| {
        config
            .get("custom_providers")?
            .get(entry.get("provider")?.as_str()?)?
            .get("base_url")?
            .as_str()
            .filter(|url| !url.is_empty())
    })
}

/// Split a URL into its normalized base and its sorted `key=value` pairs.
fn split_route_endpoint(url: &str) -> RouteEndpoint {
    let (base, query) = url
        .split_once('?')
        .map_or((url, ""), |(base, query)| (base, query));
    let mut pairs = query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            pair.split_once('=').map_or_else(
                || (pair.to_owned(), String::new()),
                |(key, value)| (key.to_owned(), value.to_owned()),
            )
        })
        .collect::<Vec<_>>();
    pairs.sort();
    (
        crate::truncation_billing_and_prompt::normalize_route_base_url(base.trim()),
        pairs,
    )
}

fn entry_endpoint(entry: &Value, config: &Value) -> Option<RouteEndpoint> {
    entry_base_url(entry, config).map(split_route_endpoint)
}

fn entry_opts_in(entry: &Value) -> bool {
    match entry.get("reasoning_echo") {
        Some(Value::Null) | None => false,
        Some(Value::Bool(value)) => *value,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Number(number)) => number.as_f64().is_some_and(|value| value != 0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(object)) => !object.is_empty(),
    }
}

/// Whether `entry` names `model`, in its own spelling or as the bare model slug.
fn entry_names_model(entry: &Value, model: Option<&str>) -> bool {
    let Some(model) = model.filter(|model| !model.is_empty()) else {
        return false;
    };
    let name = entry
        .get("default")
        .and_then(Value::as_str)
        .filter(|default| !default.trim().is_empty())
        .or_else(|| {
            entry
                .get("model")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty())
        })
        .unwrap_or_default();
    let bare = hermes_providers::provider_discovery_and_errors::bare_model_slug(name);
    name == model || bare == model
}

/// Whether `reasoning_echo: true` is set on the `model:` or fallback entry that names `base_url`.
///
/// Entries are matched by endpoint, so a task on another endpoint inherits nothing from the main
/// model. Of several entries on one endpoint, the ones naming `model` decide; with none, every
/// entry on the endpoint does. Without an opt-in anywhere, the route is not opted in.
#[must_use]
pub fn reasoning_echo_opted_in(config: &Value, base_url: &str, model: Option<&str>) -> bool {
    let entries = route_entries(config);
    if !entries.iter().all(|entry| !entry_opts_in(entry)) {
        let target = split_route_endpoint(base_url);
        let owners: Vec<&Value> = entries
            .iter()
            .copied()
            .filter(|entry| entry_endpoint(entry, config).as_ref() == Some(&target))
            .collect();
        let exact: Vec<&Value> = owners
            .iter()
            .copied()
            .filter(|entry| entry_names_model(entry, model))
            .collect();
        let deciding = if exact.is_empty() { &owners } else { &exact };
        return deciding.iter().any(|entry| entry_opts_in(entry));
    }
    false
}

// --- login inheritance ----------------------------------------------------------
//
// Whose login a named profile signs in with: its own, or the default profile's
// it reads through the root fallback. `auth.inherit_default_logins: false`
// keeps a profile on its own logins, fail-closed on an unreadable or corrupt
// config: a broken file that never set the key changes nothing, and a file
// that did set it to anything but true opts the profile out.

/// Config key that keeps a named profile on its own logins.
pub const AUTH_INHERIT_DEFAULT_LOGINS_KEY: &str = "auth.inherit_default_logins";

/// Whether `raw`, the `auth` section of a profile's config, keeps the root
/// login fallback on.
///
/// The default profile has nothing to inherit, so a missing section, key, or
/// explicit JSON `null` keeps the default (`true`). Only an allow-listed truthy
/// spelling keeps the fallback on for a named profile; every other explicit
/// value turns it off.
#[must_use]
pub fn inherits_default_logins_value(auth: Option<&Value>) -> bool {
    match auth.and_then(|section| section.get("inherit_default_logins")) {
        None | Some(Value::Null) => true,
        Some(value) => is_truthy_config_value(value),
    }
}

/// Whether a raw config value counts as true.
///
/// Matches upstream's strict allow-list: JSON `true` and the case-insensitive
/// strings `"1"`, `"true"`, `"yes"`, and `"on"` are true. Every other value is
/// false, including `"n"`, `"disabled"`, `"2"`, JSON `false`, and `null`.
#[must_use]
pub fn is_truthy_config_value(raw: &Value) -> bool {
    match raw {
        Value::Bool(value) => *value,
        Value::String(text) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Value::Number(number) => number.as_u64() == Some(1),
        Value::Null | Value::Array(_) | Value::Object(_) => false,
    }
}

/// Whether a config file that was replaced by the defaults may still have
/// turned inheritance off: its text gives the key a value other than true.
///
/// The parsed config is lost; only the text can still say the key was set.
/// `raw` is the file's bytes: the loader reads UTF-8 only, so a file a Windows
/// editor saved as UTF-16 ends up here even when its YAML is valid, and the
/// scan decodes a byte-order mark before matching. Invalid UTF-8 is scanned
/// lossily instead of giving up, so a readable key around damaged bytes still
/// opts out. `on_unreadable` is the answer only for an empty file.
#[must_use]
pub fn broken_config_may_opt_out(raw: &[u8], on_unreadable: bool) -> bool {
    if raw.is_empty() {
        return on_unreadable;
    }
    broken_config_scan(&decode_config_text(raw))
}

/// Decode a config file's bytes the way the loaders' fallbacks see them.
///
/// Invalid UTF-8 is replaced rather than refused: the scan is looking for one
/// ASCII key, not validating the document the loader already rejected.
fn decode_config_text(raw: &[u8]) -> String {
    if raw.starts_with(&[0xff, 0xfe]) {
        return decode_utf16(raw, true);
    }
    if raw.starts_with(&[0xfe, 0xff]) {
        return decode_utf16(raw, false);
    }
    let without_bom = raw.strip_prefix(&[0xef, 0xbb, 0xbf][..]).unwrap_or(raw);
    String::from_utf8_lossy(without_bom).into_owned()
}

/// Decode UTF-16 bytes, replacing anything malformed (a broken file anyway).
fn decode_utf16(raw: &[u8], little_endian: bool) -> String {
    let units: Vec<u16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            if little_endian {
                u16::from(pair[0]) | (u16::from(pair[1]) << 8)
            } else {
                (u16::from(pair[0]) << 8) | u16::from(pair[1])
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
}

/// The opt-out scan over a broken config's text.
///
/// A line is judged alone: the key must stand on its own (no `#` and no word
/// character before it), and the value is what follows its `:` - quoted or not -
/// up to the next separator, so a trailing comment cannot change the reading.
fn broken_config_scan(text: &str) -> bool {
    text.replace('\r', "\n")
        .lines()
        .filter_map(|line| {
            let at = line.find("inherit_default_logins")?;
            let before = line.get(..at)?;
            if before.contains('#')
                || before
                    .chars()
                    .next_back()
                    .is_some_and(|ch| ch.is_alphanumeric() || ch == '_')
            {
                return None;
            }
            let rest = line.get(at + "inherit_default_logins".len()..)?;
            let rest = rest.trim_start_matches(['"', '\'']);
            let rest = rest.trim_start();
            let rest = rest.strip_prefix(':')?;
            let value = config_value_token(rest);
            (!value.is_empty()).then_some(value)
        })
        .any(|value| !is_truthy_config_value(&Value::String(value)))
}

/// The value token at the start of `rest`.
///
/// A YAML writer may quote the value, so a leading `"` or `'` makes the token
/// run to its matching quote; otherwise it ends at the first separator, which
/// keeps a trailing comment from changing the reading.
fn config_value_token(rest: &str) -> String {
    let rest = rest.trim_start();
    let mut chars = rest.chars();
    match chars.next() {
        Some(quote @ ('"' | '\'')) => chars.take_while(|ch| *ch != quote).collect(),
        _ => rest
            .chars()
            .take_while(|ch| !matches!(ch, ' ' | '\t' | '"' | '\'' | ',' | '}' | ']' | '#'))
            .collect(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::{Value, json};

    use super::*;

    fn environment(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn whole_refs_take_bool_integer_float_and_list_types() {
        let schema = SettingsSchema::ported();
        let env = environment(&[
            ("BOOL", "false"),
            ("ONE", "1"),
            ("MAX", "7"),
            ("RATIO", "0.35"),
            ("DENY", "[\"*curl*\"]"),
        ]);
        let raw = json!({
            "checkpoints": {"enabled": "${BOOL}", "max_snapshots": "${ env: MAX }"},
            "compression": {"threshold": "${ RATIO }"},
            "approvals": {"deny": "${DENY}"}
        });

        let expanded = expand_config_refs(&raw, &schema, &env);
        assert_eq!(expanded["checkpoints"]["enabled"], Value::Bool(false));
        assert_eq!(expanded["checkpoints"]["max_snapshots"], Value::from(7));
        assert_eq!(expanded["compression"]["threshold"], Value::from(0.35));
        assert_eq!(expanded["approvals"]["deny"], json!(["*curl*"]));
        assert_eq!(whole_env_ref("${ env: MAX }"), Some("MAX"));

        let enabled = expand_config_refs(
            &json!({"checkpoints": {"enabled": "${ONE}"}}),
            &schema,
            &env,
        );
        assert_eq!(enabled["checkpoints"]["enabled"], Value::Bool(true));
        assert_eq!(
            config_set_value(&schema, "checkpoints.enabled", "\"false\"").unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn arrays_expand_strings_without_coercing_their_elements() {
        let schema = SettingsSchema::ported();
        let env = environment(&[("DENY", "[\"nested\"]"), ("RATIO", "0.5")]);
        let expanded = expand_config_refs(
            &json!({
                "approvals": {"deny": ["${DENY}", {"threshold": "${ RATIO }"}]}
            }),
            &schema,
            &env,
        );
        assert_eq!(
            expanded["approvals"]["deny"],
            json!(["[\"nested\"]", {"threshold": "0.5"}])
        );
    }

    #[test]
    fn invalid_refs_mixed_text_and_unknown_paths_remain_text() {
        let schema = SettingsSchema::ported();
        let env = environment(&[
            ("BROKEN", "[broken"),
            ("NUMBER", "5"),
            ("MODE", "off"),
            ("FLAG", "false"),
            ("SEVEN", "7"),
        ]);
        let raw = json!({
            "approvals": {"deny": "${BROKEN}", "mode": "${MODE}"},
            "checkpoints": {
                "unknown": "${FLAG}",
                "max_snapshots": "1${SEVEN}",
                "enabled": "${UNSET}"
            },
            "terminal": {"ssh_port": "${NUMBER}"}
        });

        let expanded = expand_config_refs(&raw, &schema, &env);
        assert_eq!(expanded["approvals"]["deny"], json!("[broken"));
        assert_eq!(expanded["approvals"]["mode"], json!("off"));
        assert_eq!(expanded["checkpoints"]["unknown"], json!("false"));
        assert_eq!(expanded["checkpoints"]["max_snapshots"], json!("17"));
        assert_eq!(expanded["checkpoints"]["enabled"], json!("${UNSET}"));
        assert_eq!(expanded["terminal"]["ssh_port"], json!("5"));
    }

    #[test]
    fn optional_none_is_an_explicit_limit_not_an_unset_value() {
        let schema = SettingsSchema::ported();
        let env = environment(&[
            ("LIMIT", "none"),
            ("NULL", "null"),
            ("TILDE", "~"),
            ("TWELVE", "12"),
        ]);
        for variable in ["LIMIT", "NULL", "TILDE"] {
            let raw = json!({"agent": {"max_turns": format!("${{{variable}}}")}});
            let expanded = expand_config_refs(&raw, &schema, &env);
            assert_eq!(expanded["agent"]["max_turns"], json!("none"));
        }
        for word in ["none", "NULL", "~"] {
            assert_eq!(
                config_set_value(&schema, "agent.max_turns", word).unwrap(),
                json!("none")
            );
            assert_eq!(
                config_set_value(&schema, "checkpoints.max_snapshots", word).unwrap(),
                Value::Null
            );
        }
        let raw = json!({"agent": {"max_turns": "${TWELVE}"}});
        assert_eq!(
            expand_config_refs(&raw, &schema, &env)["agent"]["max_turns"],
            json!(12)
        );
    }

    #[test]
    fn float_refs_require_a_lossless_decimal_round_trip() {
        let schema = SettingsSchema::ported();
        for (text, expected) in [
            ("0.1000", json!(0.1)),
            ("1e1", json!(10.0)),
            (
                "0.1000000000000000055511151231257827",
                json!("0.1000000000000000055511151231257827"),
            ),
            ("1e-400", json!("1e-400")),
        ] {
            let env = environment(&[("RATIO", text)]);
            let expanded = expand_config_refs(
                &json!({"compression": {"threshold": "${RATIO}"}}),
                &schema,
                &env,
            );
            assert_eq!(expanded["compression"]["threshold"], expected, "{text}");
        }
    }

    #[test]
    fn model_aliases_and_structure_detection_match_upstream() {
        let schema = SettingsSchema::ported();
        assert_eq!(
            config_set_value(&schema, "model.aliases", "{\"fast\":\"small\"}").unwrap(),
            json!({"fast": "small"})
        );
        assert!(!looks_structured("[broken"));
        assert!(looks_structured("head: [broken\n"));
        assert!(looks_structured("- item\n"));
        assert!(looks_structured("head:\n"));
        assert!(!looks_structured("bad head: value\n"));
        assert!(!looks_structured("head : value\n"));
        assert!(!looks_structured("# comment: value\n"));
    }

    #[test]
    fn typed_refs_survive_unchanged_saves_but_not_real_edits() {
        let env = environment(&[("ENABLED", "true"), ("MAX", "7")]);
        assert!(typed_ref_unchanged(
            &Value::Bool(true),
            "${ENABLED}",
            None,
            SettingType::Boolean,
            &env
        ));
        assert!(typed_ref_unchanged(
            &Value::from(7),
            "${MAX}",
            None,
            SettingType::Integer,
            &env
        ));
        assert!(!typed_ref_unchanged(
            &Value::Bool(false),
            "${ENABLED}",
            None,
            SettingType::Boolean,
            &env
        ));
        assert!(typed_ref_unchanged(
            &Value::Bool(false),
            "${ENABLED}",
            Some(&Value::Bool(false)),
            SettingType::Boolean,
            &env
        ));
    }

    #[test]
    fn config_set_accepts_every_schema_and_generated_page_key() {
        let schema = SettingsSchema::ported();
        let page = render_settings_reference(&schema, &[], &[]);
        let listed = schema.keys();
        assert_eq!(
            schema.unrecognized(listed.iter().copied()),
            Vec::<String>::new()
        );
        for key in &listed {
            assert!(config_set_value(&schema, key, "value").is_ok(), "{key}");
            assert!(page.contains(&markdown_code(key)), "{key}");
        }
        assert_eq!(
            config_set_value(&schema, "model", "gpt-test").unwrap(),
            json!("gpt-test")
        );
        assert_eq!(
            config_set_value(&schema, "timezone", "UTC").unwrap(),
            json!("UTC")
        );
        for key in [
            "model",
            "hooks_auto_accept",
            "security.redact_secrets",
            "timezone",
            "gateway.startup_watchdog",
        ] {
            assert!(schema.accepts(key), "{key}");
        }
        for key in hermes_core::config::UPSTREAM_CONFIG_KEYS.iter() {
            assert!(schema.accepts(key), "{key}");
        }
        assert!(!schema.accepts("not_a_setting"));
        assert_eq!(
            config_set_value(&schema, "not_a_setting", "true"),
            Err(ConfigSetError::UnknownSetting("not_a_setting".to_owned()))
        );
        assert!(matches!(
            config_set_value(&schema, "approvals.deny", "head: [broken\n"),
            Err(ConfigSetError::MalformedStructuredValue(_))
        ));
    }

    #[test]
    fn all_model_fields_and_runtime_only_keys_are_listed() {
        let page = render_settings_reference(&SettingsSchema::ported(), &[], &[]);
        for field in MODEL_FIELDS {
            let key = format!("model.{field}");
            assert!(page.contains(&markdown_code(&key)), "{key}");
        }
        for key in CORE_RUNTIME_KEYS {
            assert!(page.contains(&markdown_code(key)), "{key}");
        }
    }

    #[test]
    fn regenerated_page_tracks_added_defaults_and_drops_removed_keys() {
        let schema = SettingsSchema::ported();
        let page = render_settings_reference(&schema, &[], &[]);
        assert!(page.contains("| `agent.codex_websocket` | `true` |"));
        assert!(page.contains("| `session_search.allow_cross_profile` | `true` |"));
        assert!(!page.contains("smart_model_routing"));
        let defaulted = schema
            .definitions
            .values()
            .filter(|definition| definition.default.is_some())
            .count();
        let without_default = schema.keys().len().saturating_sub(defaulted);
        assert!(page.contains(&format!(
            "{defaulted} settings, plus {without_default} without a default."
        )));
    }

    #[test]
    fn settings_sources_accept_a_windows_bom_and_freshness_ignores_links() {
        assert_eq!(strip_utf8_bom("\u{feff}title: Settings"), "title: Settings");
        assert_eq!(strip_utf8_bom("plain"), "plain");
        let old = "# All Settings\n\n| `model` | `x` |  |  | [Old](old.md) |\n";
        let new = "# All Settings\n\n| `model` | `x` |  |  | [New](new.md) |\n";
        let expected = "# All Settings\n\n| `model` | `x` |  |  |\n";
        assert_eq!(without_explanatory_links(old), expected);
        assert_eq!(without_explanatory_links(new), expected);
        assert_eq!(
            without_explanatory_links(&old.replace('\n', "\r\n")),
            expected.replace('\n', "\r\n")
        );
        assert_eq!(
            without_explanatory_links(old.trim_end_matches('\n')),
            expected.trim_end_matches('\n')
        );
    }

    #[test]
    fn environment_rows_name_the_real_precedence() {
        let overrides = [
            EnvironmentOverride {
                setting: "hooks_auto_accept",
                variable: "HERMES_ACCEPT_HOOKS",
                precedence: EnvironmentPrecedence::CanOnlyEnable,
            },
            EnvironmentOverride {
                setting: "security.redact_secrets",
                variable: "HERMES_REDACT_SECRETS",
                precedence: EnvironmentPrecedence::WinsInTerminalCommands,
            },
            EnvironmentOverride {
                setting: "terminal.cwd",
                variable: "HERMES_TERMINAL_CWD",
                precedence: EnvironmentPrecedence::UnlessRealWorkingDirectory,
            },
            EnvironmentOverride {
                setting: "timezone",
                variable: "HERMES_TIMEZONE",
                precedence: EnvironmentPrecedence::WinsOutsideGateway,
            },
        ];
        assert_eq!(
            environment_cell("hooks_auto_accept", &overrides),
            "`HERMES_ACCEPT_HOOKS` **(can only turn it on)**"
        );
        assert!(
            environment_cell("security.redact_secrets", &overrides)
                .contains("wins in terminal commands")
        );
        assert!(environment_cell("terminal.cwd", &overrides).contains("names a real folder"));
        assert!(environment_cell("timezone", &overrides).contains("wins outside the gateway"));
        assert_eq!(
            EnvironmentOverride {
                setting: "x",
                variable: "X",
                precedence: EnvironmentPrecedence::ReloadedAfterFirstMessage,
            }
            .precedence
            .rendered()
            .unwrap(),
            "a value in `.env` wins again after the gateway's first message, unless it serves several profiles"
        );
    }

    #[test]
    fn percent_in_home_is_escaped_before_help_formatting() {
        assert_eq!(
            help_safe_config_path("~/100%d #x %(prog)s/hermes"),
            "~/100%%d #x %%(prog)s/hermes/config.yaml"
        );
        assert_eq!(
            help_safe_config_path(r"C:\Users\100%\hermes"),
            r"C:\Users\100%%\hermes/config.yaml"
        );
    }

    #[test]
    fn compression_display_names_active_mode_and_ratio_role() {
        for (configured, expected) in [
            (None, CompressionTailMode::Lean),
            (Some("lean"), CompressionTailMode::Lean),
            (Some(" LEGACY "), CompressionTailMode::Legacy),
            (Some("unknown"), CompressionTailMode::Lean),
        ] {
            assert_eq!(CompressionTailMode::parse(configured), expected);
        }
        let lean = compression_tail_display(CompressionTailMode::Lean, 0.35);
        assert!(lean.contains("Tail mode:    lean (kept tail sized from the context window)"));
        assert!(
            lean.contains("Target ratio: 35% of threshold (re-compaction floor, not tail size)")
        );
        assert!(!lean.contains("of threshold preserved"));
        let legacy = compression_tail_display(CompressionTailMode::Legacy, 0.35);
        assert!(legacy.contains("Tail mode:    legacy"));
        assert!(legacy.contains("Target ratio: 35% of threshold preserved"));
    }

    #[test]
    fn shared_compact_formatter_promotes_rounding_overflow() {
        assert_eq!(format_token_count_compact(999_999), "1M");
        assert_eq!(format_token_count_compact(999_999_999), "1B");
        assert_eq!(format_token_count_compact(999_499), "999K");
        assert_eq!(format_token_count_compact(1005), "1K");
        assert_eq!(format_token_count_compact(260_000), "260K");
        assert_eq!(format_token_count_compact(1_500_000), "1.5M");
        assert_eq!(format_token_count_compact(-999_500), "-1M");
        assert_eq!(format_token_count_compact(999), "999");
    }

    #[test]
    fn one_decimal_cli_banner_and_turn_flow_roll_across_units() {
        assert_eq!(format_token_count_one_decimal(999_949), "999.9K");
        assert_eq!(format_token_count_one_decimal(999_950), "1.0M");
        assert_eq!(format_token_count_one_decimal(999_999), "1.0M");
        assert_eq!(format_token_count_one_decimal(1_000_000_000), "1000.0M");
        assert_eq!(format_context_length(128_000), "128K");
        assert_eq!(format_context_length(999_950), "1M");
        assert_eq!(format_context_length(999_999), "1M");
        assert_eq!(format_context_length(9_950_000), "9.9M");
        assert_eq!(format_context_length(1_000_000_000), "1000M");
        assert_eq!(format_token_flow(Some(999_499), "v"), "v 999.5k tok");
        assert_eq!(format_token_flow(Some(999_950), "v"), "v 1.0M tok");
        assert_eq!(format_token_flow(Some(999), "v"), "v 999 tok");
        assert_eq!(format_token_flow(Some(1_000_000_000), "v"), "v 1000.0M tok");
        assert_eq!(format_token_flow(Some(0), "v"), "");
        assert_eq!(format_token_flow(None, "v"), "");
    }

    #[test]
    fn extreme_token_counts_cap_units_without_unbounded_promotion() {
        for value in [u64::MAX, 1_500_000_000_000] {
            assert!(format_context_length(value).ends_with('M'));
            assert!(format_token_count_one_decimal(value).ends_with('M'));
            assert!(format_token_flow(Some(value), "v").ends_with("M tok"));
            assert!(format_subagent_tokens(value).ends_with('M'));
        }
        assert_eq!(format_context_length(1_500_000_000_000), "1500000M");
        assert_eq!(
            format_token_count_one_decimal(1_500_000_000_000),
            "1500000.0M"
        );
        assert_eq!(
            format_token_flow(Some(1_500_000_000_000), "v"),
            "v 1500000.0M tok"
        );
        assert_eq!(format_token_count_compact(1_500_000_000_000), "1500B");
        let minimum = format_token_count_compact(i64::MIN);
        assert!(minimum.starts_with('-'));
        assert!(minimum.ends_with('B'));
    }

    #[test]
    fn subagent_tokens_cover_all_rungs_without_rounding_overflow() {
        assert_eq!(format_subagent_tokens(542), "542");
        assert_eq!(format_subagent_tokens(1_000), "1.0k");
        assert_eq!(format_subagent_tokens(1_234), "1.2k");
        assert_eq!(format_subagent_tokens(45_678), "46k");
        assert_eq!(format_subagent_tokens(9_960), "10k");
        assert_eq!(format_subagent_tokens(999_500), "1M");
        assert_eq!(format_subagent_tokens(999_999), "1M");
        assert_eq!(format_subagent_tokens(2_345_678), "2.3M");
        assert_eq!(format_subagent_tokens(999_999_999), "1000M");
    }

    #[test]
    fn reflection_beam_pads_assistant_history_on_every_supported_host() {
        for (provider, base_url, model) in [
            (
                "openrouter",
                "https://openrouter.ai/api/v1",
                "reflection/beam-1.0-501b-a23b",
            ),
            (
                "custom",
                "https://api.reflection.ai/openai/v1",
                "Beam-1.0-501B-A23B",
            ),
            ("reflection", "https://example.invalid/v1", "custom-alias"),
        ] {
            let mut messages = vec![
                json!({"role": "user", "content": "hello"}),
                json!({"role": "assistant", "content": "first"}),
                json!({"role": "assistant", "reasoning_content": "", "content": "second"}),
                json!({"role": "assistant", "reasoning_content": "chain", "content": "third"}),
            ];
            assert_eq!(
                pad_reflection_beam_reasoning(
                    &mut messages,
                    provider,
                    base_url,
                    model,
                    ReasoningRoute::ChatCompletions,
                ),
                2
            );
            assert!(messages[0].get("reasoning_content").is_none());
            assert_eq!(messages[1]["reasoning_content"], json!(" "));
            assert_eq!(messages[2]["reasoning_content"], json!(" "));
            assert_eq!(messages[3]["reasoning_content"], json!("chain"));
        }
    }

    #[test]
    fn strict_and_unrelated_routes_never_receive_reasoning_keys() {
        let mut messages = vec![
            json!({
                "role": "assistant",
                "content": "hello",
                "reasoning_content": "chain",
                "reasoning": "legacy"
            }),
            json!({"role": "user", "reasoning_content": "keep"}),
        ];
        assert_eq!(
            pad_reflection_beam_reasoning(
                &mut messages,
                "custom",
                "https://api.reflection.ai/v1",
                "beam-free",
                ReasoningRoute::Strict,
            ),
            1
        );
        assert!(messages[0].get("reasoning_content").is_none());
        assert!(messages[0].get("reasoning").is_none());
        assert_eq!(messages[1]["reasoning_content"], json!("keep"));
        assert_eq!(
            pad_reflection_beam_reasoning(
                &mut messages,
                "openai",
                "https://api.openai.com/v1",
                "gpt-test",
                ReasoningRoute::ChatCompletions,
            ),
            0
        );
        assert!(messages[0].get("reasoning_content").is_none());
    }

    #[test]
    fn reflection_host_matching_rejects_suffix_path_and_userinfo_spoofs() {
        for base_url in [
            "https://API.REFLECTION.AI./v1",
            "//cluster.api.reflection.ai/v1",
        ] {
            assert!(
                must_echo_reflection_beam("custom", base_url, "custom"),
                "{base_url}"
            );
        }
        for base_url in [
            "https://api.reflection.ai.evil.example/v1",
            "https://example.invalid/api.reflection.ai",
            "https://api.reflection.ai@evil.example/v1",
        ] {
            assert!(
                !must_echo_reflection_beam("custom", base_url, "custom"),
                "{base_url}"
            );
        }
    }

    #[test]
    fn truncation_copy_never_recommends_removed_knob_and_keeps_a_lever() {
        assert!(
            failure_code_copy("truncated")
                .unwrap()
                .contains("/reasoning low")
        );
        assert!(THINKING_EXHAUSTED_COPY.contains("lowering reasoning effort"));
        assert!(THINKING_EXHAUSTED_GUIDANCE_COPY.contains("/model"));
        assert!(CEILING_NO_TEXT_COPY.contains("/model"));
        for code in [
            "context_overflow",
            "malformed_tool_call",
            "truncated",
            "invalid_response",
            "loop_error",
            "interpreter_shutdown",
        ] {
            assert!(failure_code_copy(code).is_some(), "{code}");
        }
        for (code, copy) in FAILURE_CODE_COPY {
            assert!(!copy.contains("max_tokens"), "{code}");
        }
        for copy in THINKING_EXHAUSTED_COPY_VARIANTS {
            assert!(!copy.contains("max_tokens"));
            assert!(copy.contains("/reasoning") || copy.contains("lowering reasoning effort"));
        }
        for copy in [TRUNCATED_FAILURE_COPY, CEILING_NO_TEXT_COPY] {
            assert!(!copy.contains("max_tokens"));
        }
        assert_eq!(failure_code_copy("unknown"), None);
    }

    #[test]
    fn keychain_decoder_accepts_plain_and_hex_json_with_unicode() {
        let payload = json!({
            "claudeAiOauth": {
                "accessToken": "access-secret",
                "refreshToken": "refresh-secret",
                "expiresAt": 1234
            },
            "organizationName": "Caf\u{e9}"
        });
        let plain = serde_json::to_string(&payload).unwrap();
        for raw in [plain.clone(), hex_encode(plain.as_bytes()).to_uppercase()] {
            let decoded = decode_claude_code_keychain_login(&format!("{raw}\n")).unwrap();
            assert_eq!(decoded.access_token(), "access-secret");
            assert_eq!(decoded.refresh_token(), "refresh-secret");
            assert_eq!(decoded.expires_at(), 1234);
            assert_eq!(decoded.organization_name(), Some("Caf\u{e9}"));
        }
    }

    #[test]
    fn keychain_decoder_allows_access_token_only_logins() {
        for payload in [
            json!({"claudeAiOauth": {"accessToken": "a"}}),
            json!({"claudeAiOauth": {"accessToken": "a", "refreshToken": ""}}),
        ] {
            let decoded = decode_claude_code_keychain_login(&payload.to_string()).unwrap();
            assert_eq!(decoded.access_token(), "a");
            assert_eq!(decoded.refresh_token(), "");
            assert_eq!(decoded.expires_at(), 0);
        }
        for payload in [
            json!({"claudeAiOauth": {"refreshToken": "r"}}),
            json!({"claudeAiOauth": {"accessToken": "", "refreshToken": "r"}}),
        ] {
            assert_eq!(
                decode_claude_code_keychain_login(&payload.to_string()),
                None
            );
        }
    }

    #[test]
    fn keychain_expiry_normalizes_milliseconds_and_corrupt_values() {
        for (expiry, expected) in [
            (json!(1234), 1234),
            (json!(1234.75), 1234),
            (json!("1234.75"), 1234),
            (json!(0), 0),
            (json!("not-a-number"), -1),
            (json!("NaN"), -1),
            (json!("inf"), -1),
            (Value::Null, -1),
        ] {
            let payload = json!({
                "claudeAiOauth": {"accessToken": "a", "expiresAt": expiry}
            });
            let decoded = decode_claude_code_keychain_login(&payload.to_string()).unwrap();
            assert_eq!(decoded.expires_at(), expected, "{payload}");
        }
        let snake_case = json!({
            "claudeAiOauth": {"accessToken": "a", "expires_at": "5678"}
        });
        assert_eq!(
            decode_claude_code_keychain_login(&snake_case.to_string())
                .unwrap()
                .expires_at(),
            5678
        );
    }

    #[test]
    fn keychain_decoder_rejects_bad_hex_utf8_and_json() {
        for raw in ["", "abc", "ff", "7b2278223a7d", "not-json", "null"] {
            assert_eq!(decode_claude_code_keychain_login(raw), None, "{raw}");
        }
    }

    #[test]
    fn keychain_debug_redacts_both_tokens() {
        let payload = json!({
            "claudeAiOauth": {"accessToken": "access-secret", "refreshToken": "refresh-secret"}
        })
        .to_string();
        let login = decode_claude_code_keychain_login(&payload).unwrap();
        let debug = format!("{login:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains("access-secret"));
        assert!(!debug.contains("refresh-secret"));
    }

    fn hex_encode(bytes: &[u8]) -> String {
        use std::fmt::Write as _;

        let mut encoded = String::with_capacity(bytes.len().saturating_mul(2));
        for byte in bytes {
            let _ = write!(&mut encoded, "{byte:02x}");
        }
        encoded
    }
    fn endpoint(url: &str) -> (String, Vec<(String, String)>) {
        split_route_endpoint(url)
    }

    #[test]
    fn reasoning_echo_follows_the_entry_that_names_the_endpoint() {
        let config = json!({
            "model": {"provider": "custom", "model": "kimi-k2.5", "base_url": "https://EXAMPLE.invalid/v1/", "reasoning_echo": true},
            "fallback_providers": [
                {"provider": "custom", "model": "kimi-k2.5", "base_url": "https://staging.invalid/v1"},
            ],
        });
        assert!(reasoning_echo_opted_in(
            &config,
            "https://example.invalid/v1",
            Some("kimi-k2.5")
        ));
        // Another endpoint inherits nothing from the main model.
        assert!(!reasoning_echo_opted_in(
            &config,
            "https://staging.invalid/v1",
            Some("kimi-k2.5")
        ));
        // The query belongs to the endpoint.
        assert!(!reasoning_echo_opted_in(
            &config,
            "https://example.invalid/v1?route=beta",
            Some("kimi-k2.5")
        ));
    }

    #[test]
    fn reasoning_echo_lets_the_entry_naming_the_model_decide() {
        let config = json!({
            "model": {"provider": "custom", "model": "other", "base_url": "https://one.invalid/v1", "reasoning_echo": true},
            "fallback_model": [
                {"provider": "custom", "model": "kimi-k2.5", "base_url": "https://one.invalid/v1"},
            ],
        });
        // One endpoint, two entries: the one naming the model decides.
        assert!(!reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("kimi-k2.5")
        ));
        assert!(reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("other")
        ));
        // A model nobody on the endpoint names falls back to every owner.
        assert!(reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("unlisted")
        ));
    }

    #[test]
    fn reasoning_echo_empty_default_falls_back_to_the_model_name() {
        for default in ["", "  \t"] {
            let config = json!({
                "model": {"provider": "custom", "default": default, "model": "kimi-k2.5", "base_url": "https://one.invalid/v1", "reasoning_echo": false},
                "fallback_model": [
                    {"provider": "custom", "model": "other", "base_url": "https://one.invalid/v1", "reasoning_echo": true},
                ],
            });
            assert!(!reasoning_echo_opted_in(
                &config,
                "https://one.invalid/v1",
                Some("kimi-k2.5")
            ));
            assert!(reasoning_echo_opted_in(
                &config,
                "https://one.invalid/v1",
                Some("other")
            ));
        }
    }

    #[test]
    fn reasoning_echo_needs_an_opt_in_somewhere() {
        let config = json!({
            "model": {"provider": "custom", "model": "kimi-k2.5", "base_url": "https://one.invalid/v1"},
        });
        assert!(!reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("kimi-k2.5")
        ));
        assert!(!reasoning_echo_opted_in(
            &Value::Null,
            "https://one.invalid/v1",
            None
        ));
        let config = json!({
            "model": {"provider": "custom", "model": "kimi-k2.5", "reasoning_echo": "false"},
            "custom_providers": {"custom": {"base_url": "https://one.invalid/v1"}},
        });
        // A non-boolean value counts as set, as it does upstream.
        assert!(reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("kimi-k2.5")
        ));
        let config = json!({
            "model": {"provider": "custom", "model": "kimi-k2.5", "base_url": "https://one.invalid/v1", "reasoning_echo": false},
        });
        assert!(!reasoning_echo_opted_in(
            &config,
            "https://one.invalid/v1",
            Some("kimi-k2.5")
        ));
    }

    #[test]
    fn reasoning_echo_pad_metadata_marks_the_route() {
        let metadata = reasoning_echo_pad_metadata();
        assert_eq!(metadata[REASONING_ECHO_PAD_KEY], Value::Bool(true));
        assert_eq!(
            endpoint("https://A.invalid/v1?b=2&a=1").0,
            "https://a.invalid/v1"
        );
        assert_eq!(
            endpoint("https://A.invalid/v1?b=2&a=1").1,
            vec![
                ("a".to_owned(), "1".to_owned()),
                ("b".to_owned(), "2".to_owned())
            ]
        );
        assert_eq!(endpoint("https://a.invalid/v1").1.len(), 0);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod login_inheritance_tests {
    use serde_json::json;

    use super::{
        AUTH_INHERIT_DEFAULT_LOGINS_KEY, broken_config_may_opt_out, inherits_default_logins_value,
        is_truthy_config_value,
    };

    #[test]
    fn login_inheritance_defaults_on_and_reads_explicit_opt_outs() {
        assert!(inherits_default_logins_value(None));
        assert!(inherits_default_logins_value(Some(&json!({}))));
        assert!(inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": true
        }))));
        assert!(inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": "yes"
        }))));
        assert!(inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": null
        }))));
        assert!(!inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": false
        }))));
        assert!(!inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": "0"
        }))));
        assert!(!inherits_default_logins_value(Some(&json!({
            "inherit_default_logins": ""
        }))));
        assert_eq!(
            AUTH_INHERIT_DEFAULT_LOGINS_KEY,
            "auth.inherit_default_logins"
        );
    }

    #[test]
    fn truthiness_matches_the_loader_spelling() {
        for truthy in [
            json!(true),
            json!(1),
            json!("TRUE"),
            json!("yes"),
            json!(" On "),
        ] {
            assert!(is_truthy_config_value(&truthy), "{truthy:?} is true");
        }
        for falsy in [
            json!(false),
            json!(null),
            json!("Off"),
            json!(" none "),
            json!("n"),
            json!("disabled"),
            json!("2"),
            json!([]),
            json!({}),
        ] {
            assert!(!is_truthy_config_value(&falsy), "{falsy:?} is false");
        }
    }

    #[test]
    fn a_broken_file_that_set_the_key_off_still_opts_out() {
        let healthy = b"model: m\nauth:\n  inherit_default_logins: false\n";
        assert!(broken_config_may_opt_out(healthy, false));
        // A file that never set the key changes nothing.
        assert!(!broken_config_may_opt_out(b"model: m\n", false));
        // The key set true changes nothing either.
        assert!(!broken_config_may_opt_out(
            b"auth:\n  inherit_default_logins: true\n",
            false
        ));
        // A full-line comment is not a setting.
        assert!(!broken_config_may_opt_out(
            b"# inherit_default_logins: false\n",
            false
        ));
        // A trailing comment cannot change the reading.
        assert!(broken_config_may_opt_out(
            b"inherit_default_logins: false # keep own logins\n",
            false
        ));
        // A YAML writer's quotes are not part of the value: both quote styles
        // still opt out, and a quoted `true` still keeps the fallback on.
        assert!(broken_config_may_opt_out(
            b"auth:\n  inherit_default_logins: \"false\"\n",
            false
        ));
        assert!(broken_config_may_opt_out(
            b"auth:\n  inherit_default_logins: 'false'\n",
            false
        ));
        assert!(!broken_config_may_opt_out(
            b"auth:\n  inherit_default_logins: \"true\"\n",
            false
        ));
        // A UTF-16 file a Windows editor saved is read through its BOM.
        let mut utf16: Vec<u8> = vec![0xff, 0xfe];
        for unit in "auth:\n  inherit_default_logins: false\n".encode_utf16() {
            utf16.extend_from_slice(&unit.to_le_bytes());
        }
        assert!(broken_config_may_opt_out(&utf16, false));
        // Invalid UTF-8 is scanned lossily: a key readable around the damage
        // still opts out, and bytes with no key never do.
        assert!(!broken_config_may_opt_out(&[0x80, 0x81, 0x82], true));
        let mut damaged = vec![0x80];
        damaged.extend_from_slice(b"auth:\n  inherit_default_logins: false\n");
        damaged.push(0x81);
        assert!(broken_config_may_opt_out(&damaged, false));
        assert!(broken_config_may_opt_out(b"", true));
    }
}
