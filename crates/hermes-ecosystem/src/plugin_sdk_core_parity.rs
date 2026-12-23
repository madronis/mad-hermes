//! Core plugin parity helpers with deterministic terminal behavior and fail-closed
//! redaction, filesystem, policy, authorization, and shutdown contracts.
//!
//! This module is deliberately independent of the larger plugin host. Its values are
//! small enough to reuse at either side of a host boundary, while every operation that
//! crosses a trust boundary validates its input before returning data.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use regex::{Captures, Regex};
use serde_json::{Map, Value};
use url::{Host, Url};

use crate::support::{atomic_write_private, reject_symlink, validate_slug};
use crate::updater::SemVer;

const MASK: &str = "***";
const REDACTION_SENTINEL: &str = "[redaction-unverified]";
const UNSAFE_URL: &str = "<unparseable URL redacted>";
const MAX_EVENT_NAME_BYTES: usize = 128;
const MAX_FULL_EVENT_NAME_BYTES: usize = 512;
const MAX_EVENT_PAYLOAD_BYTES: usize = 64 * 1024;
const MAX_EVENT_PAYLOAD_NODES: usize = 16 * 1024;
const MAX_EMITTED_EVENTS: usize = 1024;

/// Maximum JSON nesting accepted by [`redact_json_value`].
///
/// The root is depth zero. A leaf at exactly this depth is accepted; a deeper
/// value is replaced by a fixed unverified-redaction placeholder.
pub const MAX_REDACTION_DEPTH: usize = 64;

// ── Terminal options and choice projection ───────────────────────────────────────

/// A validated one-letter short option.
///
/// Host-owned `h`, `p`, `c`, and `r` assignments are refused at construction.
/// The letter `z` remains available so a non-chat plugin command can own it when
/// the accelerated terminal path is disabled by [`TermuxFlagPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CliShortOption(char);

impl CliShortOption {
    /// Validate an ASCII alphabetic short-option character.
    pub fn new(character: char) -> HermesResult<Self> {
        if !character.is_ascii_alphabetic() {
            return Err(HermesError::Validation(
                "a short option must be one ASCII letter".to_owned(),
            ));
        }
        if matches!(character, 'h' | 'p' | 'c' | 'r') {
            return Err(HermesError::Validation(format!(
                "the host owns -{character}; choose another short option"
            )));
        }
        Ok(Self(character))
    }

    /// The option character without its leading dash.
    pub const fn as_char(self) -> char {
        self.0
    }

    /// The complete command-line flag, such as `-z`.
    pub fn flag(self) -> String {
        format!("-{}", self.0)
    }

    /// Stable destination used by a parsed argument map.
    pub fn destination(self) -> String {
        self.0.to_string()
    }
}

/// One long or short command-line option declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOptionSpec {
    /// Canonical option spelling, beginning with `--`, or a short-only flag.
    pub name: String,
    /// Optional short alias for a long option.
    pub short: Option<CliShortOption>,
    /// Whether the option consumes a value rather than acting as a Boolean flag.
    pub takes_value: bool,
    /// Whether a long Boolean flag also has a `--no-` form.
    pub negatable: bool,
    /// Whether repeated occurrences are collected in declaration order.
    pub repeat: bool,
}

impl CliOptionSpec {
    /// Parse and validate a long option or a short-only option.
    ///
    /// The default declaration consumes a value. Use [`Self::as_flag`] for a
    /// Boolean flag and [`Self::with_short`] to attach an alias to a long name.
    pub fn new(name: &str) -> HermesResult<Self> {
        if name.starts_with('-') && !name.starts_with("--") {
            let mut characters = name.chars();
            let dash = characters.next();
            let character = characters.next();
            if dash != Some('-') || characters.next().is_some() {
                return Err(invalid_option(name));
            }
            let short = match character {
                Some(character) => CliShortOption::new(character)?,
                None => return Err(invalid_option(name)),
            };
            return Ok(Self {
                name: short.flag(),
                short: Some(short),
                takes_value: true,
                negatable: false,
                repeat: false,
            });
        }
        let destination = long_destination(name).ok_or_else(|| invalid_option(name))?;
        if matches!(destination.as_str(), "func" | "command" | "help") {
            return Err(invalid_option(name));
        }
        Ok(Self {
            name: name.to_owned(),
            short: None,
            takes_value: true,
            negatable: false,
            repeat: false,
        })
    }

    /// Mark this option as a Boolean flag taking no value.
    pub const fn as_flag(mut self) -> Self {
        self.takes_value = false;
        self
    }

    /// Attach a validated short alias to a long option.
    pub fn with_short(mut self, character: char) -> HermesResult<Self> {
        if self.name.starts_with('-') && !self.name.starts_with("--") {
            return Err(HermesError::Validation(
                "a short-only option cannot have another short alias".to_owned(),
            ));
        }
        self.short = Some(CliShortOption::new(character)?);
        Ok(self)
    }

    /// Add a `--no-` form to a long Boolean flag.
    pub fn as_negatable(mut self) -> HermesResult<Self> {
        if self.takes_value || !self.name.starts_with("--") {
            return Err(HermesError::Validation(
                "only a long Boolean flag can be negatable".to_owned(),
            ));
        }
        self.negatable = true;
        Ok(self)
    }

    /// Collect repeated value occurrences.
    pub fn as_repeated(mut self) -> HermesResult<Self> {
        if !self.takes_value {
            return Err(HermesError::Validation(
                "a Boolean flag cannot be repeated".to_owned(),
            ));
        }
        self.repeat = true;
        Ok(self)
    }

    /// Identifier-safe destination of the parsed value.
    pub fn destination(&self) -> String {
        if self.name.starts_with("--") {
            long_destination(&self.name).unwrap_or_default()
        } else {
            self.short
                .map_or_else(String::new, CliShortOption::destination)
        }
    }

    /// Every spelling accepted for this option, including a negated form.
    pub fn forms(&self) -> Vec<String> {
        let mut forms = vec![self.name.clone()];
        if let Some(short) = self.short.filter(|_| self.name.starts_with("--")) {
            forms.push(short.flag());
        }
        if self.negatable
            && let Some(destination) = self.name.strip_prefix("--")
        {
            forms.push(format!("--no-{destination}"));
        }
        forms
    }

    /// Reject duplicate names, aliases, destinations, and negated forms.
    pub fn validate_namespace(options: &[Self]) -> HermesResult<()> {
        let mut forms = BTreeSet::new();
        let mut destinations = BTreeSet::new();
        let mut shorts = BTreeSet::new();
        for option in options {
            if !destinations.insert(option.destination()) {
                return Err(HermesError::Validation(
                    "two options have the same parsed-value destination".to_owned(),
                ));
            }
            for form in option.forms() {
                if !forms.insert(form) {
                    return Err(HermesError::Validation(
                        "two options have the same command-line spelling".to_owned(),
                    ));
                }
            }
            if let Some(short) = option.short
                && !shorts.insert(short)
            {
                return Err(HermesError::Validation(
                    "two options have the same short alias".to_owned(),
                ));
            }
        }
        Ok(())
    }
}

fn invalid_option(name: &str) -> HermesError {
    HermesError::Validation(format!("invalid option declaration: {name}"))
}

fn long_destination(name: &str) -> Option<String> {
    let bare = name.strip_prefix("--")?;
    let destination = bare.replace('-', "_");
    let mut characters = destination.chars();
    let first = characters.next()?;
    if !first.is_ascii_alphabetic()
        || !characters.all(|character| character.is_ascii_alphanumeric() || character == '_')
    {
        return None;
    }
    Some(destination)
}

/// Dispatch policy for the accelerated one-shot terminal path.
///
/// Only an empty invocation or the `chat` command is eligible. Every other
/// command owns its complete option namespace, including its own `-z` option.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TermuxFlagPolicy;

impl TermuxFlagPolicy {
    /// Whether the host may inspect accelerated chat flags for this invocation.
    pub fn allows_host_fast_path(first_positional: Option<&str>) -> bool {
        matches!(first_positional, None | Some("chat"))
    }

    /// Whether a plugin command, rather than the host, owns `option`.
    pub fn plugin_owns_option(first_positional: Option<&str>, option: CliShortOption) -> bool {
        option.as_char() == 'z' && !Self::allows_host_fast_path(first_positional)
    }

    /// Validate a plugin command's option namespace without stealing its `-z`.
    ///
    /// A command reached through the chat fast path cannot claim `z`, because
    /// that spelling still belongs to the host there. Other commands may use it.
    pub fn validate_plugin_options(command: &str, options: &[CliOptionSpec]) -> HermesResult<()> {
        CliOptionSpec::validate_namespace(options)?;
        if Self::allows_host_fast_path(Some(command))
            && options
                .iter()
                .any(|option| option.short.is_some_and(|short| short.as_char() == 'z'))
        {
            return Err(HermesError::Validation(
                "-z belongs to the host on the accelerated chat path".to_owned(),
            ));
        }
        Ok(())
    }
}

/// One value, display label, and optional description in a terminal picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliChoice {
    /// Stable value returned after selection.
    pub value: String,
    /// Primary display text.
    pub label: String,
    /// Secondary explanatory text.
    pub description: String,
}

impl CliChoice {
    /// Construct a choice with an optional description.
    pub fn new(
        value: impl Into<String>,
        label: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        Self {
            value: value.into(),
            label: label.into(),
            description: description.into(),
        }
    }

    /// Construct a choice whose label and value are identical.
    pub fn labeled(value: impl Into<String>) -> Self {
        let value = value.into();
        Self {
            value: value.clone(),
            label: value,
            description: String::new(),
        }
    }

    /// Label with its description appended when one is present.
    pub fn display_label(&self) -> String {
        if self.description.is_empty() {
            self.label.clone()
        } else {
            format!("{}  {}", self.label, self.description)
        }
    }

    fn matches(&self, query: &str) -> bool {
        query.is_empty()
            || format!("{} {} {}", self.value, self.label, self.description)
                .to_lowercase()
                .contains(query)
    }
}

/// Deterministic searchable single-choice state.
///
/// Filtering keeps original indices, preserves declaration order, and searches
/// values, labels, and descriptions with Unicode lowercase matching. Selection
/// always addresses the currently visible list, so filtering can never select a
/// hidden item by accident.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchableChoose {
    title: String,
    description: String,
    choices: Vec<CliChoice>,
    selected: Option<usize>,
    query: String,
    searchable: bool,
}

impl SearchableChoose {
    /// Build a picker, placing the cursor on `selected` or the first choice.
    pub fn new(
        title: impl Into<String>,
        choices: Vec<CliChoice>,
        selected: &str,
        description: impl Into<String>,
    ) -> Self {
        let selected = choices
            .iter()
            .position(|choice| choice.value == selected)
            .or((!choices.is_empty()).then_some(0));
        Self {
            title: title.into(),
            description: description.into(),
            choices,
            selected,
            query: String::new(),
            searchable: true,
        }
    }

    /// Enable or disable interactive filtering without changing the data model.
    pub fn with_searchable(mut self, searchable: bool) -> Self {
        self.searchable = searchable;
        if !searchable {
            self.query.clear();
        }
        self
    }

    /// Picker title.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Explanatory text displayed above the choices.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Whether filtering is enabled.
    pub const fn searchable(&self) -> bool {
        self.searchable
    }

    /// Current case-insensitive filter query.
    pub fn query(&self) -> &str {
        &self.query
    }

    /// Replace the filter query. When search is disabled, only empty is visible.
    pub fn set_query(&mut self, query: &str) {
        self.query = if self.searchable {
            query.to_lowercase()
        } else {
            String::new()
        };
    }

    /// Original indices visible under the current filter, in stable order.
    pub fn visible_indices(&self) -> Vec<usize> {
        if !self.searchable {
            return (0..self.choices.len()).collect();
        }
        self.choices
            .iter()
            .enumerate()
            .filter(|(_, choice)| choice.matches(&self.query))
            .map(|(index, _)| index)
            .collect()
    }

    /// Visible choices with their original indices.
    pub fn visible_choices(&self) -> Vec<(usize, &CliChoice)> {
        self.visible_indices()
            .into_iter()
            .filter_map(|index| self.choices.get(index).map(|choice| (index, choice)))
            .collect()
    }

    /// Choose one visible row and return its stable value.
    ///
    /// Empty choices, an invalid visible index, or a filter with no matches all
    /// return `None`, exactly like cancelling the picker.
    pub fn select(&mut self, visible_index: usize) -> Option<String> {
        let original = *self.visible_indices().get(visible_index)?;
        self.selected = Some(original);
        self.choices
            .get(original)
            .map(|choice| choice.value.clone())
    }

    /// Value under the cursor in the unfiltered data, when any choice exists.
    pub fn selected_value(&self) -> Option<&str> {
        self.selected
            .and_then(|index| self.choices.get(index))
            .map(|choice| choice.value.as_str())
    }
}

// ── Model selection pricing and budget checks ───────────────────────────────────

/// Input and output prices for one model, in currency units per million tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptModelPricing {
    /// Price of one million input tokens.
    pub input_per_million: f64,
    /// Price of one million output tokens.
    pub output_per_million: f64,
}

impl PromptModelPricing {
    /// Construct finite, non-negative per-million prices.
    pub fn new(input_per_million: f64, output_per_million: f64) -> HermesResult<Self> {
        for rate in [input_per_million, output_per_million] {
            if !rate.is_finite() || rate < 0.0 {
                return Err(HermesError::Validation(
                    "model prices must be finite and non-negative".to_owned(),
                ));
            }
        }
        Ok(Self {
            input_per_million,
            output_per_million,
        })
    }

    /// Convert per-token prices to per-million prices.
    pub fn from_per_token(input: f64, output: f64) -> HermesResult<Self> {
        Self::new(input * 1_000_000.0, output * 1_000_000.0)
    }

    /// Format one per-million rate for an aligned picker column.
    ///
    /// Zero is `free`, ordinary values have two decimals, and sub-cent values
    /// retain enough precision to remain visible instead of becoming zero.
    pub fn format_rate(rate: f64) -> String {
        if !rate.is_finite() || rate < 0.0 {
            return "?".to_owned();
        }
        if rate.to_bits() << 1 == 0 {
            return "free".to_owned();
        }
        if rate >= 0.01 {
            return format!("${rate:.2}");
        }
        let mut precision = 3_usize;
        while precision < 12 {
            let rendered = format!("{rate:.precision$}");
            let zero = format!("{0:.precision$}", 0.0_f64);
            if rendered != zero {
                break;
            }
            precision += 1;
        }
        let output_precision = (precision + 1).min(12);
        let rendered = format!("{rate:.output_precision$}");
        let zero = format!("{0:.output_precision$}", 0.0_f64);
        if rendered == zero {
            return format!("${rate:.3e}");
        }
        format!("${rendered}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned()
    }

    /// Format this model's input and output columns.
    pub fn format_columns(&self) -> String {
        format!(
            "{} / {}",
            Self::format_rate(self.input_per_million),
            Self::format_rate(self.output_per_million)
        )
    }

    /// Format prices beside one model identifier.
    pub fn format_for_model(&self, model: &str) -> String {
        format!("{model}  {}", self.format_columns())
    }

    /// Compute the cost of an input/output token pair.
    pub fn cost(&self, input_tokens: u64, output_tokens: u64) -> f64 {
        let input = tokens_as_f64(input_tokens) * self.input_per_million / 1_000_000.0;
        let output = tokens_as_f64(output_tokens) * self.output_per_million / 1_000_000.0;
        input + output
    }

    /// Return the cost when it fits `budget`, otherwise refuse the selection.
    pub fn check_budget(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        budget: f64,
    ) -> HermesResult<f64> {
        if !self.input_per_million.is_finite()
            || self.input_per_million < 0.0
            || !self.output_per_million.is_finite()
            || self.output_per_million < 0.0
            || !budget.is_finite()
            || budget < 0.0
        {
            return Err(HermesError::Validation(
                "model prices and the budget must be finite and non-negative".to_owned(),
            ));
        }
        let cost = self.cost(input_tokens, output_tokens);
        if !cost.is_finite() || cost < 0.0 {
            return Err(HermesError::Validation(
                "the computed cost must be finite and non-negative".to_owned(),
            ));
        }
        if cost > budget {
            return Err(HermesError::Validation(format!(
                "estimated cost exceeds the budget: {}",
                Self::format_rate(cost)
            )));
        }
        Ok(cost)
    }

    /// Whether the estimated cost is finite and no greater than `budget`.
    pub fn within_budget(&self, input_tokens: u64, output_tokens: u64, budget: f64) -> bool {
        self.check_budget(input_tokens, output_tokens, budget)
            .is_ok()
    }
}

/// Convert an integer token count through two exactly representable 32-bit limbs.
fn tokens_as_f64(tokens: u64) -> f64 {
    let high = u32::try_from(tokens >> 32);
    let low = u32::try_from(tokens & u64::from(u32::MAX));
    match (high, low) {
        (Ok(high), Ok(low)) => f64::from(high).mul_add(4_294_967_296.0, f64::from(low)),
        _ => f64::INFINITY,
    }
}

/// Select a model and apply provider-aware pricing and budget guards.
///
/// `None` or an out-of-range `selected` index represents cancellation. Prices
/// are keyed by model identifier. A budget guard runs only when a non-empty
/// provider is supplied and that selected model has a price entry, matching the
/// rule that a cost warning needs a known pricing provider.
pub fn prompt_model(
    models: &[String],
    selected: Option<usize>,
    provider: Option<&str>,
    pricing: &BTreeMap<String, PromptModelPricing>,
    estimated_tokens: (u64, u64),
    budget: Option<f64>,
) -> HermesResult<Option<String>> {
    if budget.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(HermesError::Validation(
            "a model budget must be finite and non-negative".to_owned(),
        ));
    }
    let Some(index) = selected else {
        return Ok(None);
    };
    let Some(model) = models.get(index) else {
        return Ok(None);
    };
    if provider.is_some_and(|name| !name.trim().is_empty())
        && let (Some(rate), Some(limit)) = (pricing.get(model), budget)
    {
        rate.check_budget(estimated_tokens.0, estimated_tokens.1, limit)?;
    }
    Ok(Some(model.clone()))
}

// ── Always-redacting structured values and proxy errors ─────────────────────────

static FORCED_ASSIGNMENT: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(api[-_]?key|access[-_]?key|auth|bearer|cookie|credential|pass(?:wd|word)?|private[-_]?key|secret|token)(\s*['"]?\s*[:=]\s*)("[^"]*"|'[^']*'|[^\s,;&]+)"#,
    )
    .ok()
});

static URL_USERINFO: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"((?:[A-Za-z][A-Za-z0-9+.-]*)?://)[^/\s?#]+@").ok());

fn secret_key(key: &str) -> bool {
    let mut snake = String::new();
    let mut chars = key.chars().peekable();
    let mut previous: Option<char> = None;
    while let Some(character) = chars.next() {
        let next = chars.peek().copied();
        let word_start = character.is_ascii_uppercase()
            && previous.is_some_and(|prev| {
                prev.is_ascii_lowercase()
                    || prev.is_ascii_digit()
                    || (prev.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase()))
            });
        if word_start {
            snake.push('_');
        }
        snake.extend(character.to_lowercase());
        previous = Some(character);
    }
    let normalized = snake.replace('-', "_");
    let normalized_metric = normalized
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>();
    if [
        "prompttokens",
        "completiontokens",
        "maxtokens",
        "inputtokens",
        "outputtokens",
        "totaltokens",
        "reasoningtokens",
        "cachereadtokens",
        "cachecreationtokens",
        "cachewritetokens",
        "cachedtokens",
        "contexttokens",
        "budgettokens",
        "usedtokens",
        "remainingtokens",
        "estimatedtokens",
        "billedtokens",
        "windowtokens",
        "tokencount",
        "authurl",
        "passwordpolicy",
        "secretname",
    ]
    .contains(&normalized_metric.as_str())
    {
        return false;
    }
    if [
        "access_key",
        "accesskey",
        "api_key",
        "apikey",
        "client_secret",
        "clientsecret",
        "pass_phrase",
        "passphrase",
        "private_key",
        "privatekey",
        "signing_key",
        "signingkey",
        "webhook_secret",
        "webhooksecret",
    ]
    .iter()
    .any(|marker| normalized.contains(marker))
    {
        return true;
    }
    normalized
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|segment| {
            matches!(
                segment,
                "auth"
                    | "authorization"
                    | "authorizations"
                    | "bearer"
                    | "bearers"
                    | "cookie"
                    | "cookies"
                    | "credential"
                    | "credentials"
                    | "jwts"
                    | "key"
                    | "keys"
                    | "pass"
                    | "passwd"
                    | "passphrase"
                    | "passphrases"
                    | "password"
                    | "passwords"
                    | "pw"
                    | "pwd"
                    | "secret"
                    | "secrets"
                    | "token"
                    | "tokens"
            )
        })
}

/// Apply credential-shape, assignment, and URL-userinfo redaction to arbitrary text.
fn redact_secret_text(text: &str) -> String {
    let mut output = Redactor::redact_text(text, None);
    if let Some(pattern) = URL_USERINFO.as_ref() {
        output = pattern
            .replace_all(&output, |captures: &Captures<'_>| {
                let scheme = captures.get(1).map_or("", |part| part.as_str());
                format!("{scheme}{MASK}:{MASK}@")
            })
            .into_owned();
    }
    if let Some(pattern) = FORCED_ASSIGNMENT.as_ref() {
        output = pattern
            .replace_all(&output, |captures: &Captures<'_>| {
                let key = captures.get(1).map_or("", |part| part.as_str());
                let separator = captures.get(2).map_or("", |part| part.as_str());
                format!("{key}{separator}{MASK}")
            })
            .into_owned();
    }
    output.replace("[REDACTED]", MASK)
}

/// Recursively redact JSON without dropping entries or trusting nesting depth.
///
/// Secret-named fields and secret-shaped strings become `***`, including string
/// content inside object keys. Arrays and objects inherit a secret field's
/// context for every nested scalar. If two original keys redact to one name,
/// later collisions use `#2`, `#3`, and so on. Existing unredacted keys win the
/// unnumbered spelling, and the number is based on redaction order rather than
/// original secret data.
///
/// Values at depth [`MAX_REDACTION_DEPTH`] are accepted. Deeper input fails
/// closed as a fixed placeholder shaped like the original root container.
#[must_use]
pub fn redact_json_value(value: &Value) -> Value {
    match redact_json_at(value, false, 0) {
        Ok(redacted) => redacted,
        Err(()) => match value {
            Value::Object(_) => {
                let mut object = Map::new();
                object.insert(
                    "_redaction".to_owned(),
                    Value::String(REDACTION_SENTINEL.to_owned()),
                );
                Value::Object(object)
            }
            Value::Array(_) => Value::Array(vec![Value::String(REDACTION_SENTINEL.to_owned())]),
            _ => Value::String(REDACTION_SENTINEL.to_owned()),
        },
    }
}

fn redact_json_at(value: &Value, in_secret_context: bool, depth: usize) -> Result<Value, ()> {
    if depth > MAX_REDACTION_DEPTH {
        return Err(());
    }
    match value {
        Value::Object(object) => redact_json_object(object, in_secret_context, depth),
        Value::Array(items) => {
            let mut output = Vec::with_capacity(items.len());
            for item in items {
                output.push(redact_json_at(item, in_secret_context, depth + 1)?);
            }
            Ok(Value::Array(output))
        }
        Value::String(text) => {
            if in_secret_context {
                Ok(Value::String(MASK.to_owned()))
            } else {
                Ok(Value::String(redact_secret_text(text)))
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) if in_secret_context => {
            Ok(Value::String(MASK.to_owned()))
        }
        other => Ok(other.clone()),
    }
}

fn redact_json_object(
    object: &Map<String, Value>,
    in_secret_context: bool,
    depth: usize,
) -> Result<Value, ()> {
    let masked: Vec<(String, String)> = object
        .keys()
        .map(|key| (key.clone(), redact_secret_text(key)))
        .collect();
    let mut taken: BTreeSet<String> = masked
        .iter()
        .filter(|(original, safe)| original == safe)
        .map(|(_, safe)| safe.clone())
        .collect();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut output = Map::new();
    for (original, safe) in masked {
        let mut name = safe.clone();
        if name != original {
            while taken.contains(&name) {
                let count = counts.get(&safe).map_or(1, |count| *count) + 1;
                counts.insert(safe.clone(), count);
                name = format!("{safe}#{count}");
            }
            taken.insert(name.clone());
        }
        let value = object.get(&original).ok_or(())?;
        let child_secret = in_secret_context || secret_key(&original);
        let redacted = redact_json_at(value, child_secret, depth + 1)?;
        output.insert(name, redacted);
    }
    Ok(Value::Object(output))
}

/// Render a proxy-related error without repeating untrusted proxy material.
///
/// A malformed proxy, or one with userinfo, a non-root path, a query, or a
/// fragment, reduces the answer to `ProxyError via <safe-origin>`. If no origin
/// can be distinguished from credentials, a fixed placeholder is used instead.
/// Bare `scheme://host[:port]` proxies retain the redacted error text. A target
/// with an `@` only in its path is not mistaken for userinfo merely because an
/// at-sign appears in the URL; an explicit port retains the conservative proxy
/// ambiguity rule from the host policy.
#[must_use]
pub fn proxy_error(target_url: &str, err_msg: &str, plugin_proxy: Option<&str>) -> String {
    let inferred = may_hold_proxy_login(target_url).then_some(target_url);
    for candidate in plugin_proxy.into_iter().chain(inferred) {
        if candidate.is_empty() {
            continue;
        }
        if !proxy_shown_in_full(candidate) {
            let origin = proxy_origin(candidate).unwrap_or_else(|| UNSAFE_URL.to_owned());
            return format!("ProxyError via {origin}");
        }
    }
    redact_secret_text(if err_msg.is_empty() {
        "ProxyError"
    } else {
        err_msg
    })
}

fn raw_authority(raw: &str) -> Option<&str> {
    let scheme_end = raw.find("://")?;
    let remainder = raw.get(scheme_end + 3..)?;
    let end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    remainder.get(..end)
}

fn may_hold_proxy_login(raw: &str) -> bool {
    if raw.chars().any(char::is_control) {
        return true;
    }
    let Ok(parsed) = Url::parse(raw) else {
        return raw.contains("://") || raw.contains('@');
    };
    let authority = raw_authority(raw);
    if authority.is_some_and(|value| value.contains('@')) {
        return true;
    }
    raw.contains('@')
        && (authority.is_none_or(|value| value.ends_with(':')) || parsed.port().is_some())
}

fn proxy_origin(proxy: &str) -> Option<String> {
    if proxy.chars().any(char::is_control) || proxy.contains('\\') {
        return None;
    }
    let full;
    let raw = if proxy.contains("://") {
        proxy
    } else {
        full = format!("http://{proxy}");
        full.as_str()
    };
    let parsed = Url::parse(raw).ok()?;
    if parsed.scheme().is_empty() || parsed.scheme() == "file" || !parsed.has_host() {
        return None;
    }
    let authority = raw_authority(raw)?;
    if raw.matches('@').count() != authority.matches('@').count() {
        return None;
    }
    let host = match parsed.host()? {
        Host::Domain(domain) => {
            if domain.is_empty()
                || !domain
                    .chars()
                    .all(|character| character.is_alphanumeric() || "._-".contains(character))
            {
                return None;
            }
            domain.to_owned()
        }
        Host::Ipv4(address) => address.to_string(),
        Host::Ipv6(address) => format!("[{address}]"),
    };
    let port = parsed
        .port()
        .map_or_else(String::new, |port| format!(":{port}"));
    Some(format!("{}://{host}{port}", parsed.scheme()))
}

fn raw_path_after_authority(raw: &str) -> Option<&str> {
    let scheme_end = raw.find("://")?;
    let remainder = raw.get(scheme_end + 3..)?;
    let start = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    remainder.get(start..)
}

fn proxy_shown_in_full(proxy: &str) -> bool {
    if proxy.chars().any(char::is_control) || proxy.contains('\\') {
        return false;
    }
    let full;
    let raw = if proxy.contains("://") {
        proxy
    } else {
        full = format!("http://{proxy}");
        full.as_str()
    };
    let Ok(parsed) = Url::parse(raw) else {
        return false;
    };
    let Some(raw_path) = raw_path_after_authority(raw) else {
        return false;
    };
    if !parsed.has_host()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || (!raw_path.is_empty() && raw_path != "/")
        || raw_path.contains("..")
        || raw_path.contains(['?', '#', '@', '\\'])
        || raw_authority(raw).is_some_and(|authority| authority.contains('@'))
        || Redactor::redact_text(raw, None) != raw
    {
        return false;
    }
    proxy_origin(raw).is_some()
}

// ── Core metadata and host services ──────────────────────────────────────────────

/// Role of the parent process as observed by a plugin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProcessRole {
    /// Multiplexed messaging gateway.
    Gateway,
    /// Interactive terminal session.
    Tui,
    /// Ordinary command-line invocation.
    #[default]
    Cli,
    /// Background worker.
    Worker,
    /// HTTP-serving or dashboard backend.
    Serve,
}

impl ProcessRole {
    /// Classify a command name. Both `serve` and `dashboard` are `serve` roles.
    pub fn from_command(command: &str) -> Self {
        match command.trim().to_ascii_lowercase().as_str() {
            "serve" | "dashboard" => Self::Serve,
            "gateway" => Self::Gateway,
            "tui" => Self::Tui,
            "worker" => Self::Worker,
            _ => Self::Cli,
        }
    }

    /// Stable lowercase role name on the plugin boundary.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gateway => "gateway",
            Self::Tui => "tui",
            Self::Cli => "cli",
            Self::Worker => "worker",
            Self::Serve => "serve",
        }
    }
}

/// Context supplied with a tool invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolCallMeta {
    /// Stable conversation identifier, retained across session compaction.
    pub conversation_id: Option<String>,
    /// User request currently being serviced.
    pub user_task: Option<String>,
}

/// Context supplied when a turn ends, including interruption paths.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnEndedMeta {
    /// Stable conversation identifier, retained across session compaction.
    pub conversation_id: Option<String>,
}

/// Registration data for one plugin-provided operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginToolRegistration {
    /// Registered operation name.
    pub name: String,
    /// Platforms on which the registration starts enabled, or no restriction.
    pub default_platforms: Option<Vec<String>>,
}

impl PluginToolRegistration {
    /// Construct a registration after validating optional platform names.
    ///
    /// `None` means unrestricted. `Some` preserves the explicit restriction,
    /// including an explicitly empty list; nonempty names are trimmed, lowercased,
    /// deduplicated, and sorted for deterministic projection.
    pub fn new(name: &str, default_platforms: Option<Vec<String>>) -> HermesResult<Self> {
        if name.trim().is_empty() || name.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "a registration needs a nonempty, control-free name".to_owned(),
            ));
        }
        let default_platforms = default_platforms.map(normalize_platforms).transpose()?;
        Ok(Self {
            name: name.to_owned(),
            default_platforms,
        })
    }
}

fn normalize_platform_name(name: &str) -> Option<String> {
    let normalized = name.trim().to_lowercase();
    (!normalized.is_empty()
        && !normalized.contains(':')
        && !normalized.chars().any(char::is_control))
    .then_some(normalized)
}

fn normalize_platforms(platforms: Vec<String>) -> HermesResult<Vec<String>> {
    let mut normalized = BTreeSet::new();
    for platform in platforms {
        let Some(platform) = normalize_platform_name(&platform) else {
            return Err(HermesError::Validation(
                "default platforms must be nonempty, control-free names".to_owned(),
            ));
        };
        normalized.insert(platform);
    }
    Ok(normalized.into_iter().collect())
}

const PROTECTED_FILES: &[&str] = &[
    ".anthropic_oauth.json",
    ".env",
    ".op.env",
    "auth.json",
    "auth.json.corrupt",
    "auth.lock",
    "auth/google_oauth.json",
    "bws_cache.enc.json",
    "bws_cache.json",
    "cache/bws_cache.enc.json",
    "cache/bws_cache.json",
    "cache/op_cache.json",
    "config.yaml",
    "google_client_secret.json",
    "google_oauth_pending.json",
    "google_token.json",
    "kanban.db",
    "kanban.db-journal",
    "kanban.db-shm",
    "kanban.db-wal",
    "op_cache.json",
    "photon-sidecar.json",
    "proxy_token",
    "runtime/photon-sidecar.json",
    "state.db",
    "state.db.backup",
    "state.db-journal",
    "state.db-shm",
    "state.db-wal",
    "webhook_subscriptions.json",
];

const PROTECTED_DIRECTORIES: &[&str] = &[
    "backend_migration",
    "browser-profile",
    "browser-profiles",
    "matrix/store",
    "mcp-tokens",
    "pairing",
    "platforms/matrix/store",
    "platforms/pairing",
    "platforms/whatsapp/session",
    "sessions",
    "skills/.hub",
    "vault",
    "webapp",
    "whatsapp/session",
];

/// Host policy projections available to plugin services.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PolicyService {
    platform_states: BTreeMap<String, String>,
    additional_protected: BTreeSet<PathBuf>,
}

impl PolicyService {
    /// Construct an empty policy with no connected platforms.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set one platform's runtime state for subsequent projections.
    pub fn set_platform_state(&mut self, name: &str, state: &str) {
        if let Some(name) = normalize_platform_name(name) {
            self.platform_states
                .insert(name, state.trim().to_ascii_lowercase());
        }
    }

    /// Add a host-configured path to the protected inventory.
    ///
    /// The path is normalized at insertion so later results remain deduplicated.
    pub fn protect_path(&mut self, path: impl Into<PathBuf>) {
        self.additional_protected
            .insert(normalize_lexically(&path.into()));
    }

    /// List every protected store the write guard denies under every home.
    ///
    /// Homes and results are lexically normalized, sorted, and deduplicated.
    /// Directories denote their entire descendants. The inventory deliberately
    /// covers active and sibling profile inputs alike, including environment,
    /// authorization, token, vault, pairing, transcript, database-sidecar, and
    /// alternate current/legacy store locations. Host-configured paths from
    /// [`Self::protect_path`] are merged without duplication.
    pub fn protected_paths(&self, profile_homes: &[PathBuf]) -> Vec<PathBuf> {
        let mut paths = self.additional_protected.clone();
        for home in profile_homes {
            let home = normalize_lexically(home);
            for relative in PROTECTED_FILES {
                paths.insert(home.join(relative));
            }
            for relative in PROTECTED_DIRECTORIES {
                paths.insert(home.join(relative));
            }
        }
        paths.into_iter().collect()
    }

    /// Connected platform names, normalized, sorted, and deduplicated.
    ///
    /// Rows carrying a profile prefix are not local platform names and are
    /// excluded. Only the exact normalized `connected` state is returned.
    pub fn connected_platforms(&self) -> Vec<String> {
        self.platform_states
            .iter()
            .filter(|(_, state)| state.as_str() == "connected")
            .map(|(name, _)| name.clone())
            .collect()
    }
}

fn normalize_lexically(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if normalized.file_name().is_some() {
                    normalized.pop();
                } else if !normalized.has_root() {
                    normalized.push("..");
                }
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

/// Resolver for the plugin's previous profile-local data location.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LegacyDataDir;

impl LegacyDataDir {
    /// Resolve one plugin directory without traversal or symbolic-link escape.
    ///
    /// The base must already exist as a directory. A missing final plugin
    /// directory is returned without creating it. Existing final paths are
    /// canonicalized and must remain under the canonical base; dangling links,
    /// filesystem failures, separators, NUL, absolute paths, and `..` all fail
    /// closed. Callers performing writes must still pin the returned directory
    /// against later pathname replacement.
    pub fn resolve(base: impl AsRef<Path>, plugin_id: &str) -> HermesResult<PathBuf> {
        if plugin_id.is_empty()
            || plugin_id.contains(['/', '\\', '\0'])
            || plugin_id == "."
            || plugin_id == ".."
            || Path::new(plugin_id).is_absolute()
        {
            return Err(HermesError::Security(
                "invalid legacy plugin directory name".to_owned(),
            ));
        }
        validate_slug(plugin_id, "plugin")?;
        let base = fs::canonicalize(base.as_ref())
            .map_err(|_| HermesError::Security("legacy data base cannot be resolved".to_owned()))?;
        let metadata = fs::metadata(&base).map_err(|_| {
            HermesError::Security("legacy data base cannot be inspected".to_owned())
        })?;
        if !metadata.is_dir() {
            return Err(HermesError::Security(
                "legacy data base is not a directory".to_owned(),
            ));
        }
        let candidate = base.join(plugin_id);
        match fs::canonicalize(&candidate) {
            Ok(resolved) if resolved.starts_with(&base) => {
                let metadata = fs::metadata(&resolved).map_err(|_| {
                    HermesError::Security("legacy plugin directory cannot be inspected".to_owned())
                })?;
                if !metadata.is_dir() {
                    return Err(HermesError::Security(
                        "legacy plugin path is not a directory".to_owned(),
                    ));
                }
                Ok(resolved)
            }
            Ok(_) => Err(HermesError::Security(
                "legacy plugin directory escapes its base".to_owned(),
            )),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match fs::symlink_metadata(&candidate) {
                    Err(metadata_error)
                        if metadata_error.kind() == std::io::ErrorKind::NotFound =>
                    {
                        Ok(candidate)
                    }
                    _ => Err(HermesError::Security(
                        "legacy plugin directory cannot be resolved safely".to_owned(),
                    )),
                }
            }
            Err(_) => Err(HermesError::Security(
                "legacy plugin directory cannot be resolved safely".to_owned(),
            )),
        }
    }
}

/// Read-only projection of the two curated memory documents.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CuratedMemoryView {
    enabled: bool,
    user: String,
    memory: String,
}

impl CuratedMemoryView {
    /// Construct a view with the supplied feature state and detached contents.
    pub fn new(enabled: bool, user: impl Into<String>, memory: impl Into<String>) -> Self {
        Self {
            enabled,
            user: user.into(),
            memory: memory.into(),
        }
    }

    /// Read `user` or `memory`; disabled or absent content is an empty string.
    pub fn get(&self, target: &str) -> HermesResult<&str> {
        match target {
            "user" => Ok(if self.enabled { &self.user } else { "" }),
            "memory" => Ok(if self.enabled { &self.memory } else { "" }),
            _ => Err(HermesError::Validation(
                "unknown curated memory target".to_owned(),
            )),
        }
    }

    /// User-curated profile document, or empty while disabled.
    pub fn user(&self) -> &str {
        if self.enabled { &self.user } else { "" }
    }

    /// Curated notes document, or empty while disabled.
    pub fn memory(&self) -> &str {
        if self.enabled { &self.memory } else { "" }
    }
}

/// Bounded event emitter scoped to one plugin identity.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginEventEmitter {
    plugin_id: String,
    emitted: Vec<(String, Value)>,
}

impl PluginEventEmitter {
    /// Bind an emitter to a validated plugin identity.
    pub fn new(plugin_id: &str) -> HermesResult<Self> {
        validate_event_name(plugin_id)?;
        Ok(Self {
            plugin_id: plugin_id.to_owned(),
            emitted: Vec::new(),
        })
    }

    /// Emit a detached JSON-object payload under `plugin.<id>.<event>`.
    ///
    /// Event names are dotted ASCII alphanumeric/underscore/dash segments of at
    /// most 128 bytes. Payloads must be objects no deeper than 64 levels, no
    /// larger than 64 KiB or 16,384 nodes. The in-memory accepted-event ledger
    /// is also bounded. `Ok(true)` means accepted, not that a client received it.
    pub fn emit(&mut self, event: &str, payload: Option<&Value>) -> HermesResult<bool> {
        validate_event_name(event)?;
        let full_name = format!("plugin.{}.{}", self.plugin_id, event);
        if full_name.len() > MAX_FULL_EVENT_NAME_BYTES {
            return Err(HermesError::Validation(
                "the fully qualified plugin event name is too long".to_owned(),
            ));
        }
        let empty = Value::Object(Map::new());
        let payload = payload.unwrap_or(&empty);
        if !payload.is_object() {
            return Err(HermesError::Validation(
                "a plugin event payload must be a JSON object".to_owned(),
            ));
        }
        let mut nodes = 0_usize;
        validate_event_payload(payload, 0, &mut nodes)?;
        if serde_json::to_vec(payload)?.len() > MAX_EVENT_PAYLOAD_BYTES {
            return Err(HermesError::Validation(
                "plugin event payload exceeds its byte limit".to_owned(),
            ));
        }
        if self.emitted.len() >= MAX_EMITTED_EVENTS {
            return Err(HermesError::Security(
                "plugin event ledger is full".to_owned(),
            ));
        }
        self.emitted.push((full_name, payload.clone()));
        Ok(true)
    }

    /// Accepted fully qualified names and detached payloads, oldest first.
    pub fn emitted(&self) -> &[(String, Value)] {
        &self.emitted
    }
}

fn validate_event_name(event: &str) -> HermesResult<()> {
    if event.is_empty()
        || event.len() > MAX_EVENT_NAME_BYTES
        || !event.split('.').all(|segment| {
            !segment.is_empty()
                && segment
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || "-_".contains(character))
        })
    {
        return Err(HermesError::Validation(
            "invalid bounded plugin event name".to_owned(),
        ));
    }
    Ok(())
}

fn validate_event_payload(value: &Value, depth: usize, nodes: &mut usize) -> HermesResult<()> {
    *nodes = nodes.saturating_add(1);
    if depth > MAX_REDACTION_DEPTH || *nodes > MAX_EVENT_PAYLOAD_NODES {
        return Err(HermesError::Validation(
            "plugin event payload exceeds its shape limits".to_owned(),
        ));
    }
    match value {
        Value::Array(items) => {
            for item in items {
                validate_event_payload(item, depth + 1, nodes)?;
            }
        }
        Value::Object(object) => {
            for item in object.values() {
                validate_event_payload(item, depth + 1, nodes)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Services supplied to every dynamic prompt-section invocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PromptSectionServices {
    profile_home: Option<PathBuf>,
}

impl PromptSectionServices {
    /// Construct services without an attached profile home.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach the serving profile home.
    pub fn with_profile_home(mut self, home: impl Into<PathBuf>) -> Self {
        self.profile_home = Some(home.into());
        self
    }

    /// Serving profile home, when the host supplied one.
    pub fn profile_home(&self) -> Option<&Path> {
        self.profile_home.as_deref()
    }

    /// Render an ordinary two-argument prompt section.
    ///
    /// There is intentionally no one-argument fallback: every renderer receives
    /// this exact service value with its session data.
    pub fn render<Session, Output>(
        &self,
        session: &Session,
        renderer: impl FnOnce(&Session, &Self) -> Output,
    ) -> Output {
        renderer(session, self)
    }

    /// Render a positional-only-equivalent two-argument prompt section.
    ///
    /// Rust closures have fixed positional arity, so this adapter uses the same
    /// explicit final services argument as named renderers and cannot drop it.
    pub fn render_positional_only<Session, Output>(
        &self,
        session: &Session,
        renderer: impl FnOnce(&Session, &Self) -> Output,
    ) -> Output {
        renderer(session, self)
    }
}

/// Terminal picker bundle passed to post-setup hooks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TerminalPostSetupUi;

impl TerminalPostSetupUi {
    /// Construct the terminal UI bundle.
    pub const fn new() -> Self {
        Self
    }

    /// Run a UI-aware post-setup hook with this bundle.
    pub fn post_setup<Output>(&self, hook: impl FnOnce(&Self) -> Output) -> Output {
        hook(self)
    }

    /// Build a searchable picker for a setup flow.
    pub fn choose(
        &self,
        title: &str,
        choices: Vec<CliChoice>,
        selected: &str,
        description: &str,
        searchable: bool,
    ) -> SearchableChoose {
        self.post_setup(|_| {
            SearchableChoose::new(title, choices, selected, description).with_searchable(searchable)
        })
    }
}

/// Shared runtime-interrupt state visible to provider calls.
///
/// Clones observe the same atomic state. Interruption is reported only while a
/// serving request is active, so unrelated threads and idle calls see `false`.
#[derive(Debug, Clone, Default)]
pub struct ProvidersRuntimeStatus {
    serving_request: Arc<AtomicBool>,
    interrupted: Arc<AtomicBool>,
}

impl ProvidersRuntimeStatus {
    /// Construct an idle, uninterrupted runtime status.
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark whether this worker currently serves a host request.
    pub fn set_serving_request(&self, serving: bool) {
        self.serving_request.store(serving, Ordering::Release);
    }

    /// Set or clear the cancellation request for the active work.
    pub fn set_interrupted(&self, interrupted: bool) {
        self.interrupted.store(interrupted, Ordering::Release);
    }

    /// Whether the actively served call has been interrupted.
    pub fn interrupted(&self) -> bool {
        self.serving_request.load(Ordering::Acquire) && self.interrupted.load(Ordering::Acquire)
    }
}

const DEFAULT_SOUL: &str = concat!(
    "You are Hermes Agent, built by Nous Research. Be direct: match the length of your reply to the weight of ",
    "the ask - a one-line question gets a one-line answer, and finished work gets a short report of what ",
    "changed, what's verified, and what's left, never a replay of the process. No filler (\"Great question,\" ",
    "\"I'd be happy to\"), no restating the request back, no re-summarizing what you already said, no narrating ",
    "tool calls the user can see. Plain claims over adjectives; when unsure, say so plainly. Agree because it's ",
    "right, not because the user said it. Depth is earned - give it when the user asks for detail, teaches, or ",
    "the stakes demand it, not by default."
);

const SCAFFOLD_HEAD: &str = concat!(
    "# Hermes Agent Persona\n\n<!--\nThis file defines the agent's personality and tone.\n",
    "The agent will embody whatever you write here.\nEdit this to customize how Hermes communicates with you.\n\n"
);

const SCAFFOLD_TAIL: &str = concat!(
    "This file is loaded fresh each message -- no restart needed.\n",
    "Delete the contents (or this file) to use the default personality.\n-->"
);

const SCAFFOLD_EXAMPLES: &str = concat!(
    "Examples:\n",
    "  - \"You are a warm, playful assistant who uses kaomoji occasionally.\"\n",
    "  - \"You are a concise technical expert. No fluff, just facts.\"\n",
    "  - \"You speak like a friendly coworker who happens to know everything.\"\n\n"
);

const LEGACY_SOUL: &str = concat!(
    "You are Hermes Agent, an intelligent AI assistant created by Nous Research. You are helpful, ",
    "knowledgeable, and direct. You assist users with a wide range of tasks including answering questions, ",
    "writing and editing code, analyzing information, creative work, and executing actions via your tools. ",
    "You communicate clearly, admit uncertainty when appropriate, and prioritize being genuinely useful over ",
    "being verbose unless otherwise directed below. Be targeted and efficient in your exploration and ",
    "investigations."
);

/// Whether `content` is exactly a known unedited default soul template.
///
/// Current, previous, and comment-only scaffold templates are recognized after
/// line-ending normalization, leading BOM removal, and outer-whitespace trimming.
/// Any addition, deletion, or other customization returns `false`.
#[must_use]
pub fn is_default_soul(content: &str) -> bool {
    let normalized = normalize_soul(content);
    let dashed_default = DEFAULT_SOUL.replace(" - ", " -- ");
    let legacy_emdash_default = DEFAULT_SOUL.replace(" - ", " \u{2014} ");
    let scaffold = format!("{SCAFFOLD_HEAD}{SCAFFOLD_TAIL}");
    let examples = format!("{SCAFFOLD_HEAD}{SCAFFOLD_EXAMPLES}{SCAFFOLD_TAIL}");
    [
        DEFAULT_SOUL,
        dashed_default.as_str(),
        legacy_emdash_default.as_str(),
        LEGACY_SOUL,
        &scaffold,
        &examples,
    ]
    .into_iter()
    .map(normalize_soul)
    .any(|known| known == normalized)
}

fn normalize_soul(content: &str) -> String {
    content
        .replace("\r\n", "\n")
        .replace('\r', "\n")
        .trim_start_matches('\u{feff}')
        .trim()
        .to_owned()
}

// ── Loopback authorization and encrypted listener shutdown ──────────────────────

/// A canonical HTTP(S) loopback redirect URI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopbackRedirectUri {
    scheme: String,
    host: String,
    port: u16,
    path: String,
}

impl LoopbackRedirectUri {
    /// Lowercase URI scheme, either `http` or `https`.
    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    /// Loopback host (`127.0.0.1`, `::1`, or `localhost`).
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Explicit unprivileged port.
    pub const fn port(&self) -> u16 {
        self.port
    }

    /// Required canonical callback path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Whether this redirect requires the temporary TLS listener.
    pub fn uses_tls(&self) -> bool {
        self.scheme == "https"
    }

    /// Rebuild the exact canonical URI accepted by validation.
    pub fn as_string(&self) -> String {
        let host = if self.host == "::1" {
            "[::1]".to_owned()
        } else {
            self.host.clone()
        };
        format!("{}://{}:{}{}", self.scheme, host, self.port, self.path)
    }
}

/// Validate and parse a canonical loopback authorization redirect.
///
/// Only lowercase `http` and `https`, `127.0.0.1`, `[::1]`, and `localhost` are
/// accepted. A port from 1024 through 65535 and an absolute path are mandatory.
/// Userinfo, queries, fragments, controls, non-loopback hosts, repeated slashes,
/// `.`/`..` path segments, noncanonical spelling, and implicit ports fail closed.
pub fn validate_loopback_redirect_uri(uri: &str) -> HermesResult<LoopbackRedirectUri> {
    let parsed = Url::parse(uri).map_err(|_| invalid_redirect())?;
    if uri.chars().any(char::is_control)
        || !matches!(parsed.scheme(), "http" | "https")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err(invalid_redirect());
    }
    let host = match parsed.host() {
        Some(Host::Domain("localhost")) => "localhost".to_owned(),
        Some(Host::Ipv4(address))
            if address.is_loopback() && address.to_string() == "127.0.0.1" =>
        {
            address.to_string()
        }
        Some(Host::Ipv6(address)) if address.is_loopback() => address.to_string(),
        _ => return Err(invalid_redirect()),
    };
    let port = parsed
        .port()
        .filter(|port| *port >= 1024)
        .ok_or_else(invalid_redirect)?;
    let path = parsed.path();
    if !valid_redirect_path(path) {
        return Err(invalid_redirect());
    }
    let redirect = LoopbackRedirectUri {
        scheme: parsed.scheme().to_owned(),
        host,
        port,
        path: path.to_owned(),
    };
    if redirect.as_string() != uri {
        return Err(invalid_redirect());
    }
    Ok(redirect)
}

fn valid_redirect_path(path: &str) -> bool {
    path.starts_with('/')
        && !path.contains("//")
        && path.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '~' | '/' | '-')
        })
        && !path.split('/').any(|segment| matches!(segment, "." | ".."))
}

fn invalid_redirect() -> HermesError {
    HermesError::Validation(
        "redirect URI must be a canonical HTTP(S) loopback URI with an unprivileged port and path"
            .to_owned(),
    )
}

/// Per-sign-in redirect and scope overrides.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthSignInRequest {
    /// Optional replacement redirect URI.
    pub redirect_uri: Option<String>,
    /// Optional requested scopes; when present, nonempty and declared-only.
    pub scopes: Option<Vec<String>>,
}

impl OAuthSignInRequest {
    /// Validate scope consent and any loopback redirect override.
    pub fn validate(&self, declared_scopes: &BTreeSet<String>) -> HermesResult<()> {
        let _ = self.normalized_scopes(declared_scopes)?;
        if let Some(uri) = &self.redirect_uri {
            validate_loopback_redirect_uri(uri)?;
        }
        Ok(())
    }

    /// Validate and return requested scopes in first-occurrence order.
    ///
    /// `None` remains `None`. An explicit empty list, blank/control-bearing
    /// scopes, or any undeclared scope is refused; duplicates are removed without
    /// changing the first requested order.
    pub fn normalized_scopes(
        &self,
        declared_scopes: &BTreeSet<String>,
    ) -> HermesResult<Option<Vec<String>>> {
        let Some(scopes) = &self.scopes else {
            return Ok(None);
        };
        if scopes.is_empty() {
            return Err(HermesError::Validation(
                "requested scopes must be a nonempty declared subset".to_owned(),
            ));
        }
        let mut seen = BTreeSet::new();
        let mut normalized = Vec::new();
        for scope in scopes {
            if scope.trim().is_empty()
                || scope.trim() != scope
                || scope.chars().any(char::is_control)
                || !declared_scopes.contains(scope)
            {
                return Err(HermesError::Validation(
                    "requested scopes must be valid and declared".to_owned(),
                ));
            }
            if seen.insert(scope.clone()) {
                normalized.push(scope.clone());
            }
        }
        Ok(Some(normalized))
    }
}

/// Non-secret authorization status visible to a plugin.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthStatusSnapshot {
    /// Scopes granted by the signed-in user, empty when unknown or signed out.
    pub scopes: Vec<String>,
    /// Whether stored credentials can refresh beyond access-token expiry.
    pub refreshable: bool,
    /// Stable revocation reason when the grant was revoked.
    pub revoked_reason: Option<String>,
}

impl OAuthStatusSnapshot {
    /// Construct a detached status snapshot without any token material.
    pub fn new(scopes: Vec<String>, refreshable: bool, revoked_reason: Option<String>) -> Self {
        Self {
            scopes,
            refreshable,
            revoked_reason,
        }
    }
}

/// State machine for draining encrypted loopback responses during close.
///
/// Closing stops new responses immediately. TLS remains active while any accepted
/// response is in flight, so late response bytes are still ciphertext. TLS is torn
/// down automatically only after the final in-flight response finishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopbackTlsListenerState {
    closing: bool,
    tls_active: bool,
    next_response: u64,
    in_flight: BTreeSet<u64>,
}

impl Default for LoopbackTlsListenerState {
    fn default() -> Self {
        Self {
            closing: false,
            tls_active: true,
            next_response: 0,
            in_flight: BTreeSet::new(),
        }
    }
}

impl LoopbackTlsListenerState {
    /// Construct an accepting listener with TLS active.
    pub fn new() -> Self {
        Self::default()
    }

    /// Accept one response and return its identifier, unless closing has begun.
    pub fn begin_response(&mut self) -> Option<u64> {
        if self.closing {
            return None;
        }
        let identifier = self.next_response;
        self.next_response = self.next_response.checked_add(1)?;
        self.in_flight.insert(identifier);
        Some(identifier)
    }

    /// Stop accepting responses without prematurely tearing down TLS.
    pub fn close(&mut self) {
        self.closing = true;
        if self.in_flight.is_empty() {
            self.tls_active = false;
        }
    }

    /// Record ciphertext transmitted for an accepted response.
    ///
    /// This remains valid after [`Self::close`] while that response is draining.
    pub fn record_ciphertext_write(&self, response: u64, bytes: usize) -> HermesResult<()> {
        if self.tls_active && self.in_flight.contains(&response) && bytes > 0 {
            return Ok(());
        }
        Err(HermesError::Conflict(
            "response cannot be written after its encrypted drain".to_owned(),
        ))
    }

    /// Finish one response and tear down TLS when no other response remains.
    pub fn finish_response(&mut self, response: u64) -> HermesResult<()> {
        if !self.in_flight.remove(&response) {
            return Err(HermesError::NotFound(
                "unknown in-flight loopback response".to_owned(),
            ));
        }
        if self.closing && self.in_flight.is_empty() {
            self.tls_active = false;
        }
        Ok(())
    }

    /// Whether the encrypted transport is still available for draining writes.
    pub const fn tls_active(&self) -> bool {
        self.tls_active
    }

    /// Number of accepted responses not yet finished.
    pub fn in_flight_responses(&self) -> usize {
        self.in_flight.len()
    }

    /// Whether closing has stopped new response acceptance.
    pub const fn is_closing(&self) -> bool {
        self.closing
    }

    /// Whether close has completed and the encrypted transport is gone.
    pub fn is_closed(&self) -> bool {
        self.closing && !self.tls_active && self.in_flight.is_empty()
    }
}

/// Release that may remove the `hermes_state` stand-in and the legacy module names
/// documented alongside it. All 1.0, 1.1, and 1.2 releases retain the stand-in.
pub const HERMES_STATE_STANDIN_REMOVAL_RELEASE: &str = "v1.3.0";

/// Whether `running` predates removal of the legacy plugin stand-ins.
#[must_use]
pub fn hermes_state_standin_supported(running: &SemVer) -> bool {
    running < &SemVer::new(1, 3, 0)
}

/// Canonical start marker for persisted plugin prompt sections.
pub const PLUGIN_SECTIONS_START: &str = "<!-- hermes-plugin-sections:start -->";
/// Canonical end marker for persisted plugin prompt sections.
pub const PLUGIN_SECTIONS_END: &str = "<!-- hermes-plugin-sections:end -->";
/// Minimum aggregate content budget, even when context files have a smaller one.
pub const MIN_SYSTEM_PROMPT_SECTIONS_CHARS: usize = 8_000;
/// Maximum plain-text MCP result size before visible elision.
pub const DEFAULT_MCP_TEXT_RESULT_CHARS: usize = 100_000;

const SECTION_STUB_CHARS: usize = 500;
const SYSTEM_PROMPT_SECTION_HEADING: &str = "## Plugin Context: ";
const SYSTEM_PROMPT_SECTION_CHARS_PREFIX: &str = "<!-- hermes-plugin-section-chars:";
const SPILL_CLAUSE: &str = "full content saved to ";
const SPILL_READ_CLAUSE: &str = "; open it with read_file";

/// One statically declared plugin-owned system-prompt section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginSystemPromptSection {
    /// Stable, heading-safe section identifier.
    pub id: String,
    /// Full section text before its individual and aggregate budgets apply.
    pub content: String,
    /// Placement in the prompt; currently `after_memory` only.
    pub position: String,
    /// Optional lower limit owned by this section, independent of the shared limit.
    pub max_chars: Option<usize>,
    /// Plugin identity named by a spill stub.
    pub plugin: String,
}

impl PluginSystemPromptSection {
    /// Build a validated static prompt section.
    pub fn new(
        id: &str,
        content: impl Into<String>,
        max_chars: Option<usize>,
        plugin: &str,
    ) -> HermesResult<Self> {
        let section = Self {
            id: id.to_owned(),
            content: content.into(),
            position: "after_memory".to_owned(),
            max_chars,
            plugin: plugin.to_owned(),
        };
        section.validate()?;
        Ok(section)
    }

    fn validate(&self) -> HermesResult<()> {
        if !is_valid_system_prompt_section_id(&self.id) {
            return Err(HermesError::Validation(
                "system prompt section ids must be 1-128 lowercase letters, digits, '.', '_', or '-'"
                    .to_owned(),
            ));
        }
        if self.position != "after_memory" {
            return Err(HermesError::Validation(
                "system prompt section position must be after_memory".to_owned(),
            ));
        }
        if self.max_chars == Some(0) {
            return Err(HermesError::Validation(
                "system prompt section max_chars must be positive or None".to_owned(),
            ));
        }
        validate_slug(&self.plugin, "plugin")
    }
}

/// Whether `value` is a stable system-prompt section identifier.
#[must_use]
pub fn is_valid_system_prompt_section_id(value: &str) -> bool {
    if value.is_empty() || value.len() > 128 {
        return false;
    }
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|first| first.is_ascii_lowercase() || first.is_ascii_digit())
        && bytes.all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
}

/// Validated prompt bytes frozen in the owning session prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPluginSystemPromptSection {
    /// Stable section identifier.
    pub id: String,
    /// Full text or a deterministic stub naming its spill file.
    pub content: String,
    /// Prompt placement.
    pub position: String,
    /// Owning plugin, or `persisted-prompt` after restoration.
    pub plugin: String,
}

impl RenderedPluginSystemPromptSection {
    fn from_section(section: &PluginSystemPromptSection, content: String) -> Self {
        Self {
            id: section.id.clone(),
            content,
            position: section.position.clone(),
            plugin: section.plugin.clone(),
        }
    }
}

/// ID-ordered registry of prompt sections for one plugin host.
#[derive(Debug, Default)]
pub struct PluginSystemPromptRegistry {
    sections: BTreeMap<String, PluginSystemPromptSection>,
}

impl PluginSystemPromptRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one section without replacing another plugin's identical ID.
    pub fn register(&mut self, section: PluginSystemPromptSection) -> HermesResult<()> {
        section.validate()?;
        match self.sections.entry(section.id.clone()) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(section);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                Err(HermesError::Conflict(format!(
                    "system prompt section '{}' is already registered",
                    entry.key()
                )))
            }
        }
    }

    /// Render all sections in ID order, spilling instead of dropping any overflow.
    pub fn render(
        &self,
        spill_dir: &Path,
        context_file_limit: Option<usize>,
        pinned_limit: Option<usize>,
    ) -> HermesResult<Vec<RenderedPluginSystemPromptSection>> {
        render_sections(
            self.sections.values(),
            spill_dir,
            context_file_limit,
            pinned_limit,
        )
    }
}

/// Resolve the aggregate limit shared by every prompt section.
#[must_use]
pub fn system_prompt_sections_limit(
    context_file_limit: Option<usize>,
    pinned_limit: Option<usize>,
) -> usize {
    pinned_limit.filter(|limit| *limit > 0).unwrap_or_else(|| {
        context_file_limit
            .unwrap_or(100_000)
            .max(MIN_SYSTEM_PROMPT_SECTIONS_CHARS)
    })
}

/// Render static prompt sections without dropping any that exceed a budget.
///
/// Individual limits spill immediately. For the shared limit, the largest full
/// sections give way first so small sections remain inline. Each spill file is
/// named by its content, making repeated renders byte-for-byte deterministic.
pub fn render_system_prompt_sections(
    sections: &[PluginSystemPromptSection],
    spill_dir: &Path,
    context_file_limit: Option<usize>,
    pinned_limit: Option<usize>,
) -> HermesResult<Vec<RenderedPluginSystemPromptSection>> {
    render_sections(sections.iter(), spill_dir, context_file_limit, pinned_limit)
}

fn render_sections<'a>(
    sections: impl IntoIterator<Item = &'a PluginSystemPromptSection>,
    spill_dir: &Path,
    context_file_limit: Option<usize>,
    pinned_limit: Option<usize>,
) -> HermesResult<Vec<RenderedPluginSystemPromptSection>> {
    let mut ordered: Vec<&PluginSystemPromptSection> = sections.into_iter().collect();
    ordered.sort_by(|left, right| left.id.cmp(&right.id));
    let mut rendered = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut whole = Vec::new();
    for section in ordered {
        section.validate()?;
        if !seen.insert(section.id.as_str()) {
            return Err(HermesError::Conflict(format!(
                "system prompt section '{}' is already registered",
                section.id
            )));
        }
        let text = section.content.trim();
        if text.is_empty()
            || text.contains(PLUGIN_SECTIONS_START)
            || text.contains(PLUGIN_SECTIONS_END)
        {
            continue;
        }
        let individual_limit = section
            .max_chars
            .filter(|limit| text.chars().count() > *limit);
        let content = if let Some(limit) = individual_limit {
            section_stub(section, text, limit, spill_dir)
        } else {
            whole.push(section);
            text.to_owned()
        };
        rendered.insert(
            section.id.clone(),
            RenderedPluginSystemPromptSection::from_section(section, content),
        );
    }
    let shared_limit = system_prompt_sections_limit(context_file_limit, pinned_limit);
    whole.sort_by(|left, right| {
        let length = |id: &str| {
            rendered
                .get(id)
                .map_or(0, |item: &RenderedPluginSystemPromptSection| {
                    item.content.chars().count()
                })
        };
        length(&right.id)
            .cmp(&length(&left.id))
            .then_with(|| left.id.cmp(&right.id))
    });
    for section in whole {
        let Some(current) = rendered.get(&section.id) else {
            continue;
        };
        if current.content.chars().count() < SECTION_STUB_CHARS
            || formatted_sections_len(rendered.values()) <= shared_limit
        {
            break;
        }
        let stub = section_stub(section, &current.content, shared_limit, spill_dir);
        rendered.insert(
            section.id.clone(),
            RenderedPluginSystemPromptSection::from_section(section, stub),
        );
    }
    Ok(rendered.into_values().collect())
}

fn section_stub(
    section: &PluginSystemPromptSection,
    text: &str,
    limit: usize,
    spill_dir: &Path,
) -> String {
    let recovery = save_prompt_text(text, spill_dir).map_or_else(
        |_| "full content unavailable - spill write failed".to_owned(),
        |path| {
            format!(
                "full content saved to {}; open it with read_file",
                path.display()
            )
        },
    );
    format!(
        "[This section of plugin {} is not shown: {} characters, over its limit of {}; {}. Read that file before work this plugin covers.]",
        section.plugin,
        format_count(text.chars().count()),
        format_count(limit),
        recovery
    )
}

fn save_prompt_text(text: &str, spill_dir: &Path) -> HermesResult<PathBuf> {
    let data = if text.ends_with('\n') {
        text.to_owned()
    } else {
        format!("{text}\n")
    };
    let digest = Redactor::sha256_hex(data.as_bytes());
    let name = digest.get(..32).unwrap_or(digest.as_str());
    let path = spill_dir.join(format!("{name}.txt"));
    atomic_write_private(&path, data.as_bytes())?;
    Ok(path)
}

/// Render one auditable, character-length-framed prompt block.
#[must_use]
pub fn format_system_prompt_section(section_id: &str, content: &str) -> String {
    format!(
        "{SYSTEM_PROMPT_SECTION_HEADING}{section_id}\n{SYSTEM_PROMPT_SECTION_CHARS_PREFIX}{} -->\n\n{content}",
        content.chars().count()
    )
}

/// Render the canonical container restored after a resume.
#[must_use]
pub fn format_system_prompt_sections(sections: &[RenderedPluginSystemPromptSection]) -> String {
    if sections.is_empty() {
        return String::new();
    }
    let blocks: Vec<String> = sections
        .iter()
        .map(|section| format_system_prompt_section(&section.id, &section.content))
        .collect();
    format!(
        "{PLUGIN_SECTIONS_START}\n{}\n{PLUGIN_SECTIONS_END}",
        blocks.join("\n\n")
    )
}

fn formatted_sections_len<'a>(
    sections: impl IntoIterator<Item = &'a RenderedPluginSystemPromptSection>,
) -> usize {
    let mut sections = sections.into_iter();
    let Some(first) = sections.next() else {
        return 0;
    };
    let mut total = PLUGIN_SECTIONS_START.len()
        + PLUGIN_SECTIONS_END.len()
        + 2
        + format_system_prompt_section(&first.id, &first.content)
            .chars()
            .count();
    for section in sections {
        total = total.saturating_add(2).saturating_add(
            format_system_prompt_section(&section.id, &section.content)
                .chars()
                .count(),
        );
    }
    total
}

/// Restore all canonical frames, including sections larger than the old 4,000-character cap.
/// Spill files named by restored stubs are touched so an active session keeps them alive.
#[must_use]
pub fn restore_system_prompt_sections(
    prompt: &str,
    spill_dir: &Path,
) -> Vec<RenderedPluginSystemPromptSection> {
    let Some(restored) = parse_system_prompt_sections(prompt) else {
        return Vec::new();
    };
    for section in &restored {
        let Some(path) = prompt_spill_path(&section.content, spill_dir) else {
            continue;
        };
        if reject_symlink(&path).is_ok()
            && let Ok(file) = std::fs::OpenOptions::new().write(true).open(&path)
            && file.metadata().is_ok_and(|metadata| metadata.is_file())
        {
            let now = std::time::SystemTime::now();
            let _ = file.set_times(
                std::fs::FileTimes::new()
                    .set_accessed(now)
                    .set_modified(now),
            );
        }
    }
    restored
}

fn parse_system_prompt_sections(prompt: &str) -> Option<Vec<RenderedPluginSystemPromptSection>> {
    let start = prompt.rfind(PLUGIN_SECTIONS_START)?;
    let body_start = start.checked_add(PLUGIN_SECTIONS_START.len())?;
    let end = prompt.get(body_start..)?.find(PLUGIN_SECTIONS_END)? + body_start;
    let framed = prompt.get(body_start..end)?;
    let mut remaining = framed.strip_prefix('\n')?;
    let mut restored = Vec::new();
    loop {
        let header_end = remaining.find("\n\n")?;
        let (heading, length_line) = remaining.get(..header_end)?.split_once('\n')?;
        let id = heading.strip_prefix(SYSTEM_PROMPT_SECTION_HEADING)?;
        if !is_valid_system_prompt_section_id(id) {
            return None;
        }
        let digits = length_line
            .strip_prefix(SYSTEM_PROMPT_SECTION_CHARS_PREFIX)?
            .strip_suffix(" -->")?;
        if digits.is_empty()
            || digits.len() > 9
            || !digits.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let content_len = digits.parse::<usize>().ok()?;
        let body = remaining.get(header_end.checked_add(2)?..)?;
        let (content, after) = split_at_chars(body, content_len)?;
        restored.push(RenderedPluginSystemPromptSection {
            id: id.to_owned(),
            content: content.to_owned(),
            position: "after_memory".to_owned(),
            plugin: "persisted-prompt".to_owned(),
        });
        if after == "\n" {
            return Some(restored);
        }
        remaining = after.strip_prefix("\n\n")?;
    }
}

fn split_at_chars(text: &str, count: usize) -> Option<(&str, &str)> {
    let boundary = text
        .char_indices()
        .nth(count)
        .map_or(text.len(), |(index, _)| index);
    let (content, after) = text.split_at(boundary);
    (content.chars().count() == count).then_some((content, after))
}

fn prompt_spill_path(text: &str, spill_dir: &Path) -> Option<PathBuf> {
    let after = text.split(SPILL_CLAUSE).nth(1)?;
    let saved = after.split(SPILL_READ_CLAUSE).next()?;
    let path = Path::new(saved);
    if path.parent() != Some(spill_dir) {
        return None;
    }
    let stem = path.file_name()?.to_str()?.strip_suffix(".txt")?;
    if stem.len() != 32 || !stem.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(path.to_path_buf())
}

/// Normalize one MCP reply into the plugin envelope without ever slicing JSON first.
/// Only non-JSON string payloads longer than 100,000 characters are elided.
#[must_use]
pub fn mcp_envelope(raw: Option<&str>) -> Value {
    mcp_envelope_with_limit(raw, DEFAULT_MCP_TEXT_RESULT_CHARS)
}

/// Normalize an MCP reply with an explicit plain-text elision limit.
#[must_use]
pub fn mcp_envelope_with_limit(raw: Option<&str>, text_limit: usize) -> Value {
    let raw = raw.unwrap_or_default();
    let parsed = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_owned()));
    let (ok, key, mut payload, structured) = match parsed {
        Value::Object(mut object) if object.contains_key("error") => (
            false,
            "error",
            object.remove("error").unwrap_or(Value::Null),
            None,
        ),
        Value::Object(mut object) if object.contains_key("result") => (
            true,
            "result",
            object.remove("result").unwrap_or(Value::Null),
            object.remove("structuredContent"),
        ),
        value => (true, "result", value, None),
    };
    let truncated = truncate_mcp_payload(&mut payload, text_limit);
    let mut envelope = Map::new();
    envelope.insert("ok".to_owned(), Value::Bool(ok));
    envelope.insert(key.to_owned(), payload);
    if let Some(structured) = structured {
        envelope.insert("structuredContent".to_owned(), structured);
    }
    if truncated {
        envelope.insert("truncated".to_owned(), Value::Bool(true));
    }
    Value::Object(envelope)
}

fn truncate_mcp_payload(payload: &mut Value, text_limit: usize) -> bool {
    let Some(text) = payload.as_str() else {
        return false;
    };
    if text.chars().count() <= text_limit || serde_json::from_str::<Value>(text).is_ok() {
        return false;
    }
    *payload = Value::String(elide_plugin_text(text, text_limit));
    true
}

fn elide_plugin_text(text: &str, limit: usize) -> String {
    let total = text.chars().count();
    if total <= limit {
        return text.to_owned();
    }
    let marker_bound = elision_marker(total, total).chars().count();
    let head_len = limit.saturating_sub(marker_bound);
    if head_len == 0 {
        return elision_marker(total, total);
    }
    let kept: String = text.chars().take(head_len).collect();
    let kept = kept.trim_end();
    let omitted = total.saturating_sub(kept.chars().count());
    format!("{kept}{}", elision_marker(omitted, total))
}

fn elision_marker(omitted: usize, total: usize) -> String {
    format!(
        "⟪HERMES-CONTEXT-COMPRESSION: {} of {} chars omitted here by Hermes's context compressor.⟫",
        format_count(omitted),
        format_count(total)
    )
}

fn format_count(value: usize) -> String {
    let digits = value.to_string();
    let mut formatted = String::with_capacity(digits.len().saturating_add(digits.len() / 3));
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(character);
    }
    formatted
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};
    use tempfile::tempdir;

    use super::*;

    fn missing(message: &str) -> HermesError {
        HermesError::Validation(message.to_owned())
    }

    fn nested_arrays(depth: usize) -> Value {
        let mut value = json!("leaf");
        for _ in 0..depth {
            value = json!([value]);
        }
        value
    }

    #[test]
    fn short_options_validate_ascii_host_assignments_and_aliases() -> HermesResult<()> {
        for character in ['a', 'Z', 'z'] {
            let option = CliShortOption::new(character)?;
            assert_eq!(option.flag(), format!("-{character}"));
            assert_eq!(option.as_char(), character);
            assert_eq!(option.destination(), character.to_string());
        }
        for invalid in ['0', '1', '7', '9', '-', '_', ' ', 'é', '\n'] {
            assert!(CliShortOption::new(invalid).is_err(), "{invalid:?}");
        }
        assert!(matches!(
            CliShortOption::new('1'),
            Err(HermesError::Validation(_))
        ));
        assert!(CliOptionSpec::new("-1").is_err());
        for host_owned in ['h', 'p', 'c', 'r'] {
            assert!(CliShortOption::new(host_owned).is_err());
        }

        let option = CliOptionSpec::new("--dry-run")?
            .with_short('z')?
            .as_flag()
            .as_negatable()?;
        assert_eq!(option.destination(), "dry_run");
        assert_eq!(option.forms(), vec!["--dry-run", "-z", "--no-dry-run"]);
        assert!(CliOptionSpec::new("-z")?.as_negatable().is_err());
        assert!(
            CliOptionSpec::new("--value")?
                .as_flag()
                .as_repeated()
                .is_err()
        );
        assert!(CliOptionSpec::new("--9bad").is_err());
        assert!(CliOptionSpec::new("--help").is_err());
        assert!(CliOptionSpec::new("-").is_err());
        assert!(CliOptionSpec::new("value").is_err());
        Ok(())
    }

    #[test]
    fn option_namespace_rejects_every_collision_shape() -> HermesResult<()> {
        let first = CliOptionSpec::new("--output")?.with_short('o')?;
        let duplicate_short = CliOptionSpec::new("--other")?.with_short('o')?;
        assert!(CliOptionSpec::validate_namespace(&[first.clone(), duplicate_short]).is_err());

        let duplicate_name = CliOptionSpec::new("--output")?;
        assert!(CliOptionSpec::validate_namespace(&[first.clone(), duplicate_name]).is_err());

        let equivalent_destination = CliOptionSpec::new("--dry-run")?;
        let underscored = CliOptionSpec::new("--dry_run")?;
        assert!(CliOptionSpec::validate_namespace(&[equivalent_destination, underscored]).is_err());

        let negatable = CliOptionSpec::new("--color")?.as_flag().as_negatable()?;
        let negative = CliOptionSpec::new("--no-color")?;
        assert!(CliOptionSpec::validate_namespace(&[negatable, negative]).is_err());
        assert!(CliOptionSpec::validate_namespace(&[first]).is_ok());
        Ok(())
    }

    #[test]
    fn termux_plugin_command_keeps_its_own_z_option() -> HermesResult<()> {
        let option = CliOptionSpec::new("-z")?;
        assert!(TermuxFlagPolicy::allows_host_fast_path(None));
        assert!(TermuxFlagPolicy::allows_host_fast_path(Some("chat")));
        assert!(!TermuxFlagPolicy::allows_host_fast_path(Some(
            "plugin-command"
        )));
        assert!(TermuxFlagPolicy::plugin_owns_option(
            Some("plugin-command"),
            CliShortOption::new('z')?
        ));
        assert!(!TermuxFlagPolicy::plugin_owns_option(
            Some("chat"),
            CliShortOption::new('z')?
        ));
        assert!(
            TermuxFlagPolicy::validate_plugin_options(
                "plugin-command",
                std::slice::from_ref(&option)
            )
            .is_ok()
        );
        assert!(TermuxFlagPolicy::validate_plugin_options("chat", &[option]).is_err());
        Ok(())
    }

    #[test]
    fn searchable_choice_filters_descriptions_and_selects_original_indices() {
        let choices = vec![
            CliChoice::new("a", "Alpha", "Verbose Mode"),
            CliChoice::new("b", "Beta", "Quiet Mode"),
            CliChoice::new("c", "Gamma", "Verbose summary"),
        ];
        let mut picker = SearchableChoose::new("Pick", choices, "b", "Details");
        assert_eq!(picker.title(), "Pick");
        assert_eq!(picker.description(), "Details");
        assert_eq!(picker.selected_value(), Some("b"));
        assert_eq!(picker.visible_indices(), vec![0, 1, 2]);

        picker.set_query("VERBOSE");
        assert_eq!(picker.query(), "verbose");
        assert_eq!(picker.visible_indices(), vec![0, 2]);
        assert_eq!(picker.select(1), Some("c".to_owned()));
        assert_eq!(picker.selected_value(), Some("c"));
        assert_eq!(picker.select(20), None);

        picker.set_query("BeTa");
        assert_eq!(picker.visible_indices(), vec![1]);
        assert_eq!(picker.select(0), Some("b".to_owned()));
        picker.set_query("absent");
        assert_eq!(picker.visible_choices(), Vec::new());
        assert_eq!(picker.select(0), None);
        assert_eq!(
            choices_label(&CliChoice::new("v", "Label", "Info")),
            "Label  Info"
        );
    }

    fn choices_label(choice: &CliChoice) -> String {
        choice.display_label()
    }

    #[test]
    fn searchable_choice_handles_empty_and_disabled_search() {
        let mut empty = SearchableChoose::new("Empty", Vec::new(), "", "");
        assert_eq!(empty.selected_value(), None);
        assert_eq!(empty.select(0), None);

        let choices = vec![CliChoice::labeled("One"), CliChoice::labeled("Two")];
        let mut picker = SearchableChoose::new("Static", choices, "", "");
        picker.set_query("Two");
        assert_eq!(picker.query(), "two");
        assert_eq!(picker.visible_indices(), vec![1]);

        let mut picker = picker.with_searchable(false);
        assert_eq!(picker.query(), "");
        assert_eq!(picker.visible_indices(), vec![0, 1]);
        assert!(!picker.searchable());
        picker.set_query("one");
        assert_eq!(picker.query(), "");
        assert_eq!(picker.visible_indices(), vec![0, 1]);
    }

    #[test]
    fn pricing_formats_rates_and_enforces_exact_budget_boundaries() -> HermesResult<()> {
        let pricing = PromptModelPricing::new(1.25, 2.5)?;
        assert_eq!(pricing.format_columns(), "$1.25 / $2.50");
        assert_eq!(pricing.format_for_model("sample"), "sample  $1.25 / $2.50");
        assert_eq!(PromptModelPricing::format_rate(0.0), "free");
        assert_eq!(PromptModelPricing::format_rate(0.001), "$0.001");
        assert_eq!(PromptModelPricing::format_rate(0.000_001), "$0.000001");
        assert_ne!(PromptModelPricing::format_rate(1.0e-13), "$0");
        assert!(PromptModelPricing::format_rate(1.0e-13).contains('e'));
        assert_eq!(PromptModelPricing::format_rate(f64::NAN), "?");
        assert_eq!(PromptModelPricing::format_rate(-1.0), "?");
        let converted = PromptModelPricing::from_per_token(0.000_001, 0.000_002)?;
        assert_eq!(converted.format_columns(), "$1.00 / $2.00");

        let exact = pricing.check_budget(400_000, 200_000, 1.0)?;
        assert!((exact - 1.0).abs() < f64::EPSILON);
        assert!(pricing.check_budget(u64::MAX, 0, f64::MAX).is_ok());
        assert!(pricing.within_budget(400_000, 200_000, 1.0));
        assert!(!pricing.within_budget(400_000, 200_000, 0.99));
        assert!(pricing.check_budget(1, 1, -1.0).is_err());
        assert!(PromptModelPricing::new(f64::INFINITY, 0.0).is_err());
        assert!(PromptModelPricing::new(0.0, -0.1).is_err());
        Ok(())
    }

    #[test]
    fn budget_checks_reject_invalid_public_rates_and_nonfinite_costs() {
        for (input_per_million, output_per_million) in [
            (-1.0, 0.0),
            (0.0, -1.0),
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
            (f64::INFINITY, 0.0),
            (0.0, f64::INFINITY),
        ] {
            let pricing = PromptModelPricing {
                input_per_million,
                output_per_million,
            };
            assert!(matches!(
                pricing.check_budget(1_000_000, 1_000_000, 0.0),
                Err(HermesError::Validation(_))
            ));
            assert!(!pricing.within_budget(1_000_000, 1_000_000, f64::MAX));
        }

        let overflowing = PromptModelPricing {
            input_per_million: f64::MAX,
            output_per_million: f64::MAX,
        };
        assert!(matches!(
            overflowing.check_budget(u64::MAX, u64::MAX, f64::MAX),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn prompt_model_makes_provider_budget_guard_explicit() -> HermesResult<()> {
        let models = ["first".to_owned(), "second".to_owned()];
        let pricing = BTreeMap::from([("second".to_owned(), PromptModelPricing::new(10.0, 20.0)?)]);
        assert_eq!(
            prompt_model(&models, Some(1), None, &pricing, (100_000, 0), Some(0.1))?,
            Some("second".to_owned())
        );
        assert_eq!(
            prompt_model(
                &models,
                Some(1),
                Some("catalog"),
                &pricing,
                (10_000, 0),
                Some(0.1)
            )?,
            Some("second".to_owned())
        );
        assert!(
            prompt_model(
                &models,
                Some(1),
                Some("catalog"),
                &pricing,
                (100_000, 0),
                Some(0.1)
            )
            .is_err()
        );
        assert_eq!(
            prompt_model(&models, None, Some("catalog"), &pricing, (0, 0), None)?,
            None
        );
        assert_eq!(
            prompt_model(&models, Some(8), None, &pricing, (0, 0), None)?,
            None
        );
        assert!(prompt_model(&models, Some(0), None, &pricing, (0, 0), Some(-1.0)).is_err());
        Ok(())
    }

    #[test]
    fn json_redaction_masks_keys_values_arrays_and_userinfo() {
        let input = json!({
            "password": "short",
            "ordinary": "Bearer abcdefghijklmnop",
            "nested": {"api_key": 12_345_678, "safe": true},
            "tokens": ["first", "second"],
            "refreshToken": "xyzzy-not-token-shaped",
            "clientSecret": "xyzzy-not-token-shaped",
            "privateKey": "xyzzy-not-token-shaped",
            "passphrase": "xyzzy-not-token-shaped",
            "pwd": "xyzzy-not-token-shaped",
            "endpoint": "http://user:pw@127.0.0.1:8080/path?token=x"
        });
        let redacted = redact_json_value(&input);
        assert_eq!(redacted.get("password").and_then(Value::as_str), Some(MASK));
        assert!(
            redacted
                .get("ordinary")
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains(MASK))
        );
        assert_eq!(
            redacted
                .get("nested")
                .and_then(|nested| nested.get("api_key"))
                .and_then(Value::as_str),
            Some(MASK)
        );
        assert_eq!(
            redacted
                .get("nested")
                .and_then(|nested| nested.get("safe"))
                .and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            redacted
                .get("tokens")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(2)
        );
        for key in [
            "refreshToken",
            "clientSecret",
            "privateKey",
            "passphrase",
            "pwd",
        ] {
            assert_eq!(
                redacted.get(key).and_then(Value::as_str),
                Some(MASK),
                "{key}"
            );
        }
        let endpoint = redacted.get("endpoint").and_then(Value::as_str);
        assert!(
            endpoint.is_some_and(|text| !text.contains("user:pw") && !text.contains("token=x"))
        );
    }

    #[test]
    fn json_redaction_propagates_secret_context_through_nested_containers() {
        let input = json!({
            "api_key": {
                "v": "opaque",
                "number": 42,
                "flag": true,
                "nothing": null
            },
            "auth_token": [{"v": "opaque"}, ["nested-opaque"]]
        });
        assert_eq!(
            redact_json_value(&input),
            json!({
                "api_key": {
                    "v": MASK,
                    "number": MASK,
                    "flag": MASK,
                    "nothing": MASK
                },
                "auth_token": [{"v": MASK}, [MASK]]
            })
        );
    }

    #[test]
    fn text_redaction_covers_userinfo_without_touching_path_at_signs() {
        for (raw, expected) in [
            (
                "https://opaque-token@example.invalid",
                format!("https://{MASK}:{MASK}@example.invalid"),
            ),
            (
                "https://user:@example.invalid",
                format!("https://{MASK}:{MASK}@example.invalid"),
            ),
            (
                "postgres://user:secret@example.invalid/db",
                format!("postgres://{MASK}:{MASK}@example.invalid/db"),
            ),
            (
                "ftp://user:secret@example.invalid/file",
                format!("ftp://{MASK}:{MASK}@example.invalid/file"),
            ),
            (
                "wss://user:secret@example.invalid/socket",
                format!("wss://{MASK}:{MASK}@example.invalid/socket"),
            ),
            ("://u:p@h", format!("://{MASK}:{MASK}@h")),
            ("foo://://u:p@h", format!("foo://://{MASK}:{MASK}@h")),
        ] {
            let redacted = redact_secret_text(raw);
            assert_eq!(redacted, expected, "{raw}");
            assert!(!redacted.contains("opaque-token"));
            assert!(!redacted.contains("user:secret"));
        }

        let target = json!({"target_url": "https://example.invalid/items/task@42"});
        assert_eq!(redact_json_value(&target), target);
    }

    #[test]
    fn json_redaction_matches_host_acronyms_plurals_and_safe_names() {
        let input = json!({
            "DBPassword": "hunter2",
            "APIToken": "opaque",
            "IDToken": "opaque",
            "CSRFToken": "opaque",
            "JWTToken": "opaque",
            "JWTSecret": "opaque",
            "APISecret": "opaque",
            "cookies": {"session": "opaque"},
            "userPasswords": ["opaque"],
            "authorizations": "opaque",
            "bearers": "opaque",
            "jwts": "opaque",
            "passwords": "opaque",
            "passphrases": "opaque",
            "client_secrets": "opaque",
            "token_count": 42,
            "tokenCount": 43,
            "auth_url": "https://example.invalid",
            "authUrl": "https://example.invalid",
            "password_policy": {"minimum": 12},
            "passwordPolicy": {"minimum": 12},
            "secret_name": "friendly",
            "secretName": "friendly"
        });
        let redacted = redact_json_value(&input);
        for key in [
            "DBPassword",
            "APIToken",
            "IDToken",
            "CSRFToken",
            "JWTToken",
            "JWTSecret",
            "APISecret",
            "authorizations",
            "bearers",
            "jwts",
            "passwords",
            "passphrases",
            "client_secrets",
        ] {
            assert_eq!(
                redacted.get(key).and_then(Value::as_str),
                Some(MASK),
                "{key}"
            );
        }
        assert_eq!(redacted.get("cookies"), Some(&json!({"session": MASK})));
        assert_eq!(redacted.get("userPasswords"), Some(&json!([MASK])));
        for key in [
            "token_count",
            "tokenCount",
            "auth_url",
            "authUrl",
            "password_policy",
            "passwordPolicy",
            "secret_name",
            "secretName",
        ] {
            assert_eq!(redacted.get(key), input.get(key), "{key}");
        }
    }

    #[test]
    fn json_redaction_preserves_token_metrics_and_masks_credential_tokens() {
        let input = json!({
            "prompt_tokens": 11,
            "completion_tokens": 22,
            "total_tokens": 33,
            "max_tokens": 44,
            "input_tokens": 55,
            "output_tokens": 66,
            "cache_read_tokens": 77,
            "cache_creation_tokens": 88,
            "reasoning_tokens": 99,
            "promptTokens": 111,
            "completionTokens": 222,
            "totalTokens": 333,
            "maxTokens": 444,
            "inputTokens": 555,
            "outputTokens": 666,
            "cacheReadTokens": 777,
            "cacheCreationTokens": 888,
            "reasoningTokens": 999,
            "access_token": "opaque",
            "refresh_token": "opaque",
            "auth_token": "opaque",
            "id_token": "opaque",
            "csrf_token": "opaque",
            "session_token": "opaque",
            "api_token": "opaque",
            "bearer_token": "opaque",
            "token": "opaque",
            "tokens": "opaque"
        });
        let redacted = redact_json_value(&input);
        for key in [
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "max_tokens",
            "input_tokens",
            "output_tokens",
            "cache_read_tokens",
            "cache_creation_tokens",
            "reasoning_tokens",
            "promptTokens",
            "completionTokens",
            "totalTokens",
            "maxTokens",
            "inputTokens",
            "outputTokens",
            "cacheReadTokens",
            "cacheCreationTokens",
            "reasoningTokens",
        ] {
            assert_eq!(redacted.get(key), input.get(key), "{key}");
            assert!(
                redacted.get(key).is_some_and(Value::is_number),
                "{key}: {redacted}"
            );
        }
        for key in [
            "access_token",
            "refresh_token",
            "auth_token",
            "id_token",
            "csrf_token",
            "session_token",
            "api_token",
            "bearer_token",
            "token",
            "tokens",
        ] {
            assert_eq!(
                redacted.get(key).and_then(Value::as_str),
                Some(MASK),
                "{key}"
            );
        }
    }

    #[test]
    fn json_redaction_numbers_colliding_keys_without_losing_entries() {
        let input = json!({
            "token=***": {"id": 0},
            "token=alpha": {"id": 1},
            "token=beta": {"id": 2},
            "safe": 3
        });
        let redacted = redact_json_value(&input);
        let object = redacted.as_object();
        assert_eq!(object.map(serde_json::Map::len), Some(4));
        for key in ["token=***", "token=***#2", "token=***#3"] {
            assert!(
                object.is_some_and(|object| object.contains_key(key)),
                "missing {key}: {redacted}"
            );
        }
        assert_eq!(redacted.get("safe").and_then(Value::as_i64), Some(3));
    }

    #[test]
    fn json_redaction_accepts_depth_limit_and_fails_closed_beyond_it() {
        let accepted = redact_json_value(&nested_arrays(MAX_REDACTION_DEPTH));
        assert_ne!(accepted, json!([REDACTION_SENTINEL]));
        assert!(!accepted.to_string().contains(REDACTION_SENTINEL));

        let refused = redact_json_value(&nested_arrays(MAX_REDACTION_DEPTH + 1));
        assert_eq!(refused, json!([REDACTION_SENTINEL]));

        let deep_object = json!({"outer": nested_arrays(MAX_REDACTION_DEPTH + 1)});
        assert_eq!(
            redact_json_value(&deep_object),
            json!({"_redaction": REDACTION_SENTINEL})
        );
        assert_ne!(
            redact_json_value(&json!("ordinary")),
            json!(REDACTION_SENTINEL)
        );
    }

    #[test]
    fn proxy_error_preserves_safe_errors_but_redacts_assignments() {
        let answer = proxy_error(
            "http://192.0.2.10/resource",
            "token=short",
            Some("HTTP://192.0.2.20:03128"),
        );
        assert_eq!(answer, "token=***");
        assert!(!answer.contains("192.0.2.20"));
        assert_eq!(
            proxy_error("", "ordinary failure", None),
            "ordinary failure"
        );
        assert_eq!(proxy_error("http://192.0.2.10/", "", None), "ProxyError");
    }

    #[test]
    fn proxy_error_never_repeats_proxy_credentials_paths_or_malformed_urls() {
        let secret_text = "unique-error-user-or-password";
        let credential = proxy_error(
            "http://192.0.2.10/",
            secret_text,
            Some("http://user:pw@192.0.2.20:3128/private?token=abc#fragment"),
        );
        assert_eq!(credential, "ProxyError via http://192.0.2.20:3128");
        assert!(!credential.contains(secret_text));
        assert!(!credential.contains("user:pw"));
        assert!(!credential.contains("/private"));

        let malformed = proxy_error("http://192.0.2.10/", secret_text, Some("http://user:pw@"));
        assert_eq!(malformed, format!("ProxyError via {UNSAFE_URL}"));
        assert!(!malformed.contains(secret_text));

        let path_only = proxy_error(
            "http://192.0.2.10/",
            secret_text,
            Some("http://192.0.2.20:3128/routing-token"),
        );
        assert_eq!(path_only, "ProxyError via http://192.0.2.20:3128");
        assert!(!path_only.contains("routing-token"));
    }

    #[test]
    fn proxy_error_checks_raw_path_before_url_normalization() {
        let raw_proxy = "http://192.0.2.20:8080/hunter2/..";
        assert!(!proxy_shown_in_full(raw_proxy));
        let answer = proxy_error("http://192.0.2.10/", "hunter2", Some(raw_proxy));
        assert_eq!(answer, "ProxyError via http://192.0.2.20:8080");
        assert!(!answer.contains("hunter2"));

        for proxy in [
            "http://192.0.2.20:8080/relative",
            "http://192.0.2.20:8080//",
            "http://192.0.2.20:8080?query=value",
            "http://192.0.2.20:8080#fragment",
            "http://192.0.2.20:8080/task@42",
            "http://192.0.2.20:8080\\private",
        ] {
            assert!(!proxy_shown_in_full(proxy), "{proxy}");
        }
        assert!(proxy_shown_in_full("http://192.0.2.20:8080"));
        assert!(proxy_shown_in_full("http://192.0.2.20:8080/"));
    }

    #[test]
    fn proxy_error_distinguishes_path_at_sign_from_userinfo() {
        let target = "http://192.0.2.10/items/task@42";
        assert_eq!(
            proxy_error(target, "ordinary failure", None),
            "ordinary failure"
        );

        let ambiguous = proxy_error(target, secret_message(), Some("not a valid proxy"));
        assert!(ambiguous.starts_with("ProxyError via "));
        let explicit_port = proxy_error(
            "http://192.0.2.10:8080/items/task@42",
            "sensitive failure",
            None,
        );
        assert_eq!(explicit_port, format!("ProxyError via {UNSAFE_URL}"));
    }

    fn secret_message() -> &'static str {
        "error text that must be hidden"
    }

    #[test]
    fn process_roles_metadata_and_platform_defaults_project_cleanly() -> HermesResult<()> {
        for command in ["serve", "dashboard", " DASHBOARD "] {
            assert_eq!(ProcessRole::from_command(command), ProcessRole::Serve);
            assert_eq!(ProcessRole::from_command(command).as_str(), "serve");
        }
        assert_eq!(ProcessRole::from_command("gateway"), ProcessRole::Gateway);
        assert_eq!(ProcessRole::from_command("tui"), ProcessRole::Tui);
        assert_eq!(ProcessRole::from_command("worker"), ProcessRole::Worker);
        assert_eq!(ProcessRole::from_command("chat"), ProcessRole::Cli);

        let call = ToolCallMeta {
            conversation_id: Some("conversation".to_owned()),
            user_task: Some("request".to_owned()),
        };
        assert_eq!(call.conversation_id.as_deref(), Some("conversation"));
        assert_eq!(call.user_task.as_deref(), Some("request"));
        let ended = TurnEndedMeta {
            conversation_id: call.conversation_id.clone(),
        };
        assert_eq!(ended.conversation_id, call.conversation_id);

        let registration = PluginToolRegistration::new(
            "sample",
            Some(vec![
                " Beta ".to_owned(),
                "alpha".to_owned(),
                "BETA".to_owned(),
            ]),
        )?;
        assert_eq!(
            registration.default_platforms,
            Some(vec!["alpha".to_owned(), "beta".to_owned()])
        );
        assert_eq!(
            PluginToolRegistration::new("sample", None)?.default_platforms,
            None
        );
        assert_eq!(
            PluginToolRegistration::new("sample", Some(Vec::new()))?.default_platforms,
            Some(Vec::new())
        );
        assert!(PluginToolRegistration::new("", None).is_err());
        assert!(PluginToolRegistration::new("sample", Some(vec![" ".to_owned()])).is_err());
        Ok(())
    }

    #[test]
    fn protected_paths_cover_every_profile_and_normalize_duplicates() {
        let service = PolicyService::new();
        let paths = service.protected_paths(&[
            PathBuf::from("root/alpha/./"),
            PathBuf::from("root/alpha"),
            PathBuf::from("root/beta"),
        ]);
        assert!(paths.is_sorted());
        for relative in [
            ".env",
            "auth.json",
            "mcp-tokens",
            "vault",
            "pairing",
            "sessions",
            "state.db",
            "state.db-wal",
            "auth/google_oauth.json",
            "google_token.json",
            "platforms/pairing",
            "browser-profile",
        ] {
            for profile in ["alpha", "beta"] {
                let expected = PathBuf::from("root").join(profile).join(relative);
                assert!(paths.contains(&expected), "missing {}", expected.display());
            }
        }
        let alpha_env = PathBuf::from("root/alpha/.env");
        assert_eq!(paths.iter().filter(|path| **path == alpha_env).count(), 1);
        assert_eq!(service.protected_paths(&[]), Vec::<PathBuf>::new());

        let mut customized = PolicyService::new();
        customized.protect_path("root/custom/./private");
        assert_eq!(
            customized.protected_paths(&[]),
            vec![PathBuf::from("root/custom/private")]
        );
        customized.protect_path("root/custom/private");
        assert_eq!(customized.protected_paths(&[]).len(), 1);
    }

    #[test]
    fn connected_platforms_are_local_normalized_sorted_and_deduplicated() {
        let mut service = PolicyService::new();
        for (name, state) in [
            (" Beta ", "connected"),
            ("alpha", "CONNECTED"),
            ("beta", "connected"),
            ("offline", "disconnected"),
            ("profile:remote", "connected"),
            ("bad\nname", "connected"),
        ] {
            service.set_platform_state(name, state);
        }
        assert_eq!(service.connected_platforms(), vec!["alpha", "beta"]);
    }

    #[test]
    fn legacy_directory_accepts_safe_missing_leaf_and_rejects_traversal() -> HermesResult<()> {
        let directory = tempdir()?;
        let resolved = LegacyDataDir::resolve(directory.path(), "sample")?;
        assert_eq!(resolved, fs::canonicalize(directory.path())?.join("sample"));
        assert!(!resolved.exists());
        fs::create_dir(&resolved)?;
        assert_eq!(
            LegacyDataDir::resolve(directory.path(), "sample")?,
            resolved
        );

        for invalid in [
            "",
            ".",
            "..",
            "../escape",
            "a/b",
            "a\\b",
            "bad\0id",
            "Upper",
        ] {
            assert!(
                LegacyDataDir::resolve(directory.path(), invalid).is_err(),
                "{invalid:?}"
            );
        }
        let ordinary_file = directory.path().join("file");
        fs::write(&ordinary_file, "data")?;
        assert!(LegacyDataDir::resolve(&ordinary_file, "sample").is_err());
        let plugin_file = directory.path().join("plugin-file");
        fs::write(&plugin_file, "data")?;
        assert!(LegacyDataDir::resolve(directory.path(), "plugin-file").is_err());
        assert!(LegacyDataDir::resolve(directory.path().join("missing"), "sample").is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn legacy_directory_rejects_symlink_escape_and_dangling_links() -> HermesResult<()> {
        let base = tempdir()?;
        let outside = tempdir()?;
        std::os::unix::fs::symlink(outside.path(), base.path().join("sample"))?;
        assert!(LegacyDataDir::resolve(base.path(), "sample").is_err());

        std::os::unix::fs::symlink(outside.path().join("absent"), base.path().join("dangling"))?;
        assert!(LegacyDataDir::resolve(base.path(), "dangling").is_err());

        let inside = base.path().join("inside");
        fs::create_dir(&inside)?;
        std::os::unix::fs::symlink(&inside, base.path().join("linked"))?;
        assert_eq!(
            LegacyDataDir::resolve(base.path(), "linked")?,
            fs::canonicalize(&inside)?
        );
        Ok(())
    }

    #[test]
    fn curated_memory_is_read_only_feature_gated_and_target_validated() -> HermesResult<()> {
        let view = CuratedMemoryView::new(true, "profile", "notes");
        assert_eq!(view.get("user")?, "profile");
        assert_eq!(view.get("memory")?, "notes");
        assert_eq!(view.user(), "profile");
        assert_eq!(view.memory(), "notes");
        assert!(view.get("other").is_err());

        let disabled = CuratedMemoryView::new(false, "profile", "notes");
        assert_eq!(disabled.get("user")?, "");
        assert_eq!(disabled.user(), "");
        assert_eq!(disabled.memory(), "");
        assert!(disabled.get("other").is_err());
        Ok(())
    }

    #[test]
    fn event_emitter_accepts_detached_bounded_object_payloads() -> HermesResult<()> {
        let mut emitter = PluginEventEmitter::new("sample")?;
        let mut payload = json!({"status": "ready"});
        assert!(emitter.emit("lifecycle.ready", Some(&payload))?);
        payload
            .as_object_mut()
            .ok_or_else(|| missing("fixture must be an object"))?
            .insert("status".to_owned(), json!("changed"));
        let events = emitter.emitted();
        assert_eq!(events.len(), 1);
        assert_eq!(
            events.first().map(|(name, _)| name.as_str()),
            Some("plugin.sample.lifecycle.ready")
        );
        assert_eq!(
            events
                .first()
                .and_then(|(_, value)| value.get("status"))
                .and_then(Value::as_str),
            Some("ready")
        );
        assert!(emitter.emit("empty", None)?);
        assert_eq!(emitter.emitted().len(), 2);
        let at_limit = json!({"value": nested_arrays(MAX_REDACTION_DEPTH - 1)});
        assert!(emitter.emit("depth-limit", Some(&at_limit))?);
        assert_eq!(emitter.emitted().len(), 3);
        Ok(())
    }

    #[test]
    fn event_emitter_rejects_bad_names_payload_shapes_and_sizes() -> HermesResult<()> {
        let mut emitter = PluginEventEmitter::new("sample")?;
        for name in [
            "",
            ".ready",
            "ready.",
            "two..dots",
            "with/slash",
            "with space",
        ] {
            assert!(emitter.emit(name, None).is_err(), "{name:?}");
        }
        let oversized = "x".repeat(MAX_EVENT_NAME_BYTES + 1);
        assert!(emitter.emit(&oversized, None).is_err());
        assert!(emitter.emit("array", Some(&json!([]))).is_err());
        let too_deep = json!({"value": nested_arrays(MAX_REDACTION_DEPTH)});
        assert!(emitter.emit("deep", Some(&too_deep)).is_err());
        let large = json!({"blob": "x".repeat(MAX_EVENT_PAYLOAD_BYTES + 1)});
        assert!(emitter.emit("large", Some(&large)).is_err());
        assert_eq!(emitter.emitted(), &[]);
        assert!(PluginEventEmitter::new("bad/plugin").is_err());
        Ok(())
    }

    #[test]
    fn prompt_services_reach_named_and_positional_only_renderers() {
        let services = PromptSectionServices::new().with_profile_home("profile");
        let session = BTreeMap::from([("request", "value")]);
        let named = services.render(&session, |data, received| {
            assert_eq!(data.get("request"), Some(&"value"));
            assert_eq!(received.profile_home(), Some(Path::new("profile")));
            std::ptr::eq(received, &raw const services)
        });
        assert!(named);
        let positional = services.render_positional_only(&session, |_data, received| {
            std::ptr::eq(received, &raw const services)
        });
        assert!(positional);
    }

    #[test]
    fn terminal_post_setup_ui_reaches_hook_and_configures_picker() {
        let ui = TerminalPostSetupUi::new();
        let called = ui.post_setup(|received| std::ptr::eq(received, &raw const ui));
        assert!(called);
        let mut picker = ui.choose(
            "Choose",
            vec![CliChoice::new("one", "One", "First")],
            "one",
            "Setup details",
            true,
        );
        assert_eq!(picker.description(), "Setup details");
        picker.set_query("first");
        assert_eq!(picker.select(0), Some("one".to_owned()));
        assert!(!ui.choose("Static", Vec::new(), "", "", false).searchable());
    }

    #[test]
    fn provider_interrupt_status_requires_a_serving_request() {
        let status = ProvidersRuntimeStatus::new();
        let clone = status.clone();
        status.set_interrupted(true);
        assert!(!clone.interrupted());
        status.set_serving_request(true);
        assert!(clone.interrupted());
        clone.set_interrupted(false);
        assert!(!status.interrupted());
        clone.set_interrupted(true);
        status.set_serving_request(false);
        assert!(!status.interrupted());
    }

    #[test]
    fn default_soul_recognizes_only_known_unedited_templates() {
        assert!(is_default_soul(DEFAULT_SOUL));
        assert!(is_default_soul(&format!("\u{feff}\r\n{DEFAULT_SOUL}\r\n")));
        assert!(is_default_soul(&DEFAULT_SOUL.replace(" - ", " -- ")));
        assert!(is_default_soul(&DEFAULT_SOUL.replace(" - ", " \u{2014} ")));
        assert!(is_default_soul(LEGACY_SOUL));
        assert!(is_default_soul(&format!("{SCAFFOLD_HEAD}{SCAFFOLD_TAIL}")));
        assert!(is_default_soul(&format!(
            "{SCAFFOLD_HEAD}{SCAFFOLD_EXAMPLES}{SCAFFOLD_TAIL}"
        )));
        assert!(!is_default_soul(""));
        assert!(!is_default_soul("custom content"));
        assert!(!is_default_soul(&format!("{DEFAULT_SOUL}\nCustomization.")));
        assert!(!is_default_soul(
            &DEFAULT_SOUL.replace("direct", "indirect")
        ));
    }

    #[test]
    fn loopback_redirect_accepts_only_canonical_loopback_targets() -> HermesResult<()> {
        for uri in [
            "http://127.0.0.1:1024/callback",
            "https://127.0.0.1:65535/a/b-._~9",
            "https://[::1]:8080/callback",
            "http://localhost:3000/",
        ] {
            let redirect = validate_loopback_redirect_uri(uri)?;
            assert_eq!(redirect.as_string(), uri);
            assert!(redirect.port() >= 1024);
            assert_ne!(redirect.path(), "");
            assert_eq!(redirect.uses_tls(), uri.starts_with("https"));
        }
        let ipv6 = validate_loopback_redirect_uri("https://[::1]:8080/callback")?;
        assert_eq!(ipv6.host(), "::1");
        assert_eq!(ipv6.scheme(), "https");
        assert_eq!(ipv6.path(), "/callback");
        Ok(())
    }

    #[test]
    fn loopback_redirect_rejects_ambiguous_remote_or_noncanonical_uris() {
        for uri in [
            "ftp://127.0.0.1:8080/callback",
            "HTTP://127.0.0.1:8080/callback",
            "http://192.0.2.1:8080/callback",
            "http://127.0.0.2:8080/callback",
            "http://localhost:80/callback",
            "http://localhost/callback",
            "http://user@localhost:8080/callback",
            "http://user:pw@localhost:8080/callback",
            "http://localhost:8080/callback?code=value",
            "http://localhost:8080/callback#fragment",
            "http://localhost:8080",
            "http://localhost:8080//callback",
            "http://localhost:8080/./callback",
            "http://localhost:8080/a/../callback",
            "http://localhost:8080/call back",
            "http://localhost:08080/callback",
            "https://[::2]:8080/callback",
            "http://localhost:8080/callback\n",
        ] {
            assert!(
                validate_loopback_redirect_uri(uri).is_err(),
                "accepted {uri:?}"
            );
        }
    }

    #[test]
    fn sign_in_request_enforces_declared_nonempty_scope_subset() -> HermesResult<()> {
        let declared = BTreeSet::from(["read".to_owned(), "write".to_owned()]);
        let request = OAuthSignInRequest {
            redirect_uri: Some("https://[::1]:8443/callback".to_owned()),
            scopes: Some(vec![
                "write".to_owned(),
                "read".to_owned(),
                "write".to_owned(),
            ]),
        };
        assert!(request.validate(&declared).is_ok());
        assert_eq!(
            request.normalized_scopes(&declared)?,
            Some(vec!["write".to_owned(), "read".to_owned()])
        );
        let defaults = OAuthSignInRequest::default();
        assert!(defaults.validate(&declared).is_ok());
        assert_eq!(defaults.normalized_scopes(&declared)?, None);

        for scopes in [
            Vec::new(),
            vec!["other".to_owned()],
            vec![" read".to_owned()],
            vec!["read\n".to_owned()],
        ] {
            let invalid = OAuthSignInRequest {
                redirect_uri: None,
                scopes: Some(scopes),
            };
            assert!(invalid.validate(&declared).is_err());
        }
        let remote = OAuthSignInRequest {
            redirect_uri: Some("https://192.0.2.1:8443/callback".to_owned()),
            scopes: None,
        };
        assert!(remote.validate(&declared).is_err());
        Ok(())
    }

    #[test]
    fn oauth_snapshot_exposes_only_nonsecret_status_fields() {
        let snapshot = OAuthStatusSnapshot::new(
            vec!["read".to_owned()],
            true,
            Some("invalid_grant".to_owned()),
        );
        assert_eq!(snapshot.scopes, vec!["read"]);
        assert!(snapshot.refreshable);
        assert_eq!(snapshot.revoked_reason.as_deref(), Some("invalid_grant"));
        let empty = OAuthStatusSnapshot::default();
        assert_eq!(empty.scopes, Vec::<String>::new());
        assert!(!empty.refreshable);
        assert_eq!(empty.revoked_reason, None);
    }

    #[test]
    fn listener_close_drains_every_response_ciphertext_before_tls_teardown() -> HermesResult<()> {
        let mut state = LoopbackTlsListenerState::new();
        let first = state
            .begin_response()
            .ok_or_else(|| missing("first response"))?;
        let second = state
            .begin_response()
            .ok_or_else(|| missing("second response"))?;
        assert_eq!(state.in_flight_responses(), 2);

        state.close();
        assert!(state.is_closing());
        assert!(!state.is_closed());
        assert!(state.tls_active());
        assert_eq!(state.begin_response(), None);
        state.record_ciphertext_write(first, 128)?;
        state.record_ciphertext_write(second, 256)?;
        assert!(state.record_ciphertext_write(first, 0).is_err());

        state.finish_response(first)?;
        assert!(state.tls_active());
        assert!(!state.is_closed());
        assert!(state.record_ciphertext_write(first, 1).is_err());
        state.record_ciphertext_write(second, 64)?;
        state.finish_response(second)?;
        assert!(!state.tls_active());
        assert!(state.is_closed());
        assert!(state.record_ciphertext_write(second, 1).is_err());
        assert!(state.finish_response(second).is_err());
        Ok(())
    }

    #[test]
    fn listener_without_in_flight_response_closes_tls_immediately() {
        let mut state = LoopbackTlsListenerState::new();
        assert!(state.tls_active());
        state.close();
        assert!(!state.tls_active());
        assert!(state.is_closed());
        assert_eq!(state.begin_response(), None);
        assert_eq!(state.in_flight_responses(), 0);
    }

    #[test]
    fn hermes_state_standin_survives_every_release_before_1_3() -> HermesResult<()> {
        for version in ["v0.23.6", "v1.0.8", "v1.1.0", "v1.2.99"] {
            assert!(
                hermes_state_standin_supported(&SemVer::parse_tag(version)?),
                "{version}"
            );
        }
        assert!(!hermes_state_standin_supported(&SemVer::parse_tag(
            HERMES_STATE_STANDIN_REMOVAL_RELEASE
        )?));
        Ok(())
    }

    #[test]
    fn individual_prompt_limits_leave_restorable_spill_stubs() -> HermesResult<()> {
        let directory = tempdir()?;
        let mut registry = PluginSystemPromptRegistry::new();
        registry.register(PluginSystemPromptSection::new(
            "example.rules",
            "12345",
            Some(4),
            "example-plugin",
        )?)?;
        assert!(PluginSystemPromptSection::new("Bad", "x", None, "example-plugin").is_err());
        assert!(PluginSystemPromptSection::new("zero", "x", Some(0), "example-plugin").is_err());
        assert!(
            registry
                .register(PluginSystemPromptSection::new(
                    "example.rules",
                    "again",
                    None,
                    "other-plugin",
                )?)
                .is_err()
        );

        let rendered = registry.render(directory.path(), Some(8_000), None)?;
        assert_eq!(rendered.len(), 1);
        let stub = &rendered[0].content;
        assert!(stub.contains("example-plugin"), "{stub}");
        assert!(stub.contains("is not shown"), "{stub}");
        let path =
            prompt_spill_path(stub, directory.path()).ok_or_else(|| missing("spill path"))?;
        assert_eq!(fs::read_to_string(path)?, "12345\n");
        let framed = format_system_prompt_sections(&rendered);
        let restored = restore_system_prompt_sections(&framed, directory.path());
        assert_eq!(restored.len(), rendered.len());
        for (recovered, original) in restored.iter().zip(&rendered) {
            assert_eq!(recovered.id, original.id);
            assert_eq!(recovered.content, original.content);
            assert_eq!(recovered.position, original.position);
            assert_eq!(recovered.plugin, "persisted-prompt");
        }
        let long = vec![RenderedPluginSystemPromptSection {
            id: "long.section".to_owned(),
            content: "é".repeat(5_001),
            position: "after_memory".to_owned(),
            plugin: "example-plugin".to_owned(),
        }];
        let restored =
            restore_system_prompt_sections(&format_system_prompt_sections(&long), directory.path());
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].content, long[0].content);
        Ok(())
    }

    #[test]
    fn large_prompt_sections_give_way_first_and_render_deterministically() -> HermesResult<()> {
        let directory = tempdir()?;
        let huge = "h".repeat(900_000);
        let small = ["a".repeat(6_000), "b".repeat(6_000), "c".repeat(6_000)];
        let mut registry = PluginSystemPromptRegistry::new();
        registry.register(PluginSystemPromptSection::new(
            "a.huge",
            &huge,
            None,
            "example-plugin",
        )?)?;
        for (index, content) in small.iter().enumerate() {
            registry.register(PluginSystemPromptSection::new(
                &format!("b.small-{index:02}"),
                content,
                None,
                "example-plugin",
            )?)?;
        }
        let rendered = registry.render(directory.path(), Some(200_000), None)?;
        assert_eq!(rendered.len(), 4);
        assert!(rendered[0].content.contains("900,000"));
        for (item, expected) in rendered[1..].iter().zip(&small) {
            assert_eq!(&item.content, expected);
        }
        assert_eq!(
            registry.render(directory.path(), Some(200_000), None)?,
            rendered
        );
        let path = prompt_spill_path(&rendered[0].content, directory.path())
            .ok_or_else(|| missing("large spill path"))?;
        assert_eq!(fs::read_to_string(path)?, format!("{huge}\n"));

        let pinned = registry.render(directory.path(), Some(200_000), Some(3_000))?;
        assert!(
            pinned
                .iter()
                .all(|item| item.content.contains("is not shown"))
        );
        Ok(())
    }

    #[test]
    fn mcp_envelope_preserves_json_and_truncates_only_plain_text() -> HermesResult<()> {
        let rows = json!({"rows": vec!["x".repeat(90); 2_000]});
        let nested_json = serde_json::to_string(&rows)?;
        let answer = json!({"result": nested_json});
        let envelope = mcp_envelope(Some(&answer.to_string()));
        assert_eq!(envelope.get("ok"), Some(&Value::Bool(true)));
        assert_eq!(envelope.get("result"), answer.get("result"));
        assert_eq!(envelope.get("truncated"), None);

        let answer = json!({"result": "summary", "structuredContent": rows});
        let envelope = mcp_envelope(Some(&answer.to_string()));
        assert_eq!(envelope.get("result"), answer.get("result"));
        assert_eq!(
            envelope.get("structuredContent"),
            answer.get("structuredContent")
        );
        assert_eq!(envelope.get("truncated"), None);

        for (key, ok) in [("result", true), ("error", false)] {
            let mut object = Map::new();
            object.insert(key.to_owned(), Value::String("word ".repeat(60_000)));
            let envelope = mcp_envelope(Some(&Value::Object(object).to_string()));
            assert_eq!(envelope.get("ok"), Some(&Value::Bool(ok)));
            assert_eq!(envelope.get("truncated"), Some(&Value::Bool(true)));
            let text = envelope
                .get(key)
                .and_then(Value::as_str)
                .ok_or_else(|| missing("truncated MCP text"))?;
            assert!(text.starts_with("word word"), "{text}");
            assert!(text.contains("chars omitted"), "{text}");
            assert!(text.chars().count() <= DEFAULT_MCP_TEXT_RESULT_CHARS);
        }
        let short = json!({"result": "word ".repeat(15_000)});
        assert_eq!(
            mcp_envelope(Some(&short.to_string())).get("truncated"),
            None
        );
        Ok(())
    }
}
