//! One read-only connected-app call for scripts.
//!
//! The command behind this module runs exactly one tool and prints one JSON
//! document. It never starts a model, prompts, opens a browser, or performs an
//! interactive OAuth flow. A tool runs only when its own source labels it as a
//! read: a hosted connector must expose the freshest facet set `{"read"}` and an
//! MCP tool must come from a fully trusted server whose complete set of matching
//! tool definitions carries an exact `readOnlyHint: true`.
//!
//! All classifications are pure so callers can re-evaluate a fresh tool listing
//! after discovery finishes instead of trusting an earlier cache.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, McpServerConfig, SecretScope,
};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::McpToolDescriptor;

/// Prefix selecting a configured MCP server instead of a hosted connector.
pub const MCP_CONNECTOR_PREFIX: &str = "mcp:";

/// Overall budget for one connector read, in seconds.
pub const CONNECTOR_READ_TIMEOUT_SECS: u64 = 90;

/// Budget for connecting to and invoking one MCP server, in seconds.
pub const CONNECTOR_MCP_TIMEOUT_SECS: u64 = 60;

/// Exit code for a completed read.
pub const CONNECTOR_EXIT_OK: u8 = 0;

/// Exit code for a failed or refused read.
pub const CONNECTOR_EXIT_FAILURE: u8 = 1;

/// Exit code reserved for command-line usage errors.
pub const CONNECTOR_EXIT_USAGE: u8 = 2;

/// Exit code telling a script that a person must sign in first.
pub const CONNECTOR_EXIT_SIGN_IN: u8 = 3;

/// Sign-in guidance shared by hosted and MCP failures.
pub const CONNECTOR_SIGN_IN_MESSAGE: &str = "Run `hermes auth upgrade` to sign in.";

/// Maximum number of delivered files described in one result.
const MAX_CONNECTOR_FILES: usize = 5_000;

/// Maximum accepted connector portal response body.
const MAX_CONNECTOR_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum diagnostic characters kept from a remote failure.
const MAX_ERROR_MESSAGE_CHARS: usize = 1_000;

/// Resolve a caller-provided connector slug exactly the way the CLI does.
#[must_use]
pub fn normalize_connector_slug(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

/// Validate a hosted connector slug before it is placed in a URL path.
pub fn validate_connector_slug(raw: &str) -> Result<(), ConnectorReadError> {
    let valid = !raw.is_empty()
        && raw.len() <= 128
        && raw
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        && raw.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
        });
    if valid {
        Ok(())
    } else {
        Err(ConnectorReadError::new(
            "INVALID_CONNECTOR",
            format!("{raw:?} is not an app name."),
        ))
    }
}

/// One tool row from a hosted connector's live listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorToolRow {
    /// Portal tool slug.
    pub slug: String,
    /// Portal classification; only the exact value `read` is accepted.
    #[serde(default)]
    pub facet: String,
}

/// The freshest hosted connector tool listing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectorToolsListing {
    /// Connector slug the listing belongs to.
    pub connector: String,
    /// Every tool the portal currently reports for the connector.
    #[serde(default)]
    pub tools: Vec<ConnectorToolRow>,
}

/// A connector read failure rendered as structured JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnectorReadError {
    /// Stable machine-readable failure code.
    pub code: String,
    /// Human-readable, already sanitized failure message.
    pub message: String,
    /// Whether a person must sign in before retrying.
    pub sign_in: bool,
    /// Optional structured details, redacted before output.
    pub details: Option<Value>,
}

impl ConnectorReadError {
    /// Construct a non-sign-in failure.
    #[must_use]
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            sign_in: false,
            details: None,
        }
    }

    /// Construct a failure that tells the caller a person must sign in.
    #[must_use]
    pub fn sign_in(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            sign_in: true,
            details: None,
        }
    }

    /// Attach structured details to this failure.
    #[must_use]
    pub fn with_details(mut self, details: Value) -> Self {
        self.details = Some(details);
        self
    }

    /// Process exit code for this failure.
    ///
    /// Upstream maps every failed or refused read to `1`, bad usage to `2`, and
    /// a required sign-in to `3`.
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        if self.sign_in {
            CONNECTOR_EXIT_SIGN_IN
        } else {
            CONNECTOR_EXIT_FAILURE
        }
    }

    /// Render the `{"error": ...}` document printed on stdout.
    #[must_use]
    pub fn payload(&self) -> Value {
        let mut error = Map::new();
        error.insert("code".to_owned(), Value::String(self.code.clone()));
        error.insert("message".to_owned(), Value::String(self.message.clone()));
        if let Some(details) = self.details.as_ref().filter(|details| !details.is_null()) {
            error.insert("details".to_owned(), details.clone());
        }
        json!({"error": Value::Object(error)})
    }

    /// Redact owner-scoped secrets from the message and every detail string.
    #[must_use]
    pub fn redacted(mut self, secrets: &SecretScope) -> Self {
        self.message = sanitize_error_message(&self.message, secrets);
        if let Some(details) = self.details.as_mut() {
            strip_presigned_urls(details);
            redact_connector_value(details, secrets);
        }
        self
    }
}

impl fmt::Display for ConnectorReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ConnectorReadError {}

/// Hosted connector enablement for the active profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectorSettings {
    /// Whether the hosted connectors surface is enabled globally.
    pub enabled: bool,
    /// Hosted apps disabled for this profile only.
    pub disabled_connectors: BTreeSet<String>,
}

impl Default for ConnectorSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            disabled_connectors: BTreeSet::new(),
        }
    }
}

impl ConnectorSettings {
    /// Read `tools.connectors` from the profile configuration.
    #[must_use]
    pub fn from_config(config: &HermesConfig) -> Self {
        let raw = config
            .upstream
            .get("tools")
            .and_then(Value::as_object)
            .and_then(|tools| tools.get("connectors"));
        Self::from_raw(raw)
    }

    /// Parse the upstream boolean or object form, failing closed on malformed fields.
    ///
    /// An absent or null value keeps the permissive default. Present values
    /// that cannot be read unambiguously disable connectors entirely instead of
    /// falling back to the permissive default.
    #[must_use]
    pub fn from_raw(raw: Option<&Value>) -> Self {
        match raw {
            None | Some(Value::Null) => Self::default(),
            Some(Value::Bool(enabled)) => Self {
                enabled: *enabled,
                ..Self::default()
            },
            Some(Value::Object(object)) => Self::from_object(object),
            Some(_) => Self::disabled(),
        }
    }

    fn from_object(object: &Map<String, Value>) -> Self {
        let enabled = match object.get("enabled") {
            Some(Value::Bool(enabled)) => *enabled,
            Some(_) => return Self::disabled(),
            None => true,
        };
        let disabled_connectors = match object.get("disabled_connectors") {
            Some(value) => match parse_disabled_connectors(value) {
                Some(disabled) => disabled,
                None => return Self::disabled(),
            },
            None => BTreeSet::new(),
        };
        Self {
            enabled,
            disabled_connectors,
        }
    }

    const fn disabled() -> Self {
        Self {
            enabled: false,
            disabled_connectors: BTreeSet::new(),
        }
    }

    /// Whether this profile may use one hosted app.
    #[must_use]
    pub fn connector_allowed(&self, connector: &str) -> bool {
        !self
            .disabled_connectors
            .contains(&normalize_connector_slug(connector))
    }

    /// Apply the global and per-profile gates before any network request.
    pub fn check_connector(&self, connector: &str) -> Result<String, ConnectorReadError> {
        let connector = normalize_connector_slug(connector);
        validate_connector_slug(&connector)?;
        if !self.enabled {
            return Err(ConnectorReadError::new(
                "CONNECTORS_OFF",
                "Connectors are turned off in this agent's config.",
            ));
        }
        if !self.connector_allowed(&connector) {
            return Err(ConnectorReadError::new(
                "CONNECTOR_OFF_FOR_AGENT",
                format!("{connector} is turned off for this agent."),
            ));
        }
        Ok(connector)
    }
}

fn parse_disabled_connectors(value: &Value) -> Option<BTreeSet<String>> {
    let mut disabled = BTreeSet::new();
    match value {
        Value::String(list) => {
            for slug in list.split(',') {
                let slug = normalize_connector_slug(slug);
                if !slug.is_empty() {
                    disabled.insert(slug);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                let slug = normalize_connector_slug(item.as_str()?);
                if !slug.is_empty() {
                    disabled.insert(slug);
                }
            }
        }
        _ => return None,
    }
    Some(disabled)
}

/// Candidate portal slugs for a requested tool, in resolution order.
#[must_use]
pub fn vendor_slug_candidates(connector: &str, tool: &str) -> [String; 2] {
    [
        format!("{}_{}", connector.to_ascii_uppercase(), tool),
        tool.to_owned(),
    ]
}

/// Resolve the listed slug for a hosted tool that the freshest listing calls a read.
///
/// The complete facet set for the resolved slug must be exactly `{"read"}`. A
/// write, destructive, unclassified, mixed, or unknown facet is refused.
pub fn read_tool_slug(
    tools: &[ConnectorToolRow],
    connector: &str,
    tool: &str,
) -> Result<String, ConnectorReadError> {
    let mut facets: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for row in tools {
        facets
            .entry(row.slug.as_str())
            .or_default()
            .insert(row.facet.as_str());
    }
    let candidate = vendor_slug_candidates(connector, tool)
        .into_iter()
        .find(|candidate| facets.contains_key(candidate.as_str()));
    let Some(slug) = candidate else {
        return Err(ConnectorReadError::new(
            "TOOL_NOT_FOUND",
            format!("Nous Portal lists no {connector} tool called {tool}."),
        ));
    };
    let read_only = facets
        .get(slug.as_str())
        .is_some_and(|set| set.len() == 1 && set.contains("read"));
    if !read_only {
        return Err(ConnectorReadError::new(
            "NOT_READ_ONLY",
            format!("{slug} was not run: Nous Portal does not mark it as read-only."),
        ));
    }
    Ok(slug)
}

/// Fully trusted MCP server tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpTrust {
    /// Server labels are accepted.
    Full,
    /// Server labels are ignored and every tool is treated as write-capable.
    Untrusted,
}

impl McpTrust {
    /// Stable wire spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Untrusted => "untrusted",
        }
    }
}

/// Normalize a configured MCP trust value exactly like the agent runtime.
///
/// A missing value keeps the compatible `full` default; an empty, malformed, or
/// unrecognized value is `untrusted`.
#[must_use]
pub fn normalize_mcp_trust(raw: Option<&str>) -> McpTrust {
    match raw {
        None => McpTrust::Full,
        Some(value) if value.trim().eq_ignore_ascii_case("full") => McpTrust::Full,
        Some(_) => McpTrust::Untrusted,
    }
}

/// Evaluate a fresh MCP tool listing for one read-only invocation.
///
/// The caller must pass the listing returned after connection and discovery
/// completed, never an earlier cache. Every matching offered definition must
/// carry `readOnlyHint: true`; a missing listing or a closed session declines.
pub fn classify_mcp_read_tool(
    server_name: &str,
    tool_name: &str,
    trust: McpTrust,
    offered: Option<&[McpToolDescriptor]>,
    session_open: bool,
    expired: bool,
) -> Result<Vec<McpToolDescriptor>, ConnectorReadError> {
    if trust != McpTrust::Full {
        return Err(ConnectorReadError::new(
            "NOT_READ_ONLY",
            format!(
                "{tool_name} was not run: MCP server {server_name} is configured as untrusted, \
                 so its read-only labels do not count."
            ),
        ));
    }
    let Some(offered) = offered else {
        return Err(ConnectorReadError::new(
            "MCP_ERROR",
            format!("MCP server {server_name} returned no tool listing."),
        ));
    };
    let matching: Vec<&McpToolDescriptor> = offered
        .iter()
        .filter(|descriptor| descriptor.name == tool_name)
        .collect();
    if matching.is_empty() {
        return Err(ConnectorReadError::new(
            "TOOL_NOT_FOUND",
            format!("MCP server {server_name} offers no tool called {tool_name}."),
        ));
    }
    if matching
        .iter()
        .any(|descriptor| !descriptor.read_only_hint())
    {
        return Err(ConnectorReadError::new(
            "NOT_READ_ONLY",
            format!(
                "{tool_name} was not run: MCP server {server_name} does not mark every matching \
                 definition as read-only."
            ),
        ));
    }
    if expired {
        return Err(ConnectorReadError::new(
            "TIMEOUT",
            format!("MCP server {server_name} did not answer in time."),
        ));
    }
    if !session_open {
        return Err(ConnectorReadError::new(
            "MCP_ERROR",
            format!("MCP server {server_name} disconnected before the read."),
        ));
    }
    Ok(matching.into_iter().cloned().collect())
}

/// Whether one tool survives the configured include/exclude name filter.
///
/// Malformed filters fail closed and expose nothing. An explicit include list
/// wins over exclude, matching the agent runtime.
#[must_use]
pub fn mcp_tool_offered(config: &McpServerConfig, tool: &str) -> bool {
    if !config.allowed_tools.is_empty() && !config.allowed_tools.iter().any(|name| name == tool) {
        return false;
    }
    let Some(filters) = config.tools.as_ref() else {
        return true;
    };
    let Some(filters) = filters.as_object() else {
        return false;
    };
    if let Some(include) = filters.get("include") {
        let Some(patterns) = name_patterns(include) else {
            return false;
        };
        return patterns
            .iter()
            .any(|pattern| matches_name_pattern(tool, pattern));
    }
    if let Some(exclude) = filters.get("exclude") {
        let Some(patterns) = name_patterns(exclude) else {
            return false;
        };
        return !patterns
            .iter()
            .any(|pattern| matches_name_pattern(tool, pattern));
    }
    true
}

fn name_patterns(raw: &Value) -> Option<Vec<String>> {
    match raw {
        Value::String(pattern) => Some(vec![pattern.clone()]),
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect(),
        _ => None,
    }
}

fn matches_name_pattern(name: &str, pattern: &str) -> bool {
    let name: Vec<char> = name.chars().collect();
    let mut matched = vec![false; name.len().saturating_add(1)];
    matched[0] = true;
    for character in pattern.chars() {
        let mut next = vec![false; name.len().saturating_add(1)];
        match character {
            '*' => {
                next[0] = matched[0];
                for index in 1..=name.len() {
                    next[index] = matched[index] || next[index - 1];
                }
            }
            '?' => {
                next[1..=name.len()].copy_from_slice(&matched[..name.len()]);
            }
            literal => {
                for index in 1..=name.len() {
                    next[index] = matched[index - 1] && name[index - 1] == literal;
                }
            }
        }
        matched = next;
    }
    matched[name.len()]
}

/// Return whether the configured cost for one tool has a nonzero upper bound.
///
/// Costs may be a number, `[low, high]`, or `{"credits": ..., "note": ...}`.
/// A malformed table fails closed instead of running an unpriced tool.
pub fn mcp_tool_is_paid(config: &McpServerConfig, tool: &str) -> Result<bool, ConnectorReadError> {
    for (name, raw_cost) in &config.tool_costs {
        let (_, high) = parse_tool_cost(raw_cost).map_err(|detail| {
            ConnectorReadError::new(
                "INVALID_CONFIG",
                format!("MCP server cost for {name:?} is invalid: {detail}"),
            )
        })?;
        if name == tool && high > 0.0 {
            return Ok(true);
        }
    }
    Ok(false)
}

fn parse_tool_cost(raw: &Value) -> Result<(f64, f64), String> {
    match raw {
        Value::Number(number) => {
            let amount = valid_cost_number(number.as_f64(), "cost")?;
            Ok((amount, amount))
        }
        Value::Array(range) => {
            if range.len() != 2 {
                return Err("range must be [min, max]".to_owned());
            }
            let low = valid_cost_number(range[0].as_f64(), "range minimum")?;
            let high = valid_cost_number(range[1].as_f64(), "range maximum")?;
            if low > high {
                return Err("range must have min <= max".to_owned());
            }
            Ok((low, high))
        }
        Value::Object(cost) => {
            if cost
                .keys()
                .any(|key| !matches!(key.as_str(), "credits" | "note"))
            {
                return Err("object cost accepts only credits and note".to_owned());
            }
            if let Some(note) = cost.get("note")
                && !note.is_string()
            {
                return Err("cost note must be a string".to_owned());
            }
            let credits = cost
                .get("credits")
                .ok_or_else(|| "object cost requires credits".to_owned())?
                .as_f64();
            let amount = valid_cost_number(credits, "credits")?;
            Ok((amount, amount))
        }
        _ => Err("cost must be a number, [min, max], or {credits, note}".to_owned()),
    }
}

fn valid_cost_number(raw: Option<f64>, label: &str) -> Result<f64, String> {
    let Some(value) = raw else {
        return Err(format!("{label} must be a finite non-negative number"));
    };
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{label} must be a finite non-negative number"));
    }
    Ok(value)
}

/// Map an MCP transport failure to the structured read contract.
///
/// Authentication failures become sign-in errors (exit `3`); every other
/// failure stays an `MCP_ERROR` (exit `1`). The returned message is redacted
/// with the owner scope.
#[must_use]
pub fn mcp_read_error(
    server_name: &str,
    raw_error: &str,
    secrets: &SecretScope,
) -> ConnectorReadError {
    let clean = sanitize_error_message(raw_error, secrets);
    if mcp_failure_is_auth(&clean) {
        ConnectorReadError::sign_in(
            "SIGN_IN_REQUIRED",
            format!(
                "MCP server {server_name} refused the sign-in. Run `hermes mcp login \
                 {server_name}` or update its credentials."
            ),
        )
    } else {
        ConnectorReadError::new("MCP_ERROR", clean)
    }
}

/// Map a typed MCP failure, preserving the distinct timeout and sign-in codes.
#[must_use]
pub fn mcp_transport_failure(
    server_name: &str,
    error: &HermesError,
    secrets: &SecretScope,
) -> ConnectorReadError {
    if matches!(error, HermesError::Timeout(_)) {
        return ConnectorReadError::new(
            "TIMEOUT",
            format!("MCP server {server_name} did not answer in time."),
        );
    }
    mcp_read_error(server_name, &error.to_string(), secrets)
}

/// Whether an MCP failure text identifies an expired or rejected sign-in.
#[must_use]
pub fn mcp_failure_is_auth(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    [
        "401",
        "unauthorized",
        "authentication required",
        "credentials rejected",
        "invalid_token",
        "invalid token",
        "sign-in required",
        "sign in required",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

/// Render a successful MCP tool result.
pub fn mcp_result_payload(
    server_name: &str,
    tool_name: &str,
    result: Value,
    secrets: &SecretScope,
) -> Result<Value, ConnectorReadError> {
    let tool_error = match result.get("isError") {
        None | Some(Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => {
            return Err(ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The MCP tool returned an invalid error marker.",
            ));
        }
    };
    if tool_error {
        let message = result
            .get("content")
            .and_then(Value::as_array)
            .map(|blocks| {
                blocks
                    .iter()
                    .filter_map(|block| block.get("text").and_then(Value::as_str))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|text| !text.trim().is_empty())
            .unwrap_or_else(|| "The tool reported an error.".to_owned());
        return Err(ConnectorReadError::new(
            "TOOL_ERROR",
            sanitize_error_message(&message, secrets),
        ));
    }
    let mut data = result;
    strip_presigned_urls(&mut data);
    let mut payload = json!({
        "connector": format!("{MCP_CONNECTOR_PREFIX}{server_name}"),
        "tool": tool_name,
        "data": data,
    });
    redact_connector_value(&mut payload, secrets);
    Ok(payload)
}

/// The block-bounded output of one hosted gateway call.
pub fn connector_result_payload(
    connector: &str,
    tool: &str,
    result: &Value,
    secrets: &SecretScope,
) -> Result<Value, ConnectorReadError> {
    let Some(object) = result.as_object() else {
        return Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            "The connector gateway returned no result.",
        ));
    };
    if let Some(error) = object.get("error").filter(|error| !error.is_null()) {
        return Err(gateway_result_error(connector, error, secrets));
    }
    let data = object.get("data").cloned().unwrap_or(Value::Null);
    let file_metadata = object
        .get("files")
        .filter(|files| !files.is_null())
        .map(delivered_file_metadata)
        .transpose()?
        .unwrap_or_default();
    let data = replace_file_markers(&data, &file_metadata);

    let mut output = Map::new();
    output.insert("connector".to_owned(), Value::String(connector.to_owned()));
    output.insert("tool".to_owned(), Value::String(tool.to_owned()));
    output.insert("data".to_owned(), data);
    if let Some(account) = object.get("account").filter(|value| !value.is_null()) {
        output.insert("account".to_owned(), account.clone());
    }
    if let Some(data_use) = object
        .get("data_use")
        .or_else(|| object.get("dataUse"))
        .filter(|value| !value.is_null())
    {
        output.insert("data_use".to_owned(), data_use.clone());
    }
    if let Some(untrusted) = object.get("untrusted") {
        if !untrusted.is_boolean() {
            return Err(ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The connector gateway returned an invalid untrusted marker.",
            ));
        }
        output.insert("untrusted".to_owned(), untrusted.clone());
    }
    if !file_metadata.is_empty() {
        output.insert("files".to_owned(), Value::Array(file_metadata));
    }
    let mut payload = Value::Object(output);
    strip_presigned_urls(&mut payload);
    redact_connector_value(&mut payload, secrets);
    Ok(payload)
}

fn gateway_result_error(
    connector: &str,
    error: &Value,
    secrets: &SecretScope,
) -> ConnectorReadError {
    let code = error
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INVALID_RESPONSE");
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("The connector gateway returned an error.");
    let sign_in = matches!(
        code,
        "CONNECTION_REQUIRED"
            | "CONNECTION_EXPIRED"
            | "SETUP_REQUIRED"
            | "SIGN_IN_REQUIRED"
            | "NO_TOKEN"
            | "AUTH_REQUIRED"
            | "UNAUTHORIZED"
    );
    let clean = sanitize_error_message(message, secrets);
    let details = error
        .get("details")
        .filter(|details| !details.is_null())
        .cloned();
    let error = if matches!(code, "CONNECTION_REQUIRED" | "CONNECTION_EXPIRED") {
        let retry = if code == "CONNECTION_EXPIRED" {
            " --reconnect"
        } else {
            ""
        };
        ConnectorReadError::sign_in(
            code,
            format!(
                "Run `hermes connectors connect {connector}{retry}` to sign in to {connector}."
            ),
        )
    } else if sign_in {
        ConnectorReadError::sign_in(code, clean)
    } else {
        ConnectorReadError::new(code, clean)
    };
    match details {
        Some(details) => error.with_details(details),
        None => error,
    }
}

fn delivered_file_metadata(files: &Value) -> Result<Vec<Value>, ConnectorReadError> {
    let Some(files) = files.as_array() else {
        return Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            "The connector gateway returned an invalid file list.",
        ));
    };
    if files.len() > MAX_CONNECTOR_FILES {
        return Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            "The connector gateway returned too many files.",
        ));
    }
    files
        .iter()
        .map(|file| {
            let Some(file) = file.as_object() else {
                return Err(ConnectorReadError::new(
                    "INVALID_RESPONSE",
                    "The connector gateway returned an invalid file entry.",
                ));
            };
            let name = file.get("name").and_then(Value::as_str).ok_or_else(|| {
                ConnectorReadError::new(
                    "INVALID_RESPONSE",
                    "The connector gateway returned a file without a name.",
                )
            })?;
            let mimetype = file
                .get("mimetype")
                .and_then(Value::as_str)
                .unwrap_or("application/octet-stream");
            let mut metadata = Map::new();
            metadata.insert("name".to_owned(), Value::String(name.to_owned()));
            metadata.insert("mimetype".to_owned(), Value::String(mimetype.to_owned()));
            if let Some(size) = file.get("size").filter(|size| !size.is_null()) {
                if !size.is_number() {
                    return Err(ConnectorReadError::new(
                        "INVALID_RESPONSE",
                        "The connector gateway returned a file with an invalid size.",
                    ));
                }
                metadata.insert("size".to_owned(), size.clone());
            }
            Ok(Value::Object(metadata))
        })
        .collect()
}

/// Replace `{"hermes_file": N}` markers with saved file metadata and never a URL.
#[must_use]
pub fn replace_file_markers(value: &Value, files: &[Value]) -> Value {
    match value {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| replace_file_markers(item, files))
                .collect(),
        ),
        Value::Object(object) => {
            if object.len() == 1
                && let Some(index) = object.get("hermes_file").and_then(Value::as_u64)
                && let Ok(index) = usize::try_from(index)
                && let Some(file) = files.get(index)
            {
                return file.clone();
            }
            Value::Object(
                object
                    .iter()
                    .map(|(key, child)| (key.clone(), replace_file_markers(child, files)))
                    .collect(),
            )
        }
        _ => value.clone(),
    }
}

/// Remove pre-signed download links from any JSON value.
///
/// URL-named object fields whose value is a signed link are dropped entirely;
/// signed links embedded in ordinary strings become `[REDACTED_URL]`.
pub fn strip_presigned_urls(value: &mut Value) {
    match value {
        Value::Object(object) => {
            let signed_fields: Vec<String> = object
                .iter()
                .filter(|(key, child)| {
                    url_like_key(key) && child.as_str().is_some_and(looks_like_presigned_url)
                })
                .map(|(key, _)| key.clone())
                .collect();
            for key in signed_fields {
                object.remove(&key);
            }
            for child in object.values_mut() {
                strip_presigned_urls(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_presigned_urls(item);
            }
        }
        Value::String(text) if looks_like_presigned_url(text) => {
            "[REDACTED_URL]".clone_into(text);
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn url_like_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.contains("url") || matches!(lower.as_str(), "href" | "link" | "download")
}

fn looks_like_presigned_url(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://")) {
        return false;
    }
    [
        "x-amz-signature",
        "x-goog-signature",
        "x-amz-credential",
        "signature=",
        "sig=",
        "token=",
        "expires=",
        "key-pair-id=",
        "policy=",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

/// Recursively redact owner-scoped secrets from JSON strings and credential keys.
pub fn redact_connector_value(value: &mut Value, secrets: &SecretScope) {
    match value {
        Value::String(text) => *text = redact_text(text, secrets),
        Value::Array(items) => {
            for item in items {
                redact_connector_value(item, secrets);
            }
        }
        Value::Object(object) => {
            let sensitive: Vec<String> = object
                .keys()
                .filter(|key| sensitive_key(key))
                .cloned()
                .collect();
            for key in sensitive {
                object.insert(key, Value::String("[REDACTED]".to_owned()));
            }
            for child in object.values_mut() {
                redact_connector_value(child, secrets);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization"
            | "cookie"
            | "credential"
            | "credentials"
            | "passphrase"
            | "password"
            | "secret"
            | "token"
            | "api_key"
            | "apikey"
            | "private_key"
            | "client_secret"
    ) || lower.ends_with("_api_key")
        || lower.ends_with("-api_key")
        || lower.ends_with("apikey")
        || lower.ends_with("_token")
        || lower.ends_with("-token")
        || lower.ends_with("_secret")
        || lower.ends_with("-secret")
        || lower.ends_with("_password")
        || lower.ends_with("-password")
        || lower.ends_with("_private_key")
}

fn sanitize_error_message(raw: &str, secrets: &SecretScope) -> String {
    redact_text(&strip_presigned_urls_in_text(raw), secrets)
        .chars()
        .filter(|character| !character.is_control())
        .take(MAX_ERROR_MESSAGE_CHARS)
        .collect()
}

fn strip_presigned_urls_in_text(raw: &str) -> String {
    let mut output = String::with_capacity(raw.len());
    let mut cursor = 0;
    // ASCII lowercasing preserves byte offsets, so matches found in `lower`
    // slice the original text and the scheme itself is matched case-insensitively.
    let lower = raw.to_ascii_lowercase();
    while cursor < raw.len() {
        let remaining = &raw[cursor..];
        let next_http = lower[cursor..].find("http://");
        let next_https = lower[cursor..].find("https://");
        let offset = match (next_http, next_https) {
            (Some(http), Some(https)) => Some(http.min(https)),
            (Some(http), None) => Some(http),
            (None, Some(https)) => Some(https),
            (None, None) => None,
        };
        let Some(offset) = offset else {
            output.push_str(remaining);
            break;
        };
        let start = cursor.saturating_add(offset);
        output.push_str(&raw[cursor..start]);
        let end = raw[start..].find(|character: char| {
            character.is_whitespace()
                || matches!(character, '"' | '\'' | '<' | '>' | ')' | ']' | '}' | ',')
        });
        let end = end.map_or(raw.len(), |end| start.saturating_add(end));
        let candidate = &raw[start..end];
        if looks_like_presigned_url(candidate) {
            output.push_str("[REDACTED_URL]");
        } else {
            output.push_str(candidate);
        }
        cursor = end;
    }
    output
}

fn redact_text(raw: &str, secrets: &SecretScope) -> String {
    Redactor::redact_text(raw, Some(secrets))
}

/// Return why this host must not run the profile, if a marker says so.
///
/// The marker is `<hermes base>/profiles_run_elsewhere/<profile>.json`. A
/// marker that cannot be read still refuses; a marker folder that cannot be
/// listed refuses every profile except on a permission error (that process is
/// the backend running elsewhere and deliberately cannot see the folder).
#[must_use]
pub fn profile_run_elsewhere_refusal(home: &HermesHome) -> Option<String> {
    let base = if home.profile() == DEFAULT_PROFILE {
        home.root().to_path_buf()
    } else {
        home.root()
            .parent()
            .and_then(Path::parent)
            .map_or_else(|| home.root().to_path_buf(), Path::to_path_buf)
    };
    let folder = base.join("profiles_run_elsewhere");
    match std::fs::read_dir(&folder) {
        Ok(_) => {}
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            return None;
        }
        Err(_) => {
            return Some(format!(
                "Profile '{}' runs elsewhere: the host cannot tell whether a plugin runs its \
                 backend, so it does not run the profile here.",
                home.profile()
            ));
        }
    }
    let marker = folder.join(format!("{}.json", home.profile()));
    marker.symlink_metadata().ok()?;
    Some(format!(
        "Profile '{}' runs elsewhere: a plugin runs its backend, so it does not run on this host. \
         Use the profile from the desktop app, or turn the plugin off to run it here.",
        home.profile()
    ))
}

/// Transport used by the hosted connector reader.
#[async_trait]
pub trait HostedConnectorTransport: Send + Sync {
    /// Prove the caller is signed in before any listing request.
    async fn require_authentication(&self) -> Result<(), ConnectorReadError> {
        Ok(())
    }

    /// Ask the portal for the connector's freshest tool listing.
    async fn tools(&self, connector: &str) -> Result<ConnectorToolsListing, ConnectorReadError>;

    /// Execute one already-classified read-only tool.
    async fn execute(
        &self,
        connector: &str,
        tool: &str,
        arguments: Value,
        expired: &AtomicBool,
    ) -> Result<Value, ConnectorReadError>;
}

/// Read one hosted connector tool, re-checking the freshest listing and the
/// cancellation flag before the request is sent.
pub async fn read_hosted_connector(
    connector: &str,
    tool: &str,
    arguments: Value,
    settings: &ConnectorSettings,
    transport: &dyn HostedConnectorTransport,
    expired: &AtomicBool,
    secrets: &SecretScope,
) -> Result<Value, ConnectorReadError> {
    let connector = settings.check_connector(connector)?;
    transport.require_authentication().await?;
    let listing = transport.tools(&connector).await?;
    if listing.connector != connector {
        return Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            format!("Nous Portal did not answer for {connector}."),
        ));
    }
    let slug = read_tool_slug(&listing.tools, &connector, tool)?;
    if expired.load(Ordering::SeqCst) {
        return Err(ConnectorReadError::new(
            "TIMEOUT",
            format!("{connector} did not answer in time."),
        ));
    }
    let result = transport
        .execute(&connector, &slug, arguments, expired)
        .await?;
    connector_result_payload(&connector, &slug, &result, secrets)
}

/// Minimal HTTP transport for Nous Portal connector routes.
pub struct HttpHostedConnectorTransport {
    origin: Url,
    token: Zeroizing<String>,
    client: reqwest::Client,
}

impl HttpHostedConnectorTransport {
    /// Build an SSRF-checked transport for one portal origin and bearer token.
    pub fn new(base_url: &str, token: &str) -> Result<Self, ConnectorReadError> {
        if token.trim().is_empty() {
            return Err(ConnectorReadError::sign_in(
                "SIGN_IN_REQUIRED",
                CONNECTOR_SIGN_IN_MESSAGE,
            ));
        }
        let base_url = base_url.trim().trim_end_matches('/');
        let parsed = Url::parse(base_url).map_err(|_| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL is invalid.",
            )
        })?;
        if parsed.query().is_some() || parsed.fragment().is_some() {
            return Err(ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL is invalid.",
            ));
        }
        let allow_private = parsed.host().is_some_and(|host| match host {
            url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
            url::Host::Ipv4(address) => address.is_loopback(),
            url::Host::Ipv6(address) => address.is_loopback(),
        });
        let origin = SsrfPolicy::validate_url(base_url, allow_private).map_err(|_| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL is not allowed.",
            )
        })?;
        let client = reqwest::Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|_| {
                ConnectorReadError::new(
                    "CONNECTORS_UNAVAILABLE",
                    "The connector portal client could not be created.",
                )
            })?;
        Ok(Self {
            origin,
            token: Zeroizing::new(token.to_owned()),
            client,
        })
    }

    fn url_for(&self, path: &str) -> Url {
        let mut url = self.origin.clone();
        let base = self.origin.path().trim_end_matches('/');
        url.set_path(&format!("{base}{path}"));
        url.set_query(None);
        url.set_fragment(None);
        url
    }

    fn scrub(&self, raw: &str) -> String {
        raw.replace(self.token.as_str(), "[REDACTED]")
    }

    async fn send(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        not_found_code: &str,
    ) -> Result<Value, ConnectorReadError> {
        let url = self.url_for(path);
        let mut request = self
            .client
            .request(method, url)
            .bearer_auth(self.token.as_str())
            .header(reqwest::header::ACCEPT, "application/json");
        if let Some(body) = body {
            request = request.json(body);
        }
        let mut response = request.send().await.map_err(|error| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                self.scrub(&format!("The connector portal did not answer: {error}")),
            )
        })?;
        let status = response.status();
        if response
            .content_length()
            .is_some_and(|length| length > MAX_CONNECTOR_RESPONSE_BYTES as u64)
        {
            return Err(ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The connector portal returned an oversized response.",
            ));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|error| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                self.scrub(&format!(
                    "The connector portal response was unreadable: {error}"
                )),
            )
        })? {
            if bytes.len().saturating_add(chunk.len()) > MAX_CONNECTOR_RESPONSE_BYTES {
                return Err(ConnectorReadError::new(
                    "INVALID_RESPONSE",
                    "The connector portal returned an oversized response.",
                ));
            }
            bytes.extend_from_slice(chunk.as_ref());
        }
        let payload = serde_json::from_slice::<Value>(&bytes).ok();
        if !status.is_success() {
            return Err(self.status_error(status, payload.as_ref(), not_found_code));
        }
        payload.ok_or_else(|| {
            ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The connector portal returned invalid JSON.",
            )
        })
    }

    fn status_error(
        &self,
        status: reqwest::StatusCode,
        payload: Option<&Value>,
        not_found_code: &str,
    ) -> ConnectorReadError {
        let detail = payload.and_then(|payload| {
            payload
                .get("error")
                .filter(|error| error.is_object())
                .or(Some(payload))
        });
        let code = detail
            .and_then(|detail| detail.get("code"))
            .and_then(Value::as_str)
            .map_or_else(
                || {
                    if status == reqwest::StatusCode::UNAUTHORIZED
                        || status == reqwest::StatusCode::FORBIDDEN
                    {
                        "SIGN_IN_REQUIRED".to_owned()
                    } else if status == reqwest::StatusCode::NOT_FOUND {
                        not_found_code.to_owned()
                    } else {
                        "HTTP_ERROR".to_owned()
                    }
                },
                str::to_owned,
            );
        let message = detail
            .and_then(|detail| detail.get("message"))
            .and_then(Value::as_str)
            .map_or_else(
                || format!("The connector portal returned HTTP {status}."),
                str::to_owned,
            );
        let message = self.scrub(&message);
        if status == reqwest::StatusCode::UNAUTHORIZED
            || status == reqwest::StatusCode::FORBIDDEN
            || matches!(
                code.as_str(),
                "CONNECTION_REQUIRED"
                    | "CONNECTION_EXPIRED"
                    | "SETUP_REQUIRED"
                    | "SIGN_IN_REQUIRED"
                    | "NO_TOKEN"
            )
        {
            return ConnectorReadError::sign_in(code, message);
        }
        ConnectorReadError::new(code, message)
    }
}

#[async_trait]
impl HostedConnectorTransport for HttpHostedConnectorTransport {
    async fn require_authentication(&self) -> Result<(), ConnectorReadError> {
        if self.token.trim().is_empty() {
            return Err(ConnectorReadError::sign_in(
                "SIGN_IN_REQUIRED",
                CONNECTOR_SIGN_IN_MESSAGE,
            ));
        }
        Ok(())
    }

    async fn tools(&self, connector: &str) -> Result<ConnectorToolsListing, ConnectorReadError> {
        let path = format!("/api/v1/connectors/{connector}/tools");
        let payload = self
            .send(reqwest::Method::GET, &path, None, "CONNECTORS_UNAVAILABLE")
            .await?;
        let object = payload.as_object().ok_or_else(|| {
            ConnectorReadError::new(
                "INVALID_RESPONSE",
                "Nous Portal returned an invalid tool listing.",
            )
        })?;
        let connector_value = object
            .get("connector")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ConnectorReadError::new(
                    "INVALID_RESPONSE",
                    "Nous Portal returned an invalid tool listing.",
                )
            })?;
        let tools = object
            .get("tools")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                ConnectorReadError::new("INVALID_RESPONSE", "Nous Portal returned no tool listing.")
            })?;
        let tools = serde_json::from_value::<Vec<ConnectorToolRow>>(Value::Array(tools.clone()))
            .map_err(|_| {
                ConnectorReadError::new(
                    "INVALID_RESPONSE",
                    "Nous Portal returned an invalid tool listing.",
                )
            })?;
        Ok(ConnectorToolsListing {
            connector: connector_value.to_owned(),
            tools,
        })
    }

    async fn execute(
        &self,
        connector: &str,
        tool: &str,
        arguments: Value,
        expired: &AtomicBool,
    ) -> Result<Value, ConnectorReadError> {
        if expired.load(Ordering::SeqCst) {
            return Err(ConnectorReadError::new(
                "TIMEOUT",
                format!("{connector} did not answer in time."),
            ));
        }
        let body = json!({
            "call": {
                "connector": connector,
                "tool": tool,
                "arguments": arguments,
            }
        });
        let payload = self
            .send(
                reqwest::Method::POST,
                "/api/v1/connectors/execute",
                Some(&body),
                "TOOL_NOT_FOUND",
            )
            .await?;
        if let Some(result) = payload.get("result").filter(|result| result.is_object()) {
            return Ok(result.clone());
        }
        if let Some(result) = payload
            .get("results")
            .and_then(Value::as_array)
            .and_then(|results| results.first())
            .filter(|result| result.is_object())
        {
            return Ok(result.clone());
        }
        Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            "The connector gateway returned no result.",
        ))
    }
}

/// Convenience wrapper exposing the hosted transport's auth check for callers
/// that construct it in a separate module.
pub async fn require_hosted_authentication(
    transport: &dyn HostedConnectorTransport,
) -> Result<(), ConnectorReadError> {
    transport.require_authentication().await
}

/// Construct a Hermes error for a missing or disabled MCP server.
pub fn mcp_server_not_found(name: &str) -> ConnectorReadError {
    ConnectorReadError::new(
        "SERVER_NOT_FOUND",
        format!("No enabled MCP server is called {name:?}."),
    )
}

/// Return true when `error` is an MCP protocol or transport failure.
#[must_use]
pub fn is_mcp_transport_error(error: &HermesError) -> bool {
    matches!(
        error,
        HermesError::Tool(_) | HermesError::Protocol(_) | HermesError::Timeout(_)
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use serde_json::json;

    use super::*;
    use crate::McpToolDescriptor;

    fn row(slug: &str, facet: &str) -> ConnectorToolRow {
        ConnectorToolRow {
            slug: slug.to_owned(),
            facet: facet.to_owned(),
        }
    }

    fn descriptor(name: &str, read_only: Option<bool>) -> McpToolDescriptor {
        let mut descriptor = McpToolDescriptor::new(name, "", json!({"type": "object"}));
        descriptor.annotations = read_only.map(|read_only| json!({"readOnlyHint": read_only}));
        descriptor
    }

    fn scope_with_secret() -> SecretScope {
        let mut scope = SecretScope::in_memory();
        scope
            .set("CONNECTOR_TEST_SECRET", "never-print-this-value")
            .unwrap();
        scope
    }

    #[test]
    fn read_only_hint_accepts_only_an_exact_boolean_true() {
        let mut descriptor = McpToolDescriptor::new("echo", "", json!({"type": "object"}));
        assert!(!descriptor.read_only_hint());
        for annotations in [
            json!({"readOnlyHint": true}),
            json!({"read_only_hint": true}),
        ] {
            descriptor.annotations = Some(annotations);
            assert!(descriptor.read_only_hint());
        }
        for annotations in [
            json!({"readOnlyHint": "true"}),
            json!({"readOnlyHint": 1}),
            json!({"readOnlyHint": false}),
            json!({"readOnlyHint": true, "destructiveHint": true}),
            json!(["readOnlyHint", true]),
        ] {
            descriptor.annotations = Some(annotations.clone());
            if annotations.get("destructiveHint").is_some() {
                assert!(descriptor.read_only_hint());
            } else {
                assert!(!descriptor.read_only_hint(), "{annotations}");
            }
        }
    }

    #[test]
    fn hosted_read_resolves_vendor_and_bare_slugs() {
        let tools = vec![row("GMAIL_FETCH_EMAILS", "read")];
        assert_eq!(
            read_tool_slug(&tools, "gmail", "GMAIL_FETCH_EMAILS").unwrap(),
            "GMAIL_FETCH_EMAILS"
        );
        assert_eq!(
            read_tool_slug(&tools, "gmail", "FETCH_EMAILS").unwrap(),
            "GMAIL_FETCH_EMAILS"
        );
    }

    #[test]
    fn every_hosted_facet_but_exactly_read_is_refused() {
        for facet in [
            "write",
            "destructive",
            "unclassified",
            "a-facet-from-a-newer-portal",
        ] {
            let error =
                read_tool_slug(&[row("GMAIL_GET_X", facet)], "gmail", "GMAIL_GET_X").unwrap_err();
            assert_eq!(error.code, "NOT_READ_ONLY");
        }
        let mixed = [row("GMAIL_GET_X", "read"), row("GMAIL_GET_X", "write")];
        assert_eq!(
            read_tool_slug(&mixed, "gmail", "GMAIL_GET_X")
                .unwrap_err()
                .code,
            "NOT_READ_ONLY"
        );
        assert_eq!(
            read_tool_slug(&[], "gmail", "GMAIL_GET_X")
                .unwrap_err()
                .code,
            "TOOL_NOT_FOUND"
        );
    }

    #[test]
    fn hosted_settings_enforce_global_and_per_profile_gates() {
        let mut config = HermesConfig::default();
        config.upstream.insert(
            "tools".to_owned(),
            json!({"connectors": {"enabled": false}}),
        );
        let settings = ConnectorSettings::from_config(&config);
        assert_eq!(
            settings.check_connector("gmail").unwrap_err().code,
            "CONNECTORS_OFF"
        );

        config.upstream.insert(
            "tools".to_owned(),
            json!({"connectors": {"disabled_connectors": "gmail, slack"}}),
        );
        let settings = ConnectorSettings::from_config(&config);
        assert_eq!(
            settings.check_connector("gmail").unwrap_err().code,
            "CONNECTOR_OFF_FOR_AGENT"
        );
        assert!(settings.check_connector("notion").is_ok());
        assert_eq!(
            settings.check_connector("../gmail").unwrap_err().code,
            "INVALID_CONNECTOR"
        );
    }

    #[test]
    fn hosted_settings_fail_closed_on_malformed_values() {
        for raw in [
            json!({"enabled": {}}),
            json!({"enabled": null}),
            json!({"enabled": []}),
            json!({"enabled": 1}),
            json!({"enabled": "enabled"}),
            json!({"disabled_connectors": {}}),
            json!({"disabled_connectors": null}),
            json!({"disabled_connectors": 7}),
            json!({"disabled_connectors": ["gmail", 7]}),
            json!({"disabled_connectors": [["gmail"]]}),
        ] {
            let settings = ConnectorSettings::from_raw(Some(&raw));
            assert!(!settings.enabled, "{raw} must fail closed");
            assert_eq!(
                settings.check_connector("gmail").unwrap_err().code,
                "CONNECTORS_OFF",
                "{raw}"
            );
        }

        for raw in [json!(["gmail"]), json!("gmail, slack"), json!(7)] {
            let mut config = HermesConfig::default();
            config
                .upstream
                .insert("tools".to_owned(), json!({"connectors": raw.clone()}));
            let settings = ConnectorSettings::from_config(&config);
            assert!(!settings.enabled, "{raw} must fail closed");
            assert_eq!(
                settings.check_connector("gmail").unwrap_err().code,
                "CONNECTORS_OFF",
                "{raw}"
            );
        }

        assert!(ConnectorSettings::from_raw(None).enabled);
        assert!(ConnectorSettings::from_raw(Some(&Value::Null)).enabled);
        assert!(ConnectorSettings::from_raw(Some(&json!({"enabled": true}))).enabled);
        assert!(!ConnectorSettings::from_raw(Some(&json!(false))).enabled);

        let disabled = ConnectorSettings::from_raw(Some(&json!({
            "disabled_connectors": ["gmail", "slack"]
        })));
        assert!(disabled.enabled);
        assert!(!disabled.connector_allowed("gmail"));
        assert!(!disabled.connector_allowed("slack"));
        assert!(disabled.connector_allowed("notion"));
    }

    #[test]
    fn every_matching_mcp_definition_must_be_marked_read_only() {
        let read = descriptor("echo", Some(true));
        let rows = classify_mcp_read_tool(
            "docs",
            "echo",
            McpTrust::Full,
            Some(std::slice::from_ref(&read)),
            true,
            false,
        )
        .unwrap();
        assert_eq!(rows.len(), 1);

        for missing in [None, Some(false)] {
            let write = descriptor("echo", missing);
            let error = classify_mcp_read_tool(
                "docs",
                "echo",
                McpTrust::Full,
                Some(std::slice::from_ref(&write)),
                true,
                false,
            )
            .unwrap_err();
            assert_eq!(error.code, "NOT_READ_ONLY");
        }

        let mixed = [read.clone(), descriptor("echo", Some(false))];
        assert_eq!(
            classify_mcp_read_tool("docs", "echo", McpTrust::Full, Some(&mixed), true, false)
                .unwrap_err()
                .code,
            "NOT_READ_ONLY"
        );
    }

    #[test]
    fn missing_listing_closed_session_and_expiry_decline() {
        assert_eq!(normalize_mcp_trust(Some(" full ")), McpTrust::Full);
        assert_eq!(normalize_mcp_trust(Some("nonsense")), McpTrust::Untrusted);
        let read = descriptor("echo", Some(true));
        assert_eq!(
            classify_mcp_read_tool(
                "docs",
                "echo",
                McpTrust::Untrusted,
                Some(std::slice::from_ref(&read)),
                true,
                false
            )
            .unwrap_err()
            .code,
            "NOT_READ_ONLY"
        );
        assert_eq!(
            classify_mcp_read_tool("docs", "echo", McpTrust::Full, None, true, false)
                .unwrap_err()
                .code,
            "MCP_ERROR"
        );
        assert_eq!(
            classify_mcp_read_tool(
                "docs",
                "echo",
                McpTrust::Full,
                Some(std::slice::from_ref(&read)),
                false,
                false
            )
            .unwrap_err()
            .code,
            "MCP_ERROR"
        );
        assert_eq!(
            classify_mcp_read_tool("docs", "echo", McpTrust::Full, Some(&[read]), true, true)
                .unwrap_err()
                .code,
            "TIMEOUT"
        );
    }

    #[test]
    fn mcp_name_filters_and_tool_costs_fail_closed() {
        let mut config = McpServerConfig {
            tools: Some(json!({"exclude": ["ec*"]})),
            ..McpServerConfig::default()
        };
        assert!(!mcp_tool_offered(&config, "echo"));
        assert!(mcp_tool_offered(&config, "search"));

        config.tools = Some(json!({"include": ["ec?o", "search"]}));
        assert!(mcp_tool_offered(&config, "echo"));
        assert!(!mcp_tool_offered(&config, "other"));

        config.tools = Some(json!({"include": 7}));
        assert!(!mcp_tool_offered(&config, "echo"));

        config.tool_costs.insert("echo".to_owned(), json!(1));
        assert!(mcp_tool_is_paid(&config, "echo").unwrap());
        config.tool_costs.insert("echo".to_owned(), json!([0, 0]));
        assert!(!mcp_tool_is_paid(&config, "echo").unwrap());
        config
            .tool_costs
            .insert("echo".to_owned(), json!({"credits": 2, "note": "x"}));
        assert!(mcp_tool_is_paid(&config, "echo").unwrap());
        config.tool_costs.insert("echo".to_owned(), json!(-1));
        assert_eq!(
            mcp_tool_is_paid(&config, "echo").unwrap_err().code,
            "INVALID_CONFIG"
        );
    }

    #[test]
    fn mcp_auth_failures_become_sign_in_errors() {
        let scope = SecretScope::in_memory();
        let error = mcp_read_error("docs", "HTTP 401 Unauthorized", &scope);
        assert_eq!(error.code, "SIGN_IN_REQUIRED");
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_SIGN_IN);
        let error = mcp_read_error("docs", "transport closed", &scope);
        assert_eq!(error.code, "MCP_ERROR");
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_FAILURE);
        let timeout = mcp_transport_failure(
            "docs",
            &HermesError::Timeout("request budget expired".to_owned()),
            &scope,
        );
        assert_eq!(timeout.code, "TIMEOUT");
        assert_eq!(timeout.exit_code(), CONNECTOR_EXIT_FAILURE);
    }

    #[test]
    fn mcp_success_keeps_ordinary_data_fields_and_structured_content() {
        let scope = SecretScope::in_memory();
        let payload = mcp_result_payload(
            "docs",
            "structured",
            json!({
                "content": [{"type": "text", "text": "summary for é"}],
                "structuredContent": {"key": "é", "count": 2, "status": "ok"}
            }),
            &scope,
        )
        .unwrap();
        assert_eq!(payload["connector"], "mcp:docs");
        assert_eq!(payload["tool"], "structured");
        assert_eq!(payload["data"]["structuredContent"]["key"], "é");
        assert_eq!(payload["data"]["structuredContent"]["count"], 2);
        assert_eq!(payload["data"]["content"][0]["text"], "summary for é");
    }

    #[test]
    fn presigned_urls_are_removed_but_taint_survives() {
        let scope = scope_with_secret();
        let result = json!({
            "data": {
                "body": "hello",
                "download": "https://files.example.invalid/a?X-Amz-Signature=secret",
                "attachment": {"hermes_file": 0}
            },
            "account": "owner@example.invalid",
            "data_use": {"requires": ["no_training"]},
            "untrusted": true,
            "files": [{
                "name": "report.pdf",
                "mimetype": "application/pdf",
                "size": 12,
                "url": "https://files.example.invalid/a?X-Amz-Signature=secret"
            }]
        });
        let payload =
            connector_result_payload("gmail", "GMAIL_FETCH_EMAILS", &result, &scope).unwrap();
        assert_eq!(payload["account"], "owner@example.invalid");
        assert_eq!(payload["untrusted"], true);
        assert_eq!(payload["data_use"]["requires"][0], "no_training");
        assert_eq!(payload["files"][0]["name"], "report.pdf");
        assert_eq!(payload["files"][0].get("url"), None);
        assert_eq!(payload["data"]["attachment"]["name"], "report.pdf");
        assert_eq!(payload["data"].get("download"), None);
        let text = payload.to_string();
        assert!(!text.contains("X-Amz-Signature"));
        assert!(!text.contains("files.example.invalid"));
    }

    #[test]
    fn presigned_url_scan_matches_scheme_case_insensitively() {
        let stripped = strip_presigned_urls_in_text(
            "see HTTPS://example.invalid/obj?X-Amz-Signature=deadbeef and \
             Http://example.invalid/other?X-Amz-Signature=cafebabe now",
        );
        assert!(!stripped.contains("deadbeef"));
        assert!(!stripped.contains("cafebabe"));
        assert!(!stripped.contains("X-Amz-Signature"));
        assert_eq!(stripped.matches("[REDACTED_URL]").count(), 2);
    }

    #[test]
    fn errors_and_outputs_redact_owner_secrets() {
        let scope = scope_with_secret();
        let error = ConnectorReadError::new(
            "TOOL_ERROR",
            "failed with never-print-this-value at \
             https://files.example.invalid/a?X-Amz-Signature=secret",
        )
        .with_details(json!({"token": "never-print-this-value"}))
        .redacted(&scope);
        let text = error.payload().to_string();
        assert!(!text.contains("never-print-this-value"));
        assert!(!text.contains("X-Amz-Signature"));
        assert!(text.contains("[REDACTED]"));
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_FAILURE);
    }

    #[test]
    fn profile_marker_refuses_without_leaking_a_path() {
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path(), "default").unwrap();
        assert_eq!(profile_run_elsewhere_refusal(&home), None);
        let markers = directory.path().join("profiles_run_elsewhere");
        std::fs::create_dir_all(&markers).unwrap();
        std::fs::write(markers.join("default.json"), "{}").unwrap();
        let refusal = profile_run_elsewhere_refusal(&home).unwrap();
        assert!(refusal.contains("runs elsewhere"));
        assert!(!refusal.contains(directory.path().to_string_lossy().as_ref()));
    }

    #[test]
    fn error_payload_is_one_json_document_with_expected_fields() {
        let error = ConnectorReadError::sign_in("SIGN_IN_REQUIRED", "sign in");
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_SIGN_IN);
        assert_eq!(error.payload()["error"]["code"], "SIGN_IN_REQUIRED");
        assert_eq!(error.payload()["error"]["message"], "sign in");
        assert_eq!(
            ConnectorReadError::new("X", "y").exit_code(),
            CONNECTOR_EXIT_FAILURE
        );
    }

    struct FakeHosted {
        listings: std::sync::Mutex<Vec<ConnectorToolsListing>>,
        executed: std::sync::Mutex<Vec<Value>>,
    }

    #[async_trait]
    impl HostedConnectorTransport for FakeHosted {
        async fn tools(
            &self,
            _connector: &str,
        ) -> Result<ConnectorToolsListing, ConnectorReadError> {
            let mut listings = self
                .listings
                .lock()
                .map_err(|_| ConnectorReadError::new("MCP_ERROR", "listing lock poisoned"))?;
            if listings.is_empty() {
                return Err(ConnectorReadError::new("TOOL_NOT_FOUND", "no listing"));
            }
            Ok(listings.remove(0))
        }

        async fn execute(
            &self,
            _connector: &str,
            _tool: &str,
            arguments: Value,
            _expired: &AtomicBool,
        ) -> Result<Value, ConnectorReadError> {
            self.executed
                .lock()
                .map_err(|_| ConnectorReadError::new("MCP_ERROR", "execute lock poisoned"))?
                .push(arguments);
            Ok(json!({"data": {"ok": true}, "untrusted": false}))
        }
    }

    #[tokio::test]
    async fn hosted_reads_recheck_the_fresh_listing_each_time() {
        let settings = ConnectorSettings::default();
        let transport = FakeHosted {
            listings: std::sync::Mutex::new(vec![
                ConnectorToolsListing {
                    connector: "gmail".to_owned(),
                    tools: vec![row("GMAIL_FETCH_EMAILS", "read")],
                },
                ConnectorToolsListing {
                    connector: "gmail".to_owned(),
                    tools: vec![row("GMAIL_FETCH_EMAILS", "write")],
                },
            ]),
            executed: std::sync::Mutex::new(Vec::new()),
        };
        let expired = AtomicBool::new(false);
        let scope = SecretScope::in_memory();
        let first = read_hosted_connector(
            "gmail",
            "GMAIL_FETCH_EMAILS",
            json!({}),
            &settings,
            &transport,
            &expired,
            &scope,
        )
        .await
        .unwrap();
        assert_eq!(first["untrusted"], false);
        let second = read_hosted_connector(
            "gmail",
            "GMAIL_FETCH_EMAILS",
            json!({}),
            &settings,
            &transport,
            &expired,
            &scope,
        )
        .await
        .unwrap_err();
        assert_eq!(second.code, "NOT_READ_ONLY");
        assert_eq!(transport.executed.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn expired_flag_stops_the_read_before_execute() {
        let transport = FakeHosted {
            listings: std::sync::Mutex::new(vec![ConnectorToolsListing {
                connector: "gmail".to_owned(),
                tools: vec![row("GMAIL_FETCH_EMAILS", "read")],
            }]),
            executed: std::sync::Mutex::new(Vec::new()),
        };
        let error = read_hosted_connector(
            "gmail",
            "GMAIL_FETCH_EMAILS",
            json!({}),
            &ConnectorSettings::default(),
            &transport,
            &AtomicBool::new(true),
            &SecretScope::in_memory(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.code, "TIMEOUT");
        assert_eq!(transport.executed.lock().unwrap().len(), 0);
    }
}
