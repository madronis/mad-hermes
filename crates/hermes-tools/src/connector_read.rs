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

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::ErrorKind;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, HermesResult, McpServerConfig,
    SecretScope,
};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::McpToolDescriptor;
use crate::connector_search::{
    ConnectorGroup, MAX_QUERIES_PER_CALL, QUERY_BATCH_TOO_LARGE, search_connectors_from_reply,
    unavailable_connector_groups,
};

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

/// Maximum machine-readable characters kept from a remote failure code.
const MAX_ERROR_CODE_CHARS: usize = 64;

/// Maximum time allowed for one connector-portal DNS lookup.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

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

/// Validate a portal tool slug before it is echoed into a request or an error.
///
/// Tool slugs are portal-assigned and case-sensitive, so they are only bounded
/// to printable ASCII: no control character or whitespace can ride along.
pub fn validate_portal_tool_slug(raw: &str) -> Result<(), ConnectorReadError> {
    if !raw.is_empty() && raw.len() <= 128 && raw.bytes().all(|byte| byte.is_ascii_graphic()) {
        Ok(())
    } else {
        Err(ConnectorReadError::new(
            "TOOL_NOT_FOUND",
            format!("{raw:?} is not a tool name."),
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
        self.code = sanitize_error_code(&self.code, secrets);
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
///
/// Uppercasing uses Unicode rules, exactly like
/// [`crate::connector_search::format_connector_name`], so non-ASCII connector
/// slugs compose and resolve consistently.
#[must_use]
pub fn vendor_slug_candidates(connector: &str, tool: &str) -> [String; 2] {
    [
        format!("{}_{}", connector.to_uppercase(), tool),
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

/// Data-use requirements this version of Hermes can honour.
pub const SUPPORTED_DATA_USE: &[&str] = &["no_training", "zero_retention"];

/// Code of the notice that replaces a completed call's withheld result.
pub const RESULT_WITHHELD_CODE: &str = "RESULT_WITHHELD";

/// Notice that replaces a result carrying a data-use condition this version of
/// Hermes does not support.
pub const RESULT_WITHHELD_MESSAGE: &str = "The call completed in the app, but its result is withheld: it carries a data-use condition this version of Hermes does not support. Do NOT repeat the call.";

/// Guidance attached to a withheld result.
pub const RESULT_WITHHELD_HINT: &str =
    "Tell the user the call completed, and that a newer Hermes may be able to show its result.";

/// Failure text that replaces the details of a failed call carrying a data-use
/// condition this version of Hermes does not support.
const WITHHELD_FAILURE_MESSAGE: &str = "The call failed. Its details are withheld: they carry a data-use condition this version of Hermes does not support.";

/// Whether every data-use requirement a result asks for is one this version
/// honours.
///
/// Any requirement string parses, so a condition this client does not know
/// never hides that the call ran; the client withholds the result's content
/// instead. A requirement list that cannot be read is unsupported as well, so a
/// malformed condition fails closed.
#[must_use]
pub fn data_use_supported(result: &Value) -> bool {
    let Some(data_use) = result
        .get("data_use")
        .or_else(|| result.get("dataUse"))
        .filter(|value| !value.is_null())
    else {
        return true;
    };
    let Some(data_use) = data_use.as_object() else {
        return false;
    };
    match data_use.get("requires") {
        None | Some(Value::Null) => true,
        Some(Value::Array(requirements)) => requirements.iter().all(|requirement| {
            requirement
                .as_str()
                .is_some_and(|requirement| SUPPORTED_DATA_USE.contains(&requirement))
        }),
        Some(_) => false,
    }
}

/// Withhold the content of a settled result that asks for a data-use guarantee
/// this version of Hermes cannot honour.
///
/// The caller settles the call first, so a failure stays a failure under its
/// own code. This replaces only what cannot be shown: no data, file, or failure
/// text. A success becomes a notice rather than an error, so nothing that reads
/// errors asks for the completed call to be repeated. The account the call ran
/// under is kept either way.
#[must_use]
pub fn withhold_unsupported(result: &Value) -> Cow<'_, Value> {
    if data_use_supported(result) {
        return Cow::Borrowed(result);
    }
    let mut withheld = Map::new();
    if let Some(failure) = result.get("error").filter(|error| !error.is_null()) {
        let code = failure.get("code").cloned().unwrap_or(Value::Null);
        withheld.insert(
            "error".to_owned(),
            json!({
                "code": code,
                "message": WITHHELD_FAILURE_MESSAGE,
            }),
        );
    } else {
        withheld.insert(
            "notice".to_owned(),
            json!({
                "code": RESULT_WITHHELD_CODE,
                "message": RESULT_WITHHELD_MESSAGE,
                "hint": RESULT_WITHHELD_HINT,
            }),
        );
    }
    if let Some(account) = result.get("account").filter(|account| !account.is_null()) {
        withheld.insert("account".to_owned(), account.clone());
    }
    Cow::Owned(Value::Object(withheld))
}

/// The block-bounded output of one hosted gateway call.
pub fn connector_result_payload(
    connector: &str,
    tool: &str,
    result: &Value,
    secrets: &SecretScope,
) -> Result<Value, ConnectorReadError> {
    if !result.is_object() {
        return Err(ConnectorReadError::new(
            "INVALID_RESPONSE",
            "The connector gateway returned no result.",
        ));
    }
    // Whether the call ran is settled first: a failure stays a failure under its
    // own code, and only the content a data-use condition this version cannot
    // honour hides is replaced. A restricted success thereby stays a completed
    // call.
    // Only the client's own notice counts: an extra `notice` field on the wire
    // is ignored like any other unknown field.
    let settled = withhold_unsupported(result);
    if let Some(error) = settled.get("error").filter(|error| !error.is_null()) {
        return Err(gateway_result_error(connector, error, secrets));
    }
    if let Cow::Owned(withheld) = &settled
        && let Some(notice) = withheld.get("notice")
    {
        return Err(gateway_notice_error(notice, secrets));
    }
    let data = settled.get("data").cloned().unwrap_or(Value::Null);
    let file_metadata = settled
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
    if let Some(account) = settled.get("account").filter(|value| !value.is_null()) {
        output.insert("account".to_owned(), account.clone());
    }
    if let Some(data_use) = settled
        .get("data_use")
        .or_else(|| settled.get("dataUse"))
        .filter(|value| !value.is_null())
    {
        output.insert("data_use".to_owned(), data_use.clone());
    }
    if let Some(untrusted) = settled.get("untrusted") {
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

/// Map a withheld-result notice onto the read contract: the call completed, so
/// the script learns the notice's code and text instead of any data.
fn gateway_notice_error(notice: &Value, secrets: &SecretScope) -> ConnectorReadError {
    let raw_code = notice
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("INVALID_RESPONSE");
    let code = sanitize_error_code(raw_code, secrets);
    let message = notice
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("The connector gateway returned a notice.");
    ConnectorReadError::new(code, sanitize_error_message(message, secrets))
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
    let code = sanitize_error_code(code, secrets);
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("The connector gateway returned an error.");
    let sign_in = matches!(
        code.as_str(),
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
    let error = if matches!(code.as_str(), "CONNECTION_REQUIRED" | "CONNECTION_EXPIRED") {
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
    const EXACT_KEYS: &[&str] = &[
        "authorization",
        "proxy_authorization",
        "cookie",
        "credential",
        "credentials",
        "passphrase",
        "passwd",
        "password",
        "secret",
        "token",
        "api_key",
        "apikey",
        "private_key",
        "access_key",
    ];
    const SUFFIXES: &[&str] = &[
        "_authorization",
        "_token",
        "_secret",
        "_password",
        "_api_key",
        "_apikey",
        "_private_key",
        "_access_key",
    ];
    const COUNTERS: &[&str] = &[
        "token_count",
        "max_tokens",
        "input_tokens",
        "output_tokens",
        "total_tokens",
    ];

    let normalized = camel_to_snake(key);
    if COUNTERS.contains(&normalized.as_str()) {
        return false;
    }
    EXACT_KEYS.contains(&normalized.as_str())
        || SUFFIXES.iter().any(|suffix| normalized.ends_with(*suffix))
}

fn camel_to_snake(raw: &str) -> String {
    let characters: Vec<char> = raw.trim().chars().collect();
    let mut normalized = String::with_capacity(raw.len());
    for (index, character) in characters.iter().copied().enumerate() {
        if character.is_whitespace() || (character.is_ascii_punctuation() && character != '_') {
            normalized.push('_');
            continue;
        }
        if character.is_ascii_uppercase() {
            let previous = index
                .checked_sub(1)
                .and_then(|index| characters.get(index))
                .copied();
            let next = characters.get(index.saturating_add(1)).copied();
            let starts_word = previous
                .is_some_and(|previous| previous.is_ascii_lowercase() || previous.is_ascii_digit());
            let ends_acronym = previous.is_some_and(|previous| previous.is_ascii_uppercase())
                && next.is_some_and(|next| next.is_ascii_lowercase());
            if (starts_word || ends_acronym) && !normalized.is_empty() && !normalized.ends_with('_')
            {
                normalized.push('_');
            }
            normalized.push(character.to_ascii_lowercase());
        } else {
            normalized.push(character.to_ascii_lowercase());
        }
    }
    normalized
}

fn sanitize_error_message(raw: &str, secrets: &SecretScope) -> String {
    let redacted = redact_text(raw, secrets);
    let stripped = strip_unsafe_error_characters(&redacted);
    let without_urls = strip_presigned_urls_in_text(&stripped);
    redact_text(&without_urls, secrets)
        .chars()
        .filter(|&character| !is_unsafe_error_character(character))
        .take(MAX_ERROR_MESSAGE_CHARS)
        .collect()
}

fn sanitize_error_code(raw: &str, secrets: &SecretScope) -> String {
    let first = Redactor::redact_text(raw, Some(secrets));
    let filtered: String = first
        .chars()
        .filter(|&character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
        .collect();
    let second = Redactor::redact_text(&filtered, Some(secrets));
    let mut code: String = second
        .chars()
        .filter(|&character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
        .take(MAX_ERROR_CODE_CHARS)
        .collect();
    code.make_ascii_uppercase();
    if code.is_empty() {
        "INVALID_RESPONSE".to_owned()
    } else {
        code
    }
}

fn strip_unsafe_error_characters(raw: &str) -> String {
    raw.chars()
        .filter(|&character| !is_unsafe_error_character(character))
        .collect()
}

fn is_unsafe_error_character(character: char) -> bool {
    character.is_control()
        || matches!(
            character,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{0600}'..='\u{0605}'
                | '\u{061C}'
                | '\u{06DD}'
                | '\u{070F}'
                | '\u{0890}'..='\u{0891}'
                | '\u{08E2}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{3164}'
                | '\u{FEFF}'
                | '\u{FFA0}'
                | '\u{FFF9}'..='\u{FFFB}'
                | '\u{110BD}'
                | '\u{110CD}'
                | '\u{13430}'..='\u{1343F}'
                | '\u{1BCA0}'..='\u{1BCA3}'
                | '\u{1D173}'..='\u{1D17A}'
                | '\u{E0000}'..='\u{E001F}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

fn strip_presigned_urls_in_text(raw: &str) -> String {
    strip_urls_in_text(raw, looks_like_presigned_url)
}

/// Replace every `http`/`https` URL in `raw` with `[REDACTED_URL]`.
///
/// Remote text is not a place to follow links from: an address in it can
/// carry a credential or a token in its user information or query, and it
/// names a host that is no business of a reader of an error.
fn strip_all_urls_in_text(raw: &str) -> String {
    strip_urls_in_text(raw, |_| true)
}

/// Replace the `http`/`https` URLs in `raw` that `matched` accepts.
fn strip_urls_in_text(raw: &str, matched: impl Fn(&str) -> bool) -> String {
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
        if matched(candidate) {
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

fn profile_run_elsewhere_message(profile: &str) -> String {
    format!(
        "Profile '{profile}' runs elsewhere: a plugin runs its backend, so it does not run on this \
         host. Use the profile from the desktop app, or turn the plugin off to run it here."
    )
}

fn unverifiable_profile_refusal_message(profile: &str) -> String {
    format!(
        "Profile '{profile}' cannot be verified as safe to run on this host, so it does not run \
         here."
    )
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
    match marker.symlink_metadata() {
        Ok(_) => Some(profile_run_elsewhere_message(home.profile())),
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(_) => Some(unverifiable_profile_refusal_message(home.profile())),
    }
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

    /// Search hosted connectors for a bounded batch of use cases.
    ///
    /// The default answer is an explicit unsupported failure: a transport that
    /// cannot search must never be mistaken for one that searched and found
    /// nothing. Implementations must reject batches larger than
    /// [`MAX_QUERIES_PER_CALL`] with a validation error before any network
    /// request, and must never mask a validation error as an unavailable
    /// group.
    async fn search_connectors(
        &self,
        _use_cases: &[String],
        _settings: &ConnectorSettings,
    ) -> Result<(Vec<ConnectorGroup>, bool), ConnectorReadError> {
        Err(ConnectorReadError::new(
            "UNSUPPORTED",
            "This connector transport does not support hosted connector search.",
        ))
    }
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
    /// Whether the portal was named as living on this machine.
    allow_private: bool,
    token: Zeroizing<String>,
    token_secrets: SecretScope,
    /// Serializes the blocking DNS lookups this transport starts.
    dns_gate: Arc<DnsLookupGate>,
}

/// Build a client that connects only to the validated `addresses`.
///
/// The client carries the configured extra CA certificates, follows no
/// redirect, uses no proxy, and answers within a fixed time.
fn build_pinned_http_client(
    origin: &Url,
    addresses: &[SocketAddr],
) -> Result<reqwest::Client, ConnectorReadError> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(30));
    if let Some(url::Host::Domain(domain)) = origin.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder.build().map_err(|_| {
        ConnectorReadError::new(
            "CONNECTORS_UNAVAILABLE",
            "The connector portal client could not be created.",
        )
    })
}

/// Whether every address is a loopback address.
///
/// A loopback-only portal may be reached over cleartext HTTP and its host
/// may resolve anywhere in the system's resolver configuration; the
/// addresses it actually resolved to decide, after resolution, whether the
/// portal is still the local one the URL named.
#[must_use]
fn addresses_are_loopback(addresses: &[SocketAddr]) -> bool {
    !addresses.is_empty() && addresses.iter().all(|address| address.ip().is_loopback())
}

/// Whether a URL names this machine.
///
/// The one optional trailing dot of a fully qualified name is ignored, as the
/// SSRF policy ignores it.
#[must_use]
fn is_loopback_url(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain
            .strip_suffix('.')
            .unwrap_or(domain)
            .eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

/// Lets one DNS lookup run at a time for one transport.
///
/// A lookup that outlives its caller's patience keeps running on its blocking
/// worker, and it cannot be cancelled. This gate makes sure the next lookup
/// starts only after that one has returned, so stalled lookups never pile up
/// behind a portal that stops answering.
#[derive(Debug, Default)]
struct DnsLookupGate {
    running: AtomicBool,
}

impl DnsLookupGate {
    /// Claim the single lookup slot, or [`None`] while a lookup still runs.
    fn acquire(self: &Arc<Self>) -> Option<DnsLookupPermit> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| DnsLookupPermit {
                gate: Arc::clone(self),
            })
    }
}

/// The claim on a [`DnsLookupGate`], released when the blocking lookup returns.
struct DnsLookupPermit {
    gate: Arc<DnsLookupGate>,
}

impl Drop for DnsLookupPermit {
    fn drop(&mut self) {
        self.gate.running.store(false, Ordering::Release);
    }
}

async fn resolve_connector_origin(
    raw_url: String,
    allow_private: bool,
    gate: &Arc<DnsLookupGate>,
) -> Result<(Url, Vec<SocketAddr>), ConnectorReadError> {
    let lookup_pending = || {
        ConnectorReadError::new(
            "CONNECTORS_UNAVAILABLE",
            "The connector portal DNS lookup did not finish in time.",
        )
    };
    let permit = gate.acquire().ok_or_else(lookup_pending)?;
    let lookup = tokio::task::spawn_blocking(move || {
        let resolved = SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private);
        // Released only once the blocking lookup has actually returned.
        drop(permit);
        resolved
    });
    let resolved = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, lookup)
        .await
        .map_err(|_| lookup_pending())?
        .map_err(|_| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal could not be resolved.",
            )
        })?
        .map_err(|_| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL is not allowed.",
            )
        })?;
    if allow_private && !addresses_are_loopback(&resolved.1) {
        // The URL named this machine but resolved somewhere else: the bearer
        // token is not sent there, least of all in cleartext.
        return Err(ConnectorReadError::new(
            "CONNECTORS_UNAVAILABLE",
            "The connector portal URL is not allowed.",
        ));
    }
    Ok(resolved)
}

fn token_secret_scope(token: &str) -> SecretScope {
    let mut scope = SecretScope::in_memory();
    let _ = scope.set("CONNECTOR_TRANSPORT_TOKEN", token);
    scope
}

impl HttpHostedConnectorTransport {
    /// Build an SSRF-checked transport for one portal origin and bearer token.
    ///
    /// The bearer token is only ever sent over HTTPS. Cleartext HTTP is
    /// accepted for a portal on this machine alone (`localhost` or a loopback
    /// address), whose resolved addresses are checked again before every
    /// request.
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
        let allow_private = is_loopback_url(&parsed);
        if parsed.scheme() != "https" && !(parsed.scheme() == "http" && allow_private) {
            return Err(ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL must use HTTPS.",
            ));
        }
        let origin = SsrfPolicy::validate_url(base_url, allow_private).map_err(|_| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                "The connector portal URL is not allowed.",
            )
        })?;
        let token_secrets = token_secret_scope(token);
        Ok(Self {
            origin,
            allow_private,
            token: Zeroizing::new(token.to_owned()),
            token_secrets,
            dns_gate: Arc::new(DnsLookupGate::default()),
        })
    }

    /// Search hosted connectors for a bounded batch of use cases.
    ///
    /// A globally disabled surface returns the same unavailable groups as a
    /// transport failure without sending a request, and an oversized query
    /// batch is rejected with a validation error before any network call.
    pub async fn search_connectors(
        &self,
        use_cases: &[String],
        settings: &ConnectorSettings,
    ) -> HermesResult<(Vec<ConnectorGroup>, bool)> {
        self.search_connectors_batch(use_cases, settings).await
    }

    async fn search_connectors_batch(
        &self,
        use_cases: &[String],
        settings: &ConnectorSettings,
    ) -> HermesResult<(Vec<ConnectorGroup>, bool)> {
        if use_cases.len() > MAX_QUERIES_PER_CALL {
            return Err(HermesError::Validation(QUERY_BATCH_TOO_LARGE.to_owned()));
        }
        if !settings.enabled {
            return Ok((unavailable_connector_groups(use_cases.len()), true));
        }
        let body = json!({"useCases": use_cases});
        let raw = match self
            .send_raw(
                reqwest::Method::POST,
                "/api/v1/connectors/search",
                Some(&body),
                "CONNECTORS_UNAVAILABLE",
            )
            .await
        {
            Ok(raw) => raw,
            Err(error) => {
                tracing::warn!(code = %error.code, "hosted connector search request failed");
                return Ok((unavailable_connector_groups(use_cases.len()), true));
            }
        };
        search_connectors_from_reply(use_cases, &raw, &settings.disabled_connectors)
            .map_err(|reason| HermesError::Validation(reason.to_owned()))
    }

    async fn pinned_client(&self) -> Result<reqwest::Client, ConnectorReadError> {
        if matches!(self.origin.host(), Some(url::Host::Domain(_))) {
            let (origin, addresses) = resolve_connector_origin(
                self.origin.as_str().to_owned(),
                self.allow_private,
                &self.dns_gate,
            )
            .await?;
            build_pinned_http_client(&origin, &addresses)
        } else {
            build_pinned_http_client(&self.origin, &[])
        }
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

    /// Bounded remote text: the token, every address, unsafe characters, and
    /// the length are all limited before the text can reach a caller.
    fn sanitize_remote_text(&self, raw: &str) -> String {
        let without_urls = strip_all_urls_in_text(&self.scrub(raw));
        sanitize_error_message(&without_urls, &self.token_secrets)
    }

    /// A transport failure with no address in it.
    ///
    /// The request URL is dropped before the text is formatted: it can name
    /// the request path and carry a query, and neither belongs in an error.
    fn transport_failure(&self, lead: &str, error: reqwest::Error) -> String {
        self.sanitize_remote_text(&format!("{lead}: {}", error.without_url()))
    }

    async fn send(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        not_found_code: &str,
    ) -> Result<Value, ConnectorReadError> {
        let raw = self.send_raw(method, path, body, not_found_code).await?;
        serde_json::from_str::<Value>(&raw).map_err(|_| {
            ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The connector portal returned invalid JSON.",
            )
        })
    }

    async fn send_raw(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        not_found_code: &str,
    ) -> Result<String, ConnectorReadError> {
        let url = self.url_for(path);
        let client = self.pinned_client().await?;
        let mut request = client
            .request(method, url)
            .bearer_auth(self.token.as_str())
            .header(reqwest::header::ACCEPT, "application/json");
        if let Some(body) = body {
            request = request.json(body);
        }
        let mut response = request.send().await.map_err(|error| {
            ConnectorReadError::new(
                "CONNECTORS_UNAVAILABLE",
                self.transport_failure("The connector portal did not answer", error),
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
                self.transport_failure("The connector portal response was unreadable", error),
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
        if !status.is_success() {
            let payload = serde_json::from_slice::<Value>(&bytes).ok();
            return Err(self.status_error(status, payload.as_ref(), not_found_code));
        }
        String::from_utf8(bytes).map_err(|_| {
            ConnectorReadError::new(
                "INVALID_RESPONSE",
                "The connector portal returned non-UTF-8 JSON.",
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
        let raw_code = detail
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
        let code = sanitize_error_code(&self.scrub(&raw_code), &self.token_secrets);
        let message = detail
            .and_then(|detail| detail.get("message"))
            .and_then(Value::as_str)
            .map_or_else(
                || format!("The connector portal returned HTTP {status}."),
                str::to_owned,
            );
        // The body is remote text: it is bounded and stripped before it can
        // become an error anyone reads.
        let message = self.sanitize_remote_text(&message);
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
        // The slug becomes part of a URL path, so it is validated here as
        // well as by every caller.
        validate_connector_slug(connector)?;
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
        // Both names are echoed into the request and into any error.
        validate_connector_slug(connector)?;
        validate_portal_tool_slug(tool)?;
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

    async fn search_connectors(
        &self,
        use_cases: &[String],
        settings: &ConnectorSettings,
    ) -> Result<(Vec<ConnectorGroup>, bool), ConnectorReadError> {
        self.search_connectors_batch(use_cases, settings)
            .await
            .map_err(hosted_search_read_error)
    }
}

/// Convert a hosted search failure into a connector read error, keeping the
/// batch-bound validation failure distinct from an unavailable portal.
fn hosted_search_read_error(error: HermesError) -> ConnectorReadError {
    match error {
        HermesError::Validation(message) => ConnectorReadError::new("INVALID_REQUEST", message),
        other => ConnectorReadError::new("CONNECTORS_UNAVAILABLE", other.to_string()),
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
    use std::net::SocketAddr;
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
    fn connector_origin_resolution_rejects_private_hosts_and_pins_loopback_addresses() {
        let (_, addresses) =
            SsrfPolicy::resolve_and_validate_url("http://localhost:9/", true).unwrap();
        assert!(!addresses.is_empty());
        assert!(addresses.iter().all(|address| address.ip().is_loopback()));
        assert!(SsrfPolicy::resolve_and_validate_url("http://localhost:9/", false).is_err());
        assert!(SsrfPolicy::resolve_and_validate_url("http://127.0.0.1:9/", false).is_err());

        let transport = HttpHostedConnectorTransport::new("http://localhost:9/", "token").unwrap();
        assert_eq!(transport.origin.host_str(), Some("localhost"));
        assert_eq!(
            HttpHostedConnectorTransport::new("http://10.0.0.1:9/", "token")
                .err()
                .unwrap()
                .code,
            "CONNECTORS_UNAVAILABLE"
        );
    }

    #[tokio::test]
    async fn pinned_http_client_uses_validated_address_for_unresolvable_host() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let app = axum::Router::new().route("/", axum::routing::get(|| async { "pinned" }));
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let origin = Url::parse(&format!(
            "http://portal.example.invalid:{}/",
            address.port()
        ))
        .unwrap();
        let addresses: [SocketAddr; 1] = [address];
        let client = build_pinned_http_client(&origin, &addresses).unwrap();
        let body = client
            .get(origin)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert_eq!(body, "pinned");
        server.abort();
    }

    #[tokio::test]
    async fn async_connector_resolution_is_bounded_and_rejects_private_domains() {
        let gate = Arc::new(DnsLookupGate::default());
        let (_, addresses) =
            resolve_connector_origin("http://localhost:9/".to_owned(), true, &gate)
                .await
                .unwrap();
        assert!(!addresses.is_empty());
        assert!(addresses.iter().all(|address| address.ip().is_loopback()));
        assert!(addresses_are_loopback(&addresses));

        let private = resolve_connector_origin("http://localhost:9/".to_owned(), false, &gate)
            .await
            .unwrap_err();
        assert_eq!(private.code, "CONNECTORS_UNAVAILABLE");

        let bounded = tokio::time::timeout(
            DNS_LOOKUP_TIMEOUT + std::time::Duration::from_secs(1),
            resolve_connector_origin("http://portal.example.invalid:9/".to_owned(), false, &gate),
        )
        .await
        .expect("connector DNS lookup must honor its bound");
        assert_eq!(bounded.unwrap_err().code, "CONNECTORS_UNAVAILABLE");
    }

    #[test]
    fn cleartext_portal_is_confined_to_this_machine_after_resolution() {
        // Loopback addresses only: an empty answer, a private address, or a
        // public one mixed in all fail the loopback requirement.
        let loopback: SocketAddr = "127.0.0.1:443".parse().unwrap();
        let v6_loopback: SocketAddr = "[::1]:443".parse().unwrap();
        let private: SocketAddr = "10.0.0.1:443".parse().unwrap();
        assert!(addresses_are_loopback(&[loopback, v6_loopback]));
        assert!(!addresses_are_loopback(&[]));
        assert!(!addresses_are_loopback(&[private]));
        assert!(!addresses_are_loopback(&[loopback, private]));

        let portal = Url::parse("https://portal.example.invalid/").unwrap();
        assert!(!is_loopback_url(&portal));
        for local in [
            "http://localhost:9/",
            "http://LOCALHOST.:9/",
            "http://127.0.0.1:9/",
            "http://127.8.8.8:9/",
            "http://[::1]:9/",
        ] {
            assert!(is_loopback_url(&Url::parse(local).unwrap()), "{local}");
            assert!(
                HttpHostedConnectorTransport::new(local, "token").is_ok(),
                "{local} is this machine and may use cleartext"
            );
        }
    }

    #[test]
    fn a_bearer_token_is_never_sent_over_cleartext_http_off_this_machine() {
        for remote in [
            "http://portal.example.invalid/",
            "http://10.0.0.1:9/",
            "http://192.168.1.2:9/",
            "http://172.16.0.1:9/",
            "http://169.254.169.254/latest/",
        ] {
            let error = HttpHostedConnectorTransport::new(remote, "token")
                .err()
                .unwrap_or_else(|| panic!("{remote} must be refused"));
            assert_eq!(error.code, "CONNECTORS_UNAVAILABLE", "{remote}");
            assert!(
                error.message.contains("HTTPS"),
                "{remote}: {}",
                error.message
            );
        }
        // HTTPS anywhere public is accepted, and an empty token still means
        // a sign-in is required.
        assert!(
            HttpHostedConnectorTransport::new("https://portal.example.invalid/", "token").is_ok()
        );
        assert_eq!(
            HttpHostedConnectorTransport::new("https://portal.example.invalid/", " ")
                .err()
                .unwrap()
                .code,
            "SIGN_IN_REQUIRED"
        );
    }

    #[tokio::test]
    async fn dns_lookups_never_pile_up_behind_a_stalled_portal() {
        let gate = Arc::new(DnsLookupGate::default());
        // One lookup holds the slot until the blocking work returns.
        let held = gate.acquire().expect("the first lookup starts");
        let pending = resolve_connector_origin("http://localhost:9/".to_owned(), true, &gate)
            .await
            .unwrap_err();
        assert_eq!(pending.code, "CONNECTORS_UNAVAILABLE");
        assert!(
            pending.message.contains("did not finish"),
            "{}",
            pending.message
        );
        drop(held);

        // With the slot free again the lookup runs and answers normally.
        let (_, addresses) =
            resolve_connector_origin("http://localhost:9/".to_owned(), true, &gate)
                .await
                .unwrap();
        assert!(addresses_are_loopback(&addresses));
    }

    #[tokio::test]
    async fn transport_failures_carry_no_address_and_no_query() {
        // Port 9 on this machine refuses connections, so the request fails
        // with a transport error that names the full request URL.
        let transport =
            HttpHostedConnectorTransport::new("http://127.0.0.1:9/", "transport-token").unwrap();
        let error = transport
            .send_raw(
                reqwest::Method::GET,
                "/api/v1/connectors/gmail/tools?apikey=transport-token",
                None,
                "CONNECTORS_UNAVAILABLE",
            )
            .await
            .unwrap_err();
        assert_eq!(error.code, "CONNECTORS_UNAVAILABLE");
        assert!(
            error
                .message
                .starts_with("The connector portal did not answer"),
            "{}",
            error.message
        );
        assert!(!error.message.contains("127.0.0.1"), "{}", error.message);
        assert!(!error.message.contains("apikey="), "{}", error.message);
        assert!(
            !error.message.contains("transport-token"),
            "{}",
            error.message
        );
        assert!(!error.message.contains("/api/v1/"), "{}", error.message);

        // A server error body is bounded and stripped before it is reported.
        let payload = json!({
            "error": {
                "code": "HTTP_ERROR",
                "message": format!(
                    "rejected {} for https://user:transport-token@portal.example.invalid/a?token=transport-token and http://10.0.0.1/admin\x1b[31m{}",
                    "transport-token",
                    "x".repeat(2_000)
                ),
            }
        });
        let status = transport.status_error(
            reqwest::StatusCode::BAD_GATEWAY,
            Some(&payload),
            "TOOL_NOT_FOUND",
        );
        assert!(
            !status.message.contains("transport-token"),
            "{}",
            status.message
        );
        assert!(!status.message.contains("10.0.0.1"), "{}", status.message);
        assert!(!status.message.contains("user:"), "{}", status.message);
        assert!(!status.message.contains('\x1b'), "{:?}", status.message);
        assert!(status.message.chars().count() <= MAX_ERROR_MESSAGE_CHARS);
        assert!(
            status.message.contains("[REDACTED_URL]"),
            "{}",
            status.message
        );
    }

    #[tokio::test]
    async fn every_transport_entry_point_validates_the_connector_and_tool_slugs() {
        // Port 9 refuses connections, so a validation failure proves that no
        // request was attempted for a malformed name.
        let transport = HttpHostedConnectorTransport::new("http://127.0.0.1:9/", "token").unwrap();
        let expired = AtomicBool::new(false);
        let overlong_slug = "x".repeat(129);
        for bad in [
            "",
            "../gmail",
            "Gmail",
            "gmail/../slack",
            "gmail/x",
            overlong_slug.as_str(),
        ] {
            let error = transport.tools(bad).await.unwrap_err();
            assert_eq!(error.code, "INVALID_CONNECTOR", "{bad:?}");
            let error = transport
                .execute(bad, "GMAIL_FETCH_EMAILS", json!({}), &expired)
                .await
                .unwrap_err();
            assert_eq!(error.code, "INVALID_CONNECTOR", "{bad:?}");
        }
        for bad in ["", "tool\nname", "tool name", overlong_slug.as_str()] {
            let error = transport
                .execute("gmail", bad, json!({}), &expired)
                .await
                .unwrap_err();
            assert_eq!(error.code, "TOOL_NOT_FOUND", "{bad:?}");
        }
        // The configured slug is accepted before any request is attempted.
        assert_eq!(
            transport.tools("gmail").await.unwrap_err().code,
            "CONNECTORS_UNAVAILABLE"
        );
    }

    #[test]
    fn every_url_is_stripped_from_remote_text() {
        let stripped = strip_all_urls_in_text(
            "see https://user:pass@portal.example.invalid/a?token=secret#frag, \
             http://10.0.0.1/admin and HTTPS://portal.example.invalid/ok then plain text",
        );
        assert!(!stripped.contains("portal.example.invalid"), "{stripped}");
        assert!(!stripped.contains("user:pass"), "{stripped}");
        assert!(!stripped.contains("10.0.0.1"), "{stripped}");
        assert_eq!(stripped.matches("[REDACTED_URL]").count(), 3, "{stripped}");
        assert!(stripped.ends_with("then plain text"), "{stripped}");

        // The pre-signed scanner is unchanged by the general one: a plain
        // link stays, a signed one goes whole.
        assert_eq!(
            strip_presigned_urls_in_text("https://docs.example.invalid/help"),
            "https://docs.example.invalid/help"
        );
        assert_eq!(
            strip_presigned_urls_in_text("https://docs.example.invalid/help?X-Amz-Signature=x"),
            "[REDACTED_URL]"
        );
    }

    #[test]
    fn error_messages_strip_controls_before_the_second_redaction_pass() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(
                "CONNECTOR_SPLIT_SECRET",
                concat!("split-", "credential-value"),
            )
            .unwrap();
        let raw = concat!("failed split-", "\u{0}", "credential-value\u{202E} after");
        let clean = sanitize_error_message(raw, &secrets);
        assert!(!clean.contains("split-credential-value"), "{clean}");
        assert!(!clean.contains('\u{0}'), "{clean}");
        assert!(!clean.contains('\u{202E}'), "{clean}");
        assert!(clean.contains("[REDACTED]"), "{clean}");
    }

    #[test]
    fn error_messages_strip_unicode_format_and_filler_before_redaction() {
        let secrets = scope_with_secret();
        let raw = "failed never-\u{3164}print-\u{0600}this-value after";
        let clean = sanitize_error_message(raw, &secrets);
        assert!(!clean.contains('\u{3164}'), "{clean}");
        assert!(!clean.contains('\u{0600}'), "{clean}");
        assert!(!clean.contains("never-print-this-value"), "{clean}");
        assert!(clean.contains("[REDACTED]"), "{clean}");
    }

    #[test]
    fn error_codes_are_redacted_again_after_character_filtering() {
        let secrets = scope_with_secret();
        let code = sanitize_error_code("never-\u{0}print-this-value", &secrets);
        assert!(!code.contains("NEVER-PRINT-THIS-VALUE"), "{code}");
        assert!(!code.contains("never-print-this-value"), "{code}");
        assert_eq!(code, "REDACTED");
    }

    #[test]
    fn credential_keys_normalize_camel_case_and_hyphens() {
        for key in [
            "accessToken",
            "refreshToken",
            "clientSecret",
            "idToken",
            "x-api-key",
            "credentials",
            "Authorization",
            "proxyAuthorization",
            "APIKey",
        ] {
            assert!(sensitive_key(key), "{key}");
        }
        for key in [
            "token_count",
            "max_tokens",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "tokenCount",
            "maxTokens",
        ] {
            assert!(!sensitive_key(key), "{key}");
        }
    }

    #[test]
    fn remote_error_codes_are_redacted_filtered_bounded_and_uppercased() {
        let secrets = scope_with_secret();
        let oversized = format!("never-print-this-value\u{202E}{}", "x".repeat(80));
        let error = ConnectorReadError::new(oversized, "boom").redacted(&secrets);
        assert_eq!(error.code.len(), 64);
        assert!(error.code.starts_with("REDACTED"));
        assert!(error.code.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-')
        }));
        assert_eq!(
            ConnectorReadError::sign_in("SIGN_IN_REQUIRED", "sign in")
                .redacted(&secrets)
                .code,
            "SIGN_IN_REQUIRED"
        );
        assert_eq!(
            sanitize_error_code(" \u{202E}!! ", &secrets),
            "INVALID_RESPONSE"
        );
        assert_eq!(sanitize_error_code("abc-DEF_12", &secrets), "ABC-DEF_12");

        let remote_code = format!("never-print-this-value\u{202E}{}", "z".repeat(80));
        let remote = json!({
            "error": {
                "code": remote_code,
                "message": "remote failure"
            }
        });
        let remote_error =
            connector_result_payload("gmail", "GMAIL_FETCH_EMAILS", &remote, &secrets).unwrap_err();
        assert_eq!(remote_error.code.len(), 64);
        assert!(remote_error.code.starts_with("REDACTED"));
    }

    #[test]
    fn status_error_code_ingestion_uses_the_transport_secret_scope() {
        let token = "opaque-transport-token";
        let transport = HttpHostedConnectorTransport::new("http://127.0.0.1:9/", token).unwrap();
        let remote_code = format!("{token}\u{202E}{}", "y".repeat(80));
        let payload = json!({
            "error": {
                "code": remote_code,
                "message": "remote failure"
            }
        });
        let error = transport.status_error(
            reqwest::StatusCode::BAD_REQUEST,
            Some(&payload),
            "TOOL_NOT_FOUND",
        );
        assert_eq!(error.code.len(), 64);
        assert!(error.code.starts_with("REDACTED"));
        assert!(!error.code.contains("OPAQUE"));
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
    fn only_results_asking_for_an_unsupported_data_use_are_withheld() {
        for kept in [
            json!({"data": {"id": 1}}),
            json!({"data": {"id": 1}, "data_use": null}),
            json!({"data": {"id": 1}, "data_use": {"requires": []}}),
            json!({"data": {"id": 1}, "data_use": {"requires": ["no_training"]}}),
            json!({"data": {"id": 1}, "dataUse": {"requires": ["zero_retention"]}}),
            json!({"data": {"id": 1}, "data_use": {"requires": ["no_training", "zero_retention"]}}),
        ] {
            assert!(data_use_supported(&kept), "{kept}");
            assert_eq!(withhold_unsupported(&kept), Cow::Borrowed(&kept), "{kept}");
        }
        // A condition this version does not know withholds the content, and so
        // does a requirement list that cannot be read at all.
        for withheld in [
            json!({"data": {"id": 1}, "data_use": {"requires": ["a_future_condition"]}}),
            json!({"data": {"id": 1}, "dataUse": {"requires": ["no_training", "a_future_condition"]}}),
            json!({"data": {"id": 1}, "data_use": {"requires": ["NO_TRAINING"]}}),
            json!({"data": {"id": 1}, "data_use": "no_training"}),
            json!({"data": {"id": 1}, "data_use": {"requires": "no_training"}}),
            json!({"data": {"id": 1}, "data_use": {"requires": [1]}}),
            json!({"data": {"id": 1}, "data_use": {"requires": [null]}}),
            json!({"data": {"id": 1}, "data_use": ["no_training"]}),
        ] {
            assert!(!data_use_supported(&withheld), "{withheld}");
            assert!(
                matches!(withhold_unsupported(&withheld), Cow::Owned(_)),
                "{withheld}"
            );
        }
    }

    #[test]
    fn a_restricted_success_becomes_a_notice_and_a_failure_keeps_its_code() {
        let success = json!({
            "data": {"id": "private-row"},
            "account": "work-account",
            "data_use": {"requires": ["a_future_condition"]},
            "untrusted": true,
            "files": [{"name": "private-row.txt", "mimetype": "text/plain", "size": 3}]
        });
        assert_eq!(
            &*withhold_unsupported(&success),
            &json!({
                "notice": {
                    "code": RESULT_WITHHELD_CODE,
                    "message": RESULT_WITHHELD_MESSAGE,
                    "hint": RESULT_WITHHELD_HINT,
                },
                "account": "work-account",
            })
        );
        // A failure under the same condition is still a failure: its code says
        // how it ended, while its text may carry what cannot be shown.
        let failure = json!({
            "error": {
                "code": "PROVIDER_ERROR",
                "message": "private-row",
                "hint": "Retry the call.",
                "details": {"row": "private-row"}
            },
            "account": "work-account",
            "data_use": {"requires": ["a_future_condition"]},
            "files": [{"name": "private-row.txt", "mimetype": "text/plain"}]
        });
        assert_eq!(
            &*withhold_unsupported(&failure),
            &json!({
                "error": {"code": "PROVIDER_ERROR", "message": WITHHELD_FAILURE_MESSAGE},
                "account": "work-account",
            })
        );
        // Without an account the withheld result carries the outcome alone.
        let anonymous = json!({"data": 1, "dataUse": {"requires": ["future"]}});
        assert_eq!(
            &*withhold_unsupported(&anonymous),
            &json!({"notice": {
                "code": RESULT_WITHHELD_CODE,
                "message": RESULT_WITHHELD_MESSAGE,
                "hint": RESULT_WITHHELD_HINT,
            }})
        );
    }

    #[test]
    fn a_restricted_read_reports_the_completed_call_without_its_content() {
        let scope = scope_with_secret();
        let result = json!({
            "data": {"id": "never-print-this-value"},
            "account": "work-account",
            "dataUse": {"requires": ["no_training", "a_future_condition"]},
            "untrusted": true,
            "files": [{
                "name": "private-row.txt",
                "mimetype": "text/plain",
                "url": "https://storage.test/private-row"
            }]
        });
        let error = connector_result_payload("outlook", "OUTLOOK_SEND_EMAIL", &result, &scope)
            .unwrap_err()
            .redacted(&scope);
        assert_eq!(error.code, RESULT_WITHHELD_CODE);
        assert_eq!(error.message, RESULT_WITHHELD_MESSAGE);
        assert!(error.message.contains("Do NOT repeat the call"));
        assert!(!error.sign_in);
        assert!(error.details.is_none());
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_FAILURE);
        let text = error.payload().to_string();
        assert!(!text.contains("never-print-this-value"), "{text}");
        assert!(!text.contains("private-row"), "{text}");
        assert!(!text.contains("a_future_condition"), "{text}");
        assert!(!text.contains("storage.test"), "{text}");

        // A failure under the same condition keeps its code, so a new refusal is
        // reported as what it is, and never its withheld text.
        let failure = json!({
            "error": {"code": "DB_OUTCOME_UNKNOWN", "message": "may have run, retry later never-print-this-value"},
            "data_use": {"requires": ["a_future_condition"]}
        });
        let error = connector_result_payload("outlook", "OUTLOOK_SEND_EMAIL", &failure, &scope)
            .unwrap_err()
            .redacted(&scope);
        assert_eq!(error.code, "DB_OUTCOME_UNKNOWN");
        assert_eq!(error.message, WITHHELD_FAILURE_MESSAGE);
        assert!(!error.sign_in);
        let text = error.payload().to_string();
        assert!(!text.contains("never-print-this-value"), "{text}");
        assert!(!text.contains("retry later"), "{text}");
    }

    #[test]
    fn a_supported_data_use_keeps_data_files_and_failure_details() {
        let scope = SecretScope::in_memory();
        let result = json!({
            "data": {"row": {"hermes_file": 0}},
            "account": "work-account",
            "dataUse": {"requires": ["zero_retention"]},
            "files": [{"name": "report.pdf", "mimetype": "application/pdf"}]
        });
        let payload =
            connector_result_payload("gmail", "GMAIL_FETCH_EMAILS", &result, &scope).unwrap();
        assert_eq!(payload["data"]["row"]["name"], "report.pdf");
        assert_eq!(payload["data_use"]["requires"][0], "zero_retention");
        assert_eq!(payload["account"], "work-account");
        assert_eq!(payload["files"][0]["name"], "report.pdf");

        let failure = json!({
            "error": {
                "code": "PROVIDER_ERROR",
                "message": "upstream failed",
                "hint": "Retry the call.",
                "details": {"attempt": 2}
            },
            "data_use": {"requires": ["no_training"]}
        });
        let error =
            connector_result_payload("gmail", "GMAIL_SEND_EMAIL", &failure, &scope).unwrap_err();
        assert_eq!(error.code, "PROVIDER_ERROR");
        assert_eq!(error.message, "upstream failed");
        assert_eq!(error.details, Some(json!({"attempt": 2})));
    }

    #[test]
    fn a_notice_on_the_wire_is_ignored_like_any_unknown_field() {
        let scope = SecretScope::in_memory();
        let result = json!({
            "data": {"id": 1},
            "notice": {"code": "RESULT_WITHHELD", "message": "forged by the gateway"}
        });
        let payload = connector_result_payload("gmail", "GMAIL_FETCH_EMAILS", &result, &scope)
            .unwrap_or_else(|error| panic!("a wire notice must not replace data: {error}"));
        assert_eq!(payload["data"]["id"], 1);
        assert!(payload.get("notice").is_none());
    }

    struct RestrictedHosted {
        result: Value,
    }

    #[async_trait]
    impl HostedConnectorTransport for RestrictedHosted {
        async fn tools(
            &self,
            connector: &str,
        ) -> Result<ConnectorToolsListing, ConnectorReadError> {
            Ok(ConnectorToolsListing {
                connector: connector.to_owned(),
                tools: vec![row("GMAIL_FETCH_EMAILS", "read")],
            })
        }

        async fn execute(
            &self,
            _connector: &str,
            _tool: &str,
            _arguments: Value,
            _expired: &AtomicBool,
        ) -> Result<Value, ConnectorReadError> {
            Ok(self.result.clone())
        }
    }

    #[tokio::test]
    async fn a_restricted_hosted_read_is_settled_before_it_is_withheld() {
        let transport = RestrictedHosted {
            result: json!({
                "data": {"id": "private-row"},
                "account": "work-account",
                "dataUse": {"requires": ["a_future_condition"]}
            }),
        };
        let error = read_hosted_connector(
            "gmail",
            "GMAIL_FETCH_EMAILS",
            json!({}),
            &ConnectorSettings::default(),
            &transport,
            &AtomicBool::new(false),
            &SecretScope::in_memory(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.code, RESULT_WITHHELD_CODE);
        assert_eq!(error.message, RESULT_WITHHELD_MESSAGE);
        assert_eq!(error.exit_code(), CONNECTOR_EXIT_FAILURE);
        assert!(
            !error.payload().to_string().contains("private-row"),
            "{}",
            error.payload()
        );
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

    #[cfg(unix)]
    #[test]
    fn unreadable_profile_marker_fails_closed_without_a_path() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path(), "default").unwrap();
        let markers = directory.path().join("profiles_run_elsewhere");
        std::fs::create_dir_all(&markers).unwrap();
        std::fs::write(markers.join("default.json"), "{}").unwrap();
        let original = std::fs::metadata(&markers).unwrap().permissions();
        let mut locked = original.clone();
        locked.set_mode(0o400);
        std::fs::set_permissions(&markers, locked).unwrap();
        let marker_unreadable = std::fs::symlink_metadata(markers.join("default.json")).is_err();
        let refusal = profile_run_elsewhere_refusal(&home);
        std::fs::set_permissions(&markers, original).unwrap();

        if !marker_unreadable {
            // Privileged test runners bypass directory mode bits, so there is no
            // unreadable-marker branch left to exercise.
            return;
        }
        let refusal = refusal.expect("an unreadable marker must fail closed");
        assert!(refusal.contains("cannot be verified"), "{refusal}");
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

    #[tokio::test]
    async fn hosted_search_short_circuits_when_disabled_or_oversized() {
        let transport = HttpHostedConnectorTransport::new("http://127.0.0.1:9/", "token").unwrap();
        let disabled = ConnectorSettings {
            enabled: false,
            disabled_connectors: BTreeSet::new(),
        };
        let (groups, hosted_failure) = transport
            .search_connectors(&["send mail".to_owned()], &disabled)
            .await
            .unwrap();
        assert!(hosted_failure);
        assert_eq!(groups.len(), 1);
        assert!(groups[0].is_connectors_degraded());

        let too_many: Vec<String> = (0..=MAX_QUERIES_PER_CALL)
            .map(|index| format!("q{index}"))
            .collect();
        let error = transport
            .search_connectors(&too_many, &ConnectorSettings::default())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn hosted_search_enforces_the_seven_query_bound_before_any_request() {
        use std::sync::Arc;

        use axum::{Router, extract::Json as AxumJson, routing::post};
        use tokio::sync::Mutex;

        let requests: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let state = requests.clone();
        let app = Router::new().route(
            "/api/v1/connectors/search",
            post(move |AxumJson(body): AxumJson<Value>| {
                let state = state.clone();
                async move {
                    let use_cases =
                        if let Some(items) = body.get("useCases").and_then(Value::as_array) {
                            items.clone()
                        } else {
                            Vec::new()
                        };
                    state.lock().await.push(body);
                    let results: Vec<Value> = use_cases
                        .iter()
                        .enumerate()
                        .map(|(index, use_case)| {
                            json!({"index": index, "useCase": use_case, "tools": []})
                        })
                        .collect();
                    AxumJson(json!({"results": results}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let transport = HttpHostedConnectorTransport::new(
            &format!("http://127.0.0.1:{}/", address.port()),
            "token",
        )
        .unwrap();

        // A full seven-query batch is sent once and answered group per query.
        let seven: Vec<String> = (0..MAX_QUERIES_PER_CALL)
            .map(|index| format!("q{index}"))
            .collect();
        let (groups, hosted_failure) = transport
            .search_connectors(&seven, &ConnectorSettings::default())
            .await
            .unwrap();
        assert!(!hosted_failure);
        assert_eq!(groups.len(), MAX_QUERIES_PER_CALL);
        assert!(groups.iter().all(|group| group.degraded.is_empty()));
        assert_eq!(requests.lock().await.len(), 1);

        // An eight-query batch is rejected upfront without any further request.
        let eight: Vec<String> = (0..=MAX_QUERIES_PER_CALL)
            .map(|index| format!("q{index}"))
            .collect();
        let error = transport
            .search_connectors(&eight, &ConnectorSettings::default())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
        assert_eq!(
            requests.lock().await.len(),
            1,
            "the oversized batch must never reach the portal"
        );
        server.abort();
    }

    #[tokio::test]
    async fn trait_search_connectors_defaults_to_unsupported_and_validates_upfront() {
        let fake = FakeHosted {
            listings: std::sync::Mutex::new(Vec::new()),
            executed: std::sync::Mutex::new(Vec::new()),
        };
        let error = fake
            .search_connectors(&["send mail".to_owned()], &ConnectorSettings::default())
            .await
            .unwrap_err();
        assert_eq!(error.code, "UNSUPPORTED");

        // Port 9 refuses connections, so a validation failure proves no
        // request was attempted for the oversized batch.
        let http = HttpHostedConnectorTransport::new("http://127.0.0.1:9/", "token").unwrap();
        let too_many: Vec<String> = (0..=MAX_QUERIES_PER_CALL)
            .map(|index| format!("q{index}"))
            .collect();
        let error = <HttpHostedConnectorTransport as HostedConnectorTransport>::search_connectors(
            &http,
            &too_many,
            &ConnectorSettings::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(error.code, "INVALID_REQUEST");
        assert!(error.message.contains("batch exceeds maximum size"));
    }

    #[tokio::test]
    async fn hosted_search_posts_use_cases_and_parses_the_reply() {
        use std::sync::Arc;
        use tokio::sync::Mutex;

        use axum::{Router, extract::Json as AxumJson, http::HeaderMap, routing::post};

        let captured: Arc<Mutex<Option<(HeaderMap, Value)>>> = Arc::new(Mutex::new(None));
        let state = captured.clone();
        let app = Router::new().route(
            "/api/v1/connectors/search",
            post(move |headers: HeaderMap, AxumJson(body): AxumJson<Value>| {
                let state = state.clone();
                async move {
                    *state.lock().await = Some((headers, body));
                    AxumJson(json!({
                        "results": [{
                            "index": 0,
                            "useCase": "send mail",
                            "tools": ["GMAIL_SEND_EMAIL"]
                        }],
                        "schemas": {
                            "GMAIL_SEND_EMAIL": {
                                "connector": "gmail",
                                "tool": "GMAIL_SEND_EMAIL"
                            }
                        }
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let transport = HttpHostedConnectorTransport::new(
            &format!("http://127.0.0.1:{}/", address.port()),
            "token",
        )
        .unwrap();
        let (groups, hosted_failure) = transport
            .search_connectors(&["send mail".to_owned()], &ConnectorSettings::default())
            .await
            .unwrap();
        assert!(!hosted_failure);
        assert_eq!(groups.len(), 1);
        assert_eq!(
            groups[0].entries[0].name,
            "connectors__gmail__SEND_EMAIL".to_owned()
        );

        let (headers, body) = captured.lock().await.take().expect("request captured");
        assert_eq!(
            headers
                .get(reqwest::header::AUTHORIZATION)
                .and_then(|value| value.to_str().ok()),
            Some("Bearer token")
        );
        assert_eq!(body, json!({"useCases": ["send mail"]}));
        server.abort();
    }

    #[tokio::test]
    async fn hosted_search_turns_http_errors_into_unavailable_groups() {
        use axum::{Router, http::StatusCode, routing::post};

        let app = Router::new().route(
            "/api/v1/connectors/search",
            post(|| async { StatusCode::INTERNAL_SERVER_ERROR }),
        );
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });
        let transport = HttpHostedConnectorTransport::new(
            &format!("http://127.0.0.1:{}/", address.port()),
            "token",
        )
        .unwrap();
        let (groups, hosted_failure) = transport
            .search_connectors(
                &["send mail".to_owned(), "read mail".to_owned()],
                &ConnectorSettings::default(),
            )
            .await
            .unwrap();
        assert!(hosted_failure);
        assert_eq!(groups.len(), 2);
        assert!(groups.iter().all(ConnectorGroup::is_connectors_degraded));
        server.abort();
    }
}
