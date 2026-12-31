#![forbid(unsafe_code)]

//! Unicode-safe MCP naming, scoped circuit breaking, coalesced refreshes, and process hardening.
//!
//! The module keeps provider-facing names lossless while retaining aliases used by existing policy
//! rules. Reporting is separate from cached prompt text, and subprocess helpers fail closed without
//! exposing credentials in diagnostics.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::time::Duration;

use hermes_security::Redactor;
use regex::Regex;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Prefix used by registered MCP tools.
pub const MCP_TOOL_NAME_PREFIX: &str = "mcp__";
/// Maximum provider-facing tool-name length.
pub const MCP_TOOL_NAME_MAX_LENGTH: usize = 64;
/// Number of hexadecimal SHA-256 characters used to disambiguate names.
pub const MCP_TOOL_NAME_HASH_LENGTH: usize = 8;
/// Environment variable used to keep command text off the shell's arguments.
pub const COMMAND_ENV_VAR: &str = "HERMES_RUN_COMMAND";
/// Maximum characters retained in a down-server connection reason.
pub const DOWN_REASON_MAX_CHARS: usize = 200;

const MAX_REMEMBERED_OLD_NAMES: usize = 4096;
/// Every upstream `_UTILITY_HANDLER_FACTORIES` key (`tools/mcp/handlers.py`), including the
/// event-surface utilities, so cached schemas re-derive live names instead of being dropped.
const UTILITY_HANDLERS: [&str; 7] = [
    "list_resources",
    "read_resource",
    "list_prompts",
    "get_prompt",
    "list_event_types",
    "subscribe_event",
    "unsubscribe_event",
];

/// Registry of provider names and their pre-suffix aliases for policy matching.
#[derive(Clone, Default)]
pub struct McpToolNameRegistry {
    old_names: BTreeMap<String, String>,
    insertion_order: VecDeque<String>,
}

impl fmt::Debug for McpToolNameRegistry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpToolNameRegistry")
            .field("remembered_aliases", &self.old_names.len())
            .finish_non_exhaustive()
    }
}

impl McpToolNameRegistry {
    /// Construct an empty name registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compute a stable provider-valid name and remember its legacy alias when needed.
    ///
    /// ASCII-only names retain the historical naming rule. Non-ASCII input receives an eight-digit
    /// SHA-256 suffix before lossy sanitization can merge distinct names.
    pub fn prefixed_tool_name(&mut self, server_name: &str, tool_name: &str) -> String {
        let full_name = format!(
            "{MCP_TOOL_NAME_PREFIX}{}__{}",
            sanitize_mcp_name_component(server_name),
            sanitize_mcp_name_component(tool_name)
        );
        let mut original = String::with_capacity(server_name.len() + tool_name.len() + 1);
        original.push_str(server_name);
        original.push('\0');
        original.push_str(tool_name);
        if original.is_ascii() {
            return clamp_tool_name(&full_name);
        }
        let new_name = clamp_with_digest(&full_name, &original);
        let old_name = clamp_tool_name(&full_name);
        self.remember_old_name(new_name.clone(), old_name);
        new_name
    }

    /// Return the registered name plus the legacy name existing user rules may still name.
    #[must_use]
    pub fn names_for_user_rules(&self, tool_name: &str) -> Vec<String> {
        let mut names = vec![tool_name.to_owned()];
        if let Some(old_name) = self.old_names.get(tool_name)
            && old_name != tool_name
        {
            names.push(old_name.clone());
        }
        names
    }

    /// Rebuild aliases from cached original tool and utility names without connecting to a server.
    pub fn load_cached_tool_names<'a>(
        &mut self,
        server_name: &str,
        tool_names: impl IntoIterator<Item = &'a str>,
    ) {
        for tool_name in tool_names {
            let _ = self.prefixed_tool_name(server_name, tool_name);
        }
    }

    /// Re-derive cached utility schemas from the server and handler key, never from a stale name.
    pub fn utility_tools_from_cache(
        &mut self,
        server_name: &str,
        entries: &[CachedUtilityTool],
    ) -> Vec<CachedUtilityTool> {
        entries
            .iter()
            .filter(|entry| UTILITY_HANDLERS.contains(&entry.handler_key.as_str()))
            .filter_map(|entry| {
                let mut schema = entry.schema.as_object().cloned()?;
                let name = self.prefixed_tool_name(server_name, &entry.handler_key);
                let _ = schema.insert("name".to_owned(), Value::String(name));
                Some(CachedUtilityTool {
                    handler_key: entry.handler_key.clone(),
                    schema: Value::Object(schema),
                })
            })
            .collect()
    }

    /// Evaluate a literal or regular-expression tool rule against every accepted alias.
    #[must_use]
    pub fn rule_matches(&self, tool_name: &str, rule: &McpToolRule) -> bool {
        self.names_for_user_rules(tool_name)
            .iter()
            .any(|name| rule.matches(name))
    }

    fn remember_old_name(&mut self, new_name: String, old_name: String) {
        match self.old_names.entry(new_name) {
            Entry::Occupied(mut entry) => {
                let _ = entry.insert(old_name);
            }
            Entry::Vacant(entry) => {
                let new_name = entry.key().clone();
                let _ = entry.insert(old_name);
                // The new alias is queued after eviction, so the loop can never evict it.
                while self.old_names.len() > MAX_REMEMBERED_OLD_NAMES {
                    let Some(oldest) = self.insertion_order.pop_front() else {
                        break;
                    };
                    self.old_names.remove(&oldest);
                }
                self.insertion_order.push_back(new_name);
            }
        }
    }
}

/// One cached utility schema and its stable handler key.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedUtilityTool {
    /// Utility operation used both for dispatch and for current-name derivation.
    pub handler_key: String,
    /// JSON schema; its `name` property is refreshed on registration.
    pub schema: Value,
}

/// Compiled full-match tool rule with a literal fallback for invalid patterns.
#[derive(Clone)]
pub struct McpToolRule {
    source: String,
    regex: Option<Regex>,
}

impl McpToolRule {
    /// Compile a full-match regular expression, or preserve an invalid expression as a literal.
    #[must_use]
    pub fn new(pattern: &str) -> Self {
        let regex = Regex::new(&format!(r"\A(?:{pattern})\z")).ok();
        Self {
            source: pattern.to_owned(),
            regex,
        }
    }

    /// Match one candidate name using full-string semantics.
    #[must_use]
    pub fn matches(&self, name: &str) -> bool {
        self.regex
            .as_ref()
            .map_or(self.source == name, |regex| regex.is_match(name))
    }
}

impl fmt::Debug for McpToolRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpToolRule")
            .field("compiled", &self.regex.is_some())
            .finish_non_exhaustive()
    }
}

fn sanitize_mcp_name_component(component: &str) -> String {
    component
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || character == '_' {
                character
            } else {
                '_'
            }
        })
        .collect()
}

fn clamp_tool_name(full_name: &str) -> String {
    if full_name.len() <= MCP_TOOL_NAME_MAX_LENGTH {
        full_name.to_owned()
    } else {
        clamp_with_digest(full_name, full_name)
    }
}

fn clamp_with_digest(full_name: &str, hash_input: &str) -> String {
    let digest = hex::encode(Sha256::digest(hash_input.as_bytes()));
    let suffix = format!("_{}", &digest[..MCP_TOOL_NAME_HASH_LENGTH]);
    let prefix_len = MCP_TOOL_NAME_MAX_LENGTH.saturating_sub(suffix.len());
    let boundary = floor_char_boundary(full_name, prefix_len);
    format!("{}{suffix}", &full_name[..boundary])
}

/// Largest UTF-8 character boundary at or below `index`, so a prefix slice never splits a
/// character and a name that already fits is kept whole instead of losing its last character.
fn floor_char_boundary(full_name: &str, index: usize) -> usize {
    if index >= full_name.len() {
        return full_name.len();
    }
    full_name
        .char_indices()
        .map(|(boundary, _)| boundary)
        .take_while(|boundary| *boundary <= index)
        .last()
        .unwrap_or(0)
}

/// Whether an MCP call reached its application or failed in transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpCallOutcome {
    /// The server returned a successful result and closes the breaker.
    Success,
    /// The server returned an application-level rejection.
    ApplicationError,
    /// The server did not produce a usable response.
    TransportError,
}

/// Scope of an open circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum McpCircuitScope {
    /// Every application-rejected tool in the current streak.
    ApplicationTools(BTreeSet<String>),
    /// Every tool on a server with a transport failure in the streak.
    WholeServer,
}

/// Admission refusal returned for an open circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpCircuitBlock {
    /// Tools blocked by this opening.
    pub scope: McpCircuitScope,
    /// Consecutive strikes in the current streak.
    pub failures: u32,
    /// Remaining pause, clamped to at least one second.
    pub retry_after: Duration,
}

#[derive(Debug, Clone, Default)]
struct CircuitState {
    failures: u32,
    all_application: bool,
    application_tools: BTreeSet<String>,
    opened_at: Option<Duration>,
}

/// Session-scoped MCP circuit-breaker ledgers.
#[derive(Debug, Clone)]
pub struct McpCircuitBreaker {
    threshold: u32,
    cooldown: Duration,
    states: BTreeMap<String, CircuitState>,
}

impl McpCircuitBreaker {
    /// Construct with a positive strike threshold and cooldown.
    #[must_use]
    pub fn new(threshold: u32, cooldown: Duration) -> Self {
        Self {
            threshold: threshold.max(1),
            cooldown,
            states: BTreeMap::new(),
        }
    }

    /// Record the first attempt or a recovered retry for the original tool name.
    pub fn record_outcome(
        &mut self,
        server_name: &str,
        tool_name: &str,
        outcome: McpCallOutcome,
        now: Duration,
    ) {
        match outcome {
            McpCallOutcome::Success => {
                self.states.remove(server_name);
            }
            McpCallOutcome::ApplicationError => {
                let state = self.states.entry(server_name.to_owned()).or_default();
                state.failures = state.failures.saturating_add(1);
                state.all_application = state.failures == 1 || state.all_application;
                if state.all_application {
                    let _ = state.application_tools.insert(tool_name.to_owned());
                } else {
                    state.application_tools.clear();
                }
                if state.failures >= self.threshold {
                    state.opened_at = Some(now);
                }
            }
            McpCallOutcome::TransportError => {
                let state = self.states.entry(server_name.to_owned()).or_default();
                state.failures = state.failures.saturating_add(1);
                state.all_application = false;
                state.application_tools.clear();
                if state.failures >= self.threshold {
                    state.opened_at = Some(now);
                }
            }
        }
    }

    /// Record an application error returned by an auth, session, or stdio recovery retry.
    pub fn record_recovered_retry(
        &mut self,
        server_name: &str,
        original_tool_name: &str,
        outcome: McpCallOutcome,
        now: Duration,
    ) {
        self.record_outcome(server_name, original_tool_name, outcome, now);
    }

    /// Check admission for one tool, allowing healthy sibling tools through application-only openings.
    #[must_use]
    pub fn check(
        &self,
        server_name: &str,
        tool_name: &str,
        now: Duration,
    ) -> Option<McpCircuitBlock> {
        let state = self.states.get(server_name)?;
        let opened_at = state.opened_at?;
        let age = now.saturating_sub(opened_at);
        if age >= self.cooldown {
            return None;
        }
        let scope = if state.all_application {
            let tools = state.application_tools.clone();
            if !tools.is_empty() && !tools.contains(tool_name) {
                return None;
            }
            McpCircuitScope::ApplicationTools(tools)
        } else {
            McpCircuitScope::WholeServer
        };
        Some(McpCircuitBlock {
            scope,
            failures: state.failures,
            retry_after: self
                .cooldown
                .saturating_sub(age)
                .max(Duration::from_secs(1)),
        })
    }

    /// Move every breaker field, including application-tool scoping, to a resolved server key.
    pub fn rekey_unscoped(&mut self, old_key: &str, new_key: &str) -> bool {
        if old_key == new_key {
            return self.states.contains_key(old_key);
        }
        let Some(old) = self.states.remove(old_key) else {
            return false;
        };
        self.states
            .entry(new_key.to_owned())
            .and_modify(|current| {
                current.failures = current.failures.max(old.failures);
                current.all_application &= old.all_application;
                if current.all_application {
                    current
                        .application_tools
                        .extend(old.application_tools.clone());
                } else {
                    current.application_tools.clear();
                }
                current.opened_at = match (current.opened_at, old.opened_at) {
                    (Some(left), Some(right)) => Some(left.max(right)),
                    (left, right) => left.or(right),
                };
            })
            .or_insert(old);
        true
    }
}

/// Action requested of the caller when a list-change notification arrives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpRefreshSchedule {
    /// Start a refresh pass. All later notifications share this active pass.
    Start,
    /// Join the active refresh and request at most one follow-up pass.
    Coalesced,
}

/// Action after a refresh pass, whether that pass succeeded or failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpRefreshCompletion {
    /// Run the single requested follow-up.
    RunFollowUp,
    /// Become idle with no queued work.
    Finish,
}

/// Single-flight coalescer for `notifications/tools/list_changed`.
#[derive(Debug, Clone, Default)]
pub struct McpRefreshCoalescer {
    active: bool,
    follow_up: bool,
}

impl McpRefreshCoalescer {
    /// Record one notification without allocating a task per notification.
    pub fn request(&mut self) -> McpRefreshSchedule {
        if self.active {
            self.follow_up = true;
            McpRefreshSchedule::Coalesced
        } else {
            self.active = true;
            self.follow_up = false;
            McpRefreshSchedule::Start
        }
    }

    /// Complete the active pass. The check and transition are one synchronous operation.
    pub fn complete_pass(&mut self) -> McpRefreshCompletion {
        if self.follow_up {
            self.follow_up = false;
            McpRefreshCompletion::RunFollowUp
        } else {
            self.active = false;
            McpRefreshCompletion::Finish
        }
    }

    /// Whether a refresh pass is currently active.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }
}

/// OAuth configuration value, retaining whether environment rendering actually succeeded.
#[derive(Clone, PartialEq, Eq)]
pub enum OAuthConfigValue {
    /// Literal configuration text. `${VAR}` references may be unresolved.
    Plain(String),
    /// Rendered text. A successful value is never reinterpreted as an unresolved reference.
    Rendered {
        /// Value produced by rendering.
        value: String,
        /// Whether any source variable was missing.
        missed: bool,
    },
}

impl OAuthConfigValue {
    fn as_str(&self) -> &str {
        match self {
            Self::Plain(value) | Self::Rendered { value, .. } => value,
        }
    }

    fn can_contain_unset_ref(&self) -> bool {
        match self {
            Self::Plain(_) => true,
            Self::Rendered { missed, .. } => *missed,
        }
    }
}

impl fmt::Debug for OAuthConfigValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("OAuthConfigValue([REDACTED])")
    }
}

/// OAuth client settings. Formatting never exposes client identifiers, secrets, or callback URLs.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct OAuthClientConfig {
    values: BTreeMap<String, OAuthConfigValue>,
    pinned_loopback_override: bool,
}

impl OAuthClientConfig {
    /// Construct from literal key-value pairs.
    #[must_use]
    pub fn from_pairs<const N: usize>(pairs: [(&str, &str); N]) -> Self {
        let mut config = Self::default();
        for (name, value) in pairs {
            config.insert_plain(name, value);
        }
        config
    }

    /// Insert literal text.
    pub fn insert_plain(&mut self, name: &str, value: &str) {
        let _ = self
            .values
            .insert(name.to_owned(), OAuthConfigValue::Plain(value.to_owned()));
    }

    /// Insert environment-rendered text and whether a source variable was missing.
    pub fn insert_rendered(&mut self, name: &str, value: &str, missed: bool) {
        let _ = self.values.insert(
            name.to_owned(),
            OAuthConfigValue::Rendered {
                value: value.to_owned(),
                missed,
            },
        );
    }

    /// Return a configured value for protocol use, never for logging.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(OAuthConfigValue::as_str)
    }

    /// Whether a pinned pre-registered callback must keep its loopback listener.
    #[must_use]
    pub fn pinned_loopback(&self) -> bool {
        self.pinned_loopback_override
            || (self.get("client_id").is_some_and(|id| !id.is_empty())
                && self
                    .get("redirect_port")
                    .is_some_and(|port| !port.is_empty()))
    }
}

impl fmt::Debug for OAuthClientConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OAuthClientConfig")
            .field("keys", &self.values.keys().collect::<Vec<_>>())
            .field("pinned_loopback", &self.pinned_loopback())
            .finish_non_exhaustive()
    }
}

/// Result of preparing OAuth settings before loading or replacing stored sign-in state.
#[derive(Debug, Clone)]
pub struct PreparedOAuthConfig {
    /// Safe effective configuration with unresolved client fields removed together.
    pub config: OAuthClientConfig,
    /// Unset references whose configured client was ignored.
    pub ignored_variables: BTreeSet<String>,
}

/// Drop a configured OAuth client when either client field references an unset variable.
#[must_use]
pub fn prepare_oauth_config(mut config: OAuthClientConfig) -> PreparedOAuthConfig {
    let ignored_variables = unset_client_refs(&config);
    if !ignored_variables.is_empty() {
        config.pinned_loopback_override = config.pinned_loopback();
        config.values.remove("client_id");
        config.values.remove("client_secret");
    }
    PreparedOAuthConfig {
        config,
        ignored_variables,
    }
}

/// Whether applying `new_config` must discard an existing client registration and its sign-in.
#[must_use]
pub fn configured_client_drops_sign_in(
    stored_client: &OAuthClientConfig,
    new_config: &OAuthClientConfig,
) -> bool {
    let Some(new_id) = new_config.get("client_id") else {
        return false;
    };
    if !unset_client_refs(new_config).is_empty() {
        return false;
    }
    let Some(old_id) = stored_client.get("client_id") else {
        return false;
    };
    old_id != new_id || stored_client.get("client_secret") != new_config.get("client_secret")
}

fn unset_client_refs(config: &OAuthClientConfig) -> BTreeSet<String> {
    ["client_id", "client_secret"]
        .iter()
        .filter_map(|key| config.values.get(*key))
        .filter(|value| value.can_contain_unset_ref())
        .flat_map(|value| extract_unset_refs(value.as_str()))
        .collect()
}

/// Prefix of `text` that can still hold a complete `${NAME}` reference.
///
/// Upstream's environment-variable pattern is `${...}`: nothing after the last
/// `}` can match, so a caller that rescans per `${` skips the tail instead of
/// turning the scan quadratic. An input with no closing brace has no complete
/// reference at all.
#[must_use]
pub fn env_ref_scan_text(text: &str) -> &str {
    text.rfind('}')
        .and_then(|end| text.get(..=end))
        .unwrap_or_default()
}

fn extract_unset_refs(value: &str) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    let mut rest = env_ref_scan_text(value);
    while let Some(start) = rest.find("${") {
        let Some(after_start) = rest.get(start + 2..) else {
            break;
        };
        let Some(end) = after_start.find('}') else {
            break;
        };
        let name = &after_start[..end];
        // Upstream `_ENV_VAR_PATTERN` is `\$\{([^}]+)\}`: any non-empty interior counts, so
        // `${MY-CLIENT}`, `${123}`, and `${A.B}` are references even though they are not
        // identifier-shaped, and `${}` never is.
        if !name.is_empty() {
            let _ = refs.insert(format!("${{{name}}}"));
        }
        rest = &after_start[end + 1..];
    }
    refs
}

/// Coarse availability state relevant to missed tool lookups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpAvailability {
    /// Startup or last connection failed.
    Failed,
    /// Initial connection is still in progress.
    Connecting,
    /// The server is configured but has not connected.
    Configured,
    /// The server is currently available.
    Ready,
}

/// Runtime status of one configured MCP server. Its `Debug` output sanitizes connection errors.
#[derive(Clone)]
pub struct McpServerStatus {
    /// Original configured server name.
    pub name: String,
    /// Current availability.
    pub availability: McpAvailability,
    /// Whether a user sign-in is required.
    pub needs_auth: bool,
    /// Whether configured credentials were rejected.
    pub credentials_rejected: bool,
    /// Raw connection error, used only through the sanitizing reporter.
    pub error: Option<String>,
    /// Whether lazy or idle-recycled tools remain registered and reconnect on use.
    pub restart_on_use: bool,
}

impl McpServerStatus {
    /// Construct a basic unavailable status.
    #[must_use]
    pub fn unavailable(name: &str, availability: McpAvailability) -> Self {
        Self {
            name: name.to_owned(),
            availability,
            needs_auth: false,
            credentials_rejected: false,
            error: None,
            restart_on_use: false,
        }
    }
}

impl fmt::Debug for McpServerStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpServerStatus")
            .field("name", &self.name)
            .field("availability", &self.availability)
            .field("needs_auth", &self.needs_auth)
            .field("credentials_rejected", &self.credentials_rejected)
            .field(
                "error",
                &self.error.as_deref().map(model_safe_connect_error),
            )
            .field("restart_on_use", &self.restart_on_use)
            .finish()
    }
}

/// Name and model-safe reason for one unavailable MCP server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnavailableMcpServer {
    /// Configured server name.
    pub name: String,
    /// Sanitized reason, without URL userinfo, paths, queries, or credential text.
    pub reason: String,
}

/// Return selected down servers in input order, excluding lazy and idle-recycled servers that
/// restart on use.
#[must_use]
pub fn down_mcp_servers<F>(
    statuses: &[McpServerStatus],
    mut selected: F,
) -> Vec<UnavailableMcpServer>
where
    F: FnMut(&str) -> bool,
{
    let mut rows = Vec::new();
    for entry in statuses {
        if entry.restart_on_use
            || entry.availability == McpAvailability::Ready
            || !selected(&entry.name)
        {
            continue;
        }
        let reason = if entry.needs_auth {
            "needs sign-in".to_owned()
        } else if entry.credentials_rejected {
            "its configured credentials were rejected".to_owned()
        } else if entry.availability == McpAvailability::Failed {
            entry.error.as_deref().map_or_else(
                || "lost its connection".to_owned(),
                |error| {
                    let error = model_safe_connect_error(error);
                    if error.is_empty() {
                        "lost its connection".to_owned()
                    } else {
                        format!("failed to connect: {error}")
                    }
                },
            )
        } else {
            "has not connected yet".to_owned()
        };
        rows.push(UnavailableMcpServer {
            name: entry.name.clone(),
            reason,
        });
    }
    rows
}

static URL_IN_TEXT: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#"(?i)(https?://)(?:[^\s/@'"]*@)?([^\s/?#'"]+)[^\s'"]*"#).ok());

/// Reduce URLs in an error to scheme and host, redact other sensitive text, then truncate safely.
#[must_use]
pub fn model_safe_connect_error(error: &str) -> String {
    let Some(regex) = URL_IN_TEXT.as_ref() else {
        return "[REDACTED_CONNECTION_ERROR]".to_owned();
    };
    let without_private_url_parts = regex.replace_all(error, "$1$2");
    let redacted = Redactor::redact_text(&without_private_url_parts, None);
    redacted
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(DOWN_REASON_MAX_CHARS)
        .collect()
}

/// Per-query tool-search outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSearchOutcome {
    /// All requested matches were loaded.
    Found,
    /// No matches were found.
    None,
    /// Only part of the requested match set loaded.
    Partial,
}

/// Origin of a match returned by tool search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolSearchMatch {
    /// A locally registered MCP or built-in tool.
    Local,
    /// A hosted application connector rather than the user's MCP server.
    HostedApp,
}

/// Search result fields needed to decide whether down servers belong in the result payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSearchGroup {
    /// Whether a local tool was loaded for this query.
    pub loaded: bool,
    /// Search outcome.
    pub outcome: ToolSearchOutcome,
    /// Returned matches.
    pub matches: Vec<ToolSearchMatch>,
}

/// Whether a missed lookup must include runtime MCP availability rows.
#[must_use]
pub fn search_should_report_down_servers(groups: &[ToolSearchGroup]) -> bool {
    groups.iter().any(|group| {
        !group.loaded
            && (matches!(
                group.outcome,
                ToolSearchOutcome::None | ToolSearchOutcome::Partial
            ) || !group.matches.is_empty()
                && group
                    .matches
                    .iter()
                    .all(|found| *found == ToolSearchMatch::HostedApp))
    })
}

/// Script-reader result used by lifecycle scanning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptScan {
    /// Text that must be recursively scanned. NUL bytes are removed by the caller's parser policy.
    Text(Vec<u8>),
    /// Nothing to scan, including the null device, directories, missing files, and known binaries.
    Skip,
    /// Fail closed because the candidate is unsafe or cannot be bounded safely.
    Unsafe(&'static str),
}

/// Read a referenced script with explicit null-device and bounded-size semantics.
///
/// The exact null-device path reads as empty. Other devices, FIFOs, and sockets fail closed. In
/// particular, `/dev/stdin` is inspected as the reader's own pipe, never mistaken for the null device.
/// On Unix the candidate is opened non-blocking and without following a final symlink, so a
/// writer-less FIFO fails closed immediately instead of stalling the scanner, and binary magics
/// are sniffed from the already-open descriptor rather than a second path reopen.
pub fn read_script_for_scan(path: &Path, byte_limit: usize) -> ScriptScan {
    if path == Path::new(dev_null()) {
        return ScriptScan::Skip;
    }
    if is_stdin_device_path(path) {
        return ScriptScan::Unsafe("special");
    }
    let Ok(mut file) = open_scan_candidate(path) else {
        return ScriptScan::Skip;
    };
    let Ok(metadata) = file.metadata() else {
        return ScriptScan::Unsafe("metadata");
    };
    if metadata.is_dir() {
        return ScriptScan::Skip;
    }
    if !metadata.is_file() {
        if is_null_metadata(&metadata) {
            return ScriptScan::Skip;
        }
        return ScriptScan::Unsafe("special");
    }
    let Ok(limit) = u64::try_from(byte_limit) else {
        return ScriptScan::Unsafe("size");
    };
    // Sniff a prefix from the already-open descriptor so a binary is skipped without a second
    // path reopen (a check-to-use race) and the sniffed bytes stay part of the scanned text. Not
    // keyed on a NUL byte alone: bash runs a text script straight past one.
    let mut sniffed = Vec::new();
    if (&mut file)
        .take(BINARY_SNIFF_BYTES)
        .read_to_end(&mut sniffed)
        .is_err()
    {
        return ScriptScan::Unsafe("read");
    }
    if has_binary_magic(&sniffed) {
        return ScriptScan::Skip;
    }
    let mut bytes = sniffed;
    let remaining = limit.saturating_add(1).saturating_sub(bytes.len() as u64);
    if (&mut file).take(remaining).read_to_end(&mut bytes).is_err() {
        return ScriptScan::Unsafe("read");
    }
    if has_binary_magic(&bytes) {
        return ScriptScan::Skip;
    }
    if bytes.len() > byte_limit {
        ScriptScan::Unsafe("size")
    } else {
        ScriptScan::Text(bytes)
    }
}

#[cfg(unix)]
fn open_scan_candidate(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    // `O_NONBLOCK` refuses to stall on a writer-less FIFO and `O_NOFOLLOW` refuses a symlink
    // planted at the final component, both without `unsafe`; the descriptor's own metadata then
    // decides the file type, so a FIFO that slips through still fails closed.
    let mut options = File::options();
    options.read(true).custom_flags(no_stall_no_follow_flags());
    options.open(path)
}

#[cfg(not(unix))]
fn open_scan_candidate(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

#[cfg(unix)]
fn is_null_metadata(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};

    if !metadata.file_type().is_char_device() {
        return false;
    }
    File::open(dev_null())
        .ok()
        .and_then(|file| file.metadata().ok())
        .is_some_and(|null| null.dev() == metadata.dev() && null.ino() == metadata.ino())
}

#[cfg(not(unix))]
fn is_null_metadata(_metadata: &std::fs::Metadata) -> bool {
    false
}

/// Bytes sniffed from an opened candidate before the full bounded read.
const BINARY_SNIFF_BYTES: u64 = 4096;

/// Prefix magics marking a compiled binary that is never a shell script. Mirrors upstream
/// `cron/script_reader.py::BINARY_MAGICS`.
const BINARY_MAGICS: [&[u8]; 10] = [
    b"\x7fELF",          // ELF: Linux/BSD executables and shared objects
    b"\xfe\xed\xfa\xce", // Mach-O 32-bit
    b"\xfe\xed\xfa\xcf", // Mach-O 64-bit
    b"\xce\xfa\xed\xfe", // Mach-O 32-bit, byte-swapped
    b"\xcf\xfa\xed\xfe", // Mach-O 64-bit, byte-swapped
    b"\xca\xfe\xba\xbe", // Mach-O universal ("fat") binary
    b"MZ",               // PE/COFF: Windows .exe/.dll
    b"!<arch>",          // static archive (.a)
    b"\x1f\x8b",         // gzip
    b"PK\x03\x04",       // zip (also .jar/.whl/.egg)
];

/// Whether a sniffed prefix marks a compiled binary; a shebang always scans as a script.
fn has_binary_magic(prefix: &[u8]) -> bool {
    if prefix.starts_with(b"#!") {
        return false;
    }
    BINARY_MAGICS.iter().any(|magic| prefix.starts_with(magic))
}

#[cfg(unix)]
const fn no_stall_no_follow_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
            )
        ),
        all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")),
        all(
            target_os = "linux",
            any(target_arch = "sparc", target_arch = "sparc64")
        ),
    )))]
    compile_error!("O_NOFOLLOW/O_NONBLOCK flags are not configured for this Unix target");

    FLAGS
}

/// Visit key that keeps null-device and stdin-script checks distinct after path resolution.
#[must_use]
pub fn script_visit_key(candidate: &Path, resolved: &Path) -> PathBuf {
    if resolved == Path::new(dev_null()) {
        candidate.to_path_buf()
    } else {
        resolved.to_path_buf()
    }
}

#[cfg(unix)]
const fn dev_null() -> &'static str {
    "/dev/null"
}

#[cfg(not(unix))]
const fn dev_null() -> &'static str {
    "NUL"
}

#[cfg(unix)]
fn is_stdin_device_path(path: &Path) -> bool {
    matches!(
        path.to_str(),
        Some("/dev/stdin" | "/dev/fd/0" | "/proc/self/fd/0")
    )
}

#[cfg(not(unix))]
fn is_stdin_device_path(_path: &Path) -> bool {
    false
}

/// Configure an isolated script-reader child with a pipe, never its own null device, on stdin.
pub fn configure_script_reader(command: &mut Command) {
    command.stdin(Stdio::piped());
}

/// Configure session-kernel cells with immediate EOF stdin, separate from the kernel request channel.
pub fn configure_session_kernel_cell(command: &mut Command) {
    command.stdin(Stdio::null());
}

/// Remove launcher identity variables that change how an ordinary child executes.
#[must_use]
pub fn sanitize_spawn_environment(
    environment: &BTreeMap<OsString, OsString>,
) -> BTreeMap<OsString, OsString> {
    environment
        .iter()
        .filter(|(name, _)| !is_supervised_process_identity(name))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// Apply a sanitized explicit environment rather than inheriting launcher Node mode.
pub fn apply_sanitized_spawn_environment(
    command: &mut Command,
    environment: &BTreeMap<OsString, OsString>,
) {
    command
        .env_clear()
        .envs(sanitize_spawn_environment(environment));
}

fn is_supervised_process_identity(name: &OsStr) -> bool {
    const VARIABLES: [&str; 7] = [
        "HERMES_LAUNCHD_LABEL",
        "HERMES_GATEWAY_EXTERNAL_SUPERVISOR",
        "NOTIFY_SOCKET",
        "WATCHDOG_USEC",
        "WATCHDOG_PID",
        "HERMES_SERVE_HEADLESS",
        "ELECTRON_RUN_AS_NODE",
    ];
    let Some(name) = name.to_str() else {
        return false;
    };
    VARIABLES
        .iter()
        .any(|candidate| name.eq_ignore_ascii_case(candidate))
}

/// Shell launch strategy chosen for local commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalShellStrategy {
    /// Command text is passed in an environment variable and unset before evaluation.
    Environment,
    /// Command text remains on argv for Windows or wrappers that clear the environment.
    Arguments,
}

/// Prepared local shell invocation. Its `Debug` output omits command and environment values.
#[derive(Clone)]
pub struct LocalShellLaunch {
    /// Shell argument vector.
    pub argv: Vec<OsString>,
    /// Additional environment required for this invocation.
    pub environment: BTreeMap<OsString, OsString>,
    /// Selected command-delivery strategy.
    pub strategy: LocalShellStrategy,
}

impl fmt::Debug for LocalShellLaunch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LocalShellLaunch")
            .field("strategy", &self.strategy)
            .field("argv", &"[REDACTED_COMMAND]")
            .field(
                "environment_keys",
                &self.environment.keys().collect::<Vec<_>>(),
            )
            .finish()
    }
}

/// Prepare a local shell whose own argv cannot be matched by `pkill -f` or `pgrep -f`.
#[must_use]
pub fn local_shell_launch(
    command: &str,
    login: bool,
    environment_may_be_cleared: bool,
) -> LocalShellLaunch {
    if cfg!(windows) || environment_may_be_cleared {
        let mut argv = vec![OsString::from("bash")];
        if login {
            argv.push(OsString::from("-l"));
        }
        argv.push(OsString::from("-c"));
        argv.push(OsString::from(command));
        LocalShellLaunch {
            argv,
            environment: BTreeMap::new(),
            strategy: LocalShellStrategy::Arguments,
        }
    } else {
        LocalShellLaunch {
            argv: bash_env_argv(login),
            environment: BTreeMap::from([(
                OsString::from(COMMAND_ENV_VAR),
                OsString::from(command),
            )]),
            strategy: LocalShellStrategy::Environment,
        }
    }
}

/// Prepare a Docker exec invocation independent of the client's environment and shell self-matching.
#[must_use]
pub fn docker_exec_launch(
    container: &str,
    command: &str,
    login: bool,
    preserved_environment: &BTreeMap<OsString, OsString>,
) -> LocalShellLaunch {
    let environment = sanitize_spawn_environment(preserved_environment);
    let mut argv = vec![OsString::from("docker"), OsString::from("exec")];
    for name in environment.keys() {
        argv.push(OsString::from("-e"));
        argv.push(name.clone());
    }
    argv.push(OsString::from("-e"));
    argv.push(OsString::from(format!("{COMMAND_ENV_VAR}={command}")));
    argv.push(OsString::from(container));
    argv.extend(bash_env_argv(login));
    LocalShellLaunch {
        argv,
        environment: sanitize_spawn_environment(preserved_environment),
        strategy: LocalShellStrategy::Environment,
    }
}

fn bash_env_argv(login: bool) -> Vec<OsString> {
    const EVAL_COMMAND_ENV: &str = concat!(
        "eval \"unset HERMES_RUN_COMMAND; ",
        "${HERMES_RUN_COMMAND:?was cleared before the command could run}\""
    );
    let mut argv = vec![OsString::from("bash")];
    if login {
        argv.push(OsString::from("-l"));
    }
    argv.push(OsString::from("-c"));
    argv.push(OsString::from(EVAL_COMMAND_ENV));
    argv
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::json;

    use super::*;

    #[test]
    fn unicode_names_are_stable_valid_and_never_collapse() {
        let groups = vec![
            vec![
                ("weather".to_owned(), "天气实况".to_owned()),
                ("weather".to_owned(), "生活指数".to_owned()),
                ("weather".to_owned(), "____".to_owned()),
            ],
            vec![
                ("天气".to_owned(), "search".to_owned()),
                ("地图".to_owned(), "search".to_owned()),
                ("__".to_owned(), "search".to_owned()),
            ],
            vec![
                ("weather".to_owned(), format!("{}甲", "预报".repeat(50))),
                ("weather".to_owned(), format!("{}乙", "预报".repeat(50))),
            ],
            vec![
                (format!("{}甲", "服务".repeat(50)), "search".to_owned()),
                (format!("{}乙", "服务".repeat(50)), "search".to_owned()),
            ],
        ];
        let mut registry = McpToolNameRegistry::new();
        for pairs in groups {
            let names = pairs
                .iter()
                .map(|(server, tool)| registry.prefixed_tool_name(server, tool))
                .collect::<Vec<_>>();
            assert_eq!(names.iter().collect::<BTreeSet<_>>().len(), pairs.len());
            for ((server, tool), name) in pairs.iter().zip(&names) {
                assert!(name.len() <= MCP_TOOL_NAME_MAX_LENGTH);
                assert!(
                    name.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
                    })
                );
                assert_eq!(&registry.prefixed_tool_name(server, tool), name);
            }
        }
    }

    #[test]
    fn ascii_naming_and_long_name_clamping_remain_compatible() {
        let mut registry = McpToolNameRegistry::new();
        assert_eq!(
            registry.prefixed_tool_name("my-api", "list-items.v2"),
            "mcp__my_api__list_items_v2"
        );
        let long = registry.prefixed_tool_name("server", &"x".repeat(100));
        assert_eq!(long.len(), MCP_TOOL_NAME_MAX_LENGTH);
        assert_eq!(
            long,
            clamp_tool_name(&format!("mcp__server__{}", "x".repeat(100)))
        );
        assert_eq!(registry.names_for_user_rules(&long), [long]);
    }

    #[test]
    fn digest_suffix_keeps_whole_short_names_instead_of_dropping_the_last_char() {
        let digest_suffix = |hash_input: &str| {
            format!(
                "_{}",
                &hex::encode(Sha256::digest(hash_input.as_bytes()))[..MCP_TOOL_NAME_HASH_LENGTH]
            )
        };
        // "mcp__" + "____" + "__" + "search" fits under the digest prefix budget whole: the name
        // must survive as "mcp______search_<hash>", never clip to "mcp______searc_<hash>".
        let mut registry = McpToolNameRegistry::new();
        let search = registry.prefixed_tool_name("天气", "search");
        assert_eq!(
            search,
            format!("mcp______search{}", digest_suffix("天气\0search"))
        );
        assert!(!search.starts_with("mcp______searc_"));
        assert_eq!(
            registry.names_for_user_rules(&search),
            [search.clone(), "mcp______search".to_owned()]
        );

        let mut registry = McpToolNameRegistry::new();
        let deleted = registry.prefixed_tool_name("crm", "café_delete");
        assert_eq!(
            deleted,
            format!("mcp__crm__caf__delete{}", digest_suffix("crm\0café_delete"))
        );
        assert!(registry.rule_matches(&deleted, &McpToolRule::new("mcp__crm__caf__delete")));
    }

    #[test]
    fn digest_truncation_never_splits_a_trailing_multibyte_character() {
        // Byte 55 of this name lands inside the two-byte é, so the boundary must stop at its
        // start instead of slicing a continuation byte.
        let full = format!("mcp__server__{}é{}", "x".repeat(41), "y".repeat(30));
        assert_eq!(full.len(), 13 + 41 + 2 + 30);
        let clamped = clamp_with_digest(&full, &full);
        assert_eq!(clamped.len(), MCP_TOOL_NAME_MAX_LENGTH - 1);
        assert!(
            clamped.starts_with(&format!("mcp__server__{}", "x".repeat(41))),
            "unexpected prefix {clamped}"
        );
        assert!(!clamped.contains('y'));
        assert_eq!(floor_char_boundary(&full, 55), 13 + 41);
        assert_eq!(floor_char_boundary(&full, full.len()), full.len());
        assert_eq!(floor_char_boundary(&full, 0), 0);
        assert_eq!(floor_char_boundary("é", 1), 0);
    }

    #[test]
    fn old_unicode_names_still_match_literal_wildcard_and_long_rules() {
        let mut registry = McpToolNameRegistry::new();
        let renamed = registry.prefixed_tool_name("crm", "café_delete");
        assert!(registry.rule_matches(&renamed, &McpToolRule::new("mcp__crm__caf__delete")));
        assert!(registry.rule_matches(&renamed, &McpToolRule::new("mcp__crm__.*_delete")));
        assert!(
            !registry.rule_matches("mcp__crm__other", &McpToolRule::new("mcp__crm__.*_delete"))
        );
        assert_ne!(registry.prefixed_tool_name("crm", "other"), renamed);

        let long_raw = format!("é{}", "x".repeat(80));
        let renamed = registry.prefixed_tool_name("crm", &long_raw);
        let aliases = registry.names_for_user_rules(&renamed);
        assert_eq!(aliases.len(), 2);
        assert!(registry.rule_matches(&renamed, &McpToolRule::new(&aliases[1])));
        assert!(McpToolRule::new("[invalid").matches("[invalid"));
        assert!(!McpToolRule::new("[invalid").matches("x"));
    }

    #[test]
    fn cached_utilities_rederive_live_names_and_drop_unknown_handlers() {
        let utilities = [
            "list_resources",
            "read_resource",
            "list_prompts",
            "get_prompt",
            "list_event_types",
            "subscribe_event",
            "unsubscribe_event",
        ];
        let cached = utilities
            .iter()
            .map(|key| CachedUtilityTool {
                handler_key: (*key).to_owned(),
                schema: json!({"name": format!("mcp______{key}"), "description": "cached"}),
            })
            .chain(std::iter::once(CachedUtilityTool {
                handler_key: "unknown".to_owned(),
                schema: json!({"name": "stale"}),
            }))
            .collect::<Vec<_>>();
        let mut live_registry = McpToolNameRegistry::new();
        let live = utilities
            .iter()
            .map(|key| live_registry.prefixed_tool_name("天气", key))
            .collect::<BTreeSet<_>>();
        let mut cached_registry = McpToolNameRegistry::new();
        let derived = cached_registry.utility_tools_from_cache("天气", &cached);
        assert_eq!(derived.len(), utilities.len());
        let cached_names = derived
            .iter()
            .map(|entry| entry.schema["name"].as_str().unwrap().to_owned())
            .collect::<BTreeSet<_>>();
        assert_eq!(cached_names, live);
        assert!(
            derived
                .iter()
                .all(|entry| entry.schema["description"] == "cached")
        );
    }

    #[test]
    fn application_opening_blocks_every_struck_tool_but_not_a_recovery_tool() {
        let mut breaker = McpCircuitBreaker::new(3, Duration::from_secs(30));
        breaker.record_outcome(
            "server",
            "alpha",
            McpCallOutcome::ApplicationError,
            Duration::ZERO,
        );
        breaker.record_recovered_retry(
            "server",
            "beta",
            McpCallOutcome::ApplicationError,
            Duration::ZERO,
        );
        breaker.record_outcome(
            "server",
            "alpha",
            McpCallOutcome::ApplicationError,
            Duration::ZERO,
        );
        for blocked in ["alpha", "beta"] {
            let block = breaker
                .check("server", blocked, Duration::from_secs(1))
                .unwrap();
            assert_eq!(block.failures, 3);
            assert_eq!(block.retry_after, Duration::from_secs(29));
            assert_eq!(
                block.scope,
                McpCircuitScope::ApplicationTools(BTreeSet::from([
                    "alpha".to_owned(),
                    "beta".to_owned()
                ]))
            );
        }
        assert!(
            breaker
                .check("server", "gamma", Duration::from_secs(1))
                .is_none()
        );
        breaker.record_outcome(
            "server",
            "gamma",
            McpCallOutcome::Success,
            Duration::from_secs(2),
        );
        assert!(
            breaker
                .check("server", "alpha", Duration::from_secs(2))
                .is_none()
        );
        assert!(
            breaker
                .check("server", "beta", Duration::from_secs(2))
                .is_none()
        );
    }

    #[test]
    fn transport_strike_blocks_whole_server_and_cooldown_expires() {
        let mut breaker = McpCircuitBreaker::new(2, Duration::from_secs(10));
        breaker.record_outcome(
            "server",
            "alpha",
            McpCallOutcome::ApplicationError,
            Duration::ZERO,
        );
        breaker.record_outcome(
            "server",
            "beta",
            McpCallOutcome::TransportError,
            Duration::ZERO,
        );
        for tool in ["alpha", "beta", "gamma"] {
            assert_eq!(
                breaker.check("server", tool, Duration::ZERO).unwrap().scope,
                McpCircuitScope::WholeServer
            );
        }
        assert!(
            breaker
                .check("server", "alpha", Duration::from_secs(10))
                .is_none()
        );
    }

    #[test]
    fn rekey_moves_application_tool_scoping_with_breaker_state() {
        let mut breaker = McpCircuitBreaker::new(1, Duration::from_secs(30));
        breaker.record_outcome(
            "unscoped",
            "alpha",
            McpCallOutcome::ApplicationError,
            Duration::ZERO,
        );
        assert!(breaker.rekey_unscoped("unscoped", "resolved"));
        assert!(!breaker.rekey_unscoped("missing", "resolved"));
        assert!(breaker.check("resolved", "alpha", Duration::ZERO).is_some());
        assert!(
            breaker
                .check("resolved", "sibling", Duration::ZERO)
                .is_none()
        );
        assert!(breaker.check("unscoped", "alpha", Duration::ZERO).is_none());
    }

    #[test]
    fn list_changed_storm_has_one_active_refresh_and_at_most_one_follow_up() {
        let mut coalescer = McpRefreshCoalescer::default();
        assert_eq!(coalescer.request(), McpRefreshSchedule::Start);
        for _ in 0..199 {
            assert_eq!(coalescer.request(), McpRefreshSchedule::Coalesced);
        }
        assert_eq!(coalescer.complete_pass(), McpRefreshCompletion::RunFollowUp);
        assert!(coalescer.is_active());
        assert_eq!(coalescer.complete_pass(), McpRefreshCompletion::Finish);
        assert!(!coalescer.is_active());
        assert_eq!(coalescer.request(), McpRefreshSchedule::Start);
        assert_eq!(coalescer.complete_pass(), McpRefreshCompletion::Finish);
    }

    #[test]
    fn unset_oauth_client_never_replaces_stored_sign_in() {
        let stored = OAuthClientConfig::from_pairs([
            ("client_id", "registered-client"),
            ("client_secret", "registered-secret"),
            ("redirect_port", "8765"),
        ]);
        let config = OAuthClientConfig::from_pairs([
            ("client_id", "${MISSING_CLIENT}"),
            ("client_secret", "also-ignored"),
            ("redirect_port", "8765"),
        ]);
        assert!(!configured_client_drops_sign_in(&stored, &config));
        let prepared = prepare_oauth_config(config);
        assert_eq!(
            prepared.ignored_variables,
            BTreeSet::from(["${MISSING_CLIENT}".to_owned()])
        );
        assert!(prepared.config.get("client_id").is_none());
        assert!(prepared.config.get("client_secret").is_none());
        assert!(prepared.config.pinned_loopback());
        assert!(!configured_client_drops_sign_in(&stored, &prepared.config));
        assert!(!format!("{:?}", prepared.config).contains("MISSING_CLIENT"));
        assert!(!format!("{stored:?}").contains("registered-secret"));

        let changed = OAuthClientConfig::from_pairs([
            ("client_id", "different-client"),
            ("client_secret", "registered-secret"),
        ]);
        assert!(configured_client_drops_sign_in(&stored, &changed));
        assert!(!configured_client_drops_sign_in(&stored, &stored));
    }

    #[test]
    fn successfully_rendered_reference_shaped_client_id_is_not_misclassified() {
        let mut rendered = OAuthClientConfig::default();
        rendered.insert_rendered("client_id", "${LITERAL_CLIENT_TEXT}", false);
        rendered.insert_rendered("client_secret", "secret", false);
        let prepared = prepare_oauth_config(rendered);
        assert!(prepared.ignored_variables.is_empty());
        assert_eq!(
            prepared.config.get("client_id"),
            Some("${LITERAL_CLIENT_TEXT}")
        );

        let mut missed = OAuthClientConfig::default();
        missed.insert_rendered("client_id", "${ACTUALLY_MISSING}", true);
        let prepared = prepare_oauth_config(missed);
        assert!(prepared.config.get("client_id").is_none());
    }

    #[test]
    fn any_nonempty_env_reference_shape_is_an_unset_client_ref() {
        // Upstream `_ENV_VAR_PATTERN` is `\$\{([^}]+)\}`: `${MY-CLIENT}` and `${A.B}` are unset
        // references even though they are not identifier-shaped, so the configured client is
        // dropped instead of being written over the stored sign-in.
        let config = OAuthClientConfig::from_pairs([
            ("client_id", "${MY-CLIENT}"),
            ("client_secret", "${A.B}"),
            ("redirect_port", "8765"),
        ]);
        let prepared = prepare_oauth_config(config);
        assert_eq!(
            prepared.ignored_variables,
            BTreeSet::from(["${A.B}".to_owned(), "${MY-CLIENT}".to_owned()])
        );
        assert!(prepared.config.get("client_id").is_none());
        assert!(prepared.config.get("client_secret").is_none());
        assert!(prepared.config.pinned_loopback());

        assert_eq!(
            extract_unset_refs("pre${123}mid${}post${NESTED{{X}}"),
            BTreeSet::from(["${123}".to_owned(), "${NESTED{{X}".to_owned()])
        );
        assert!(extract_unset_refs("plain-value").is_empty());
        assert!(extract_unset_refs("dangling ${").is_empty());
        assert_eq!(
            extract_unset_refs("pre${A} tail ${B"),
            BTreeSet::from(["${A}".to_owned()])
        );
        assert_eq!(env_ref_scan_text("pre${A} tail ${B"), "pre${A}");
        assert_eq!(env_ref_scan_text("plain-value"), "");
        assert_eq!(env_ref_scan_text("${A} tail"), "${A}");
    }

    fn failed_status(name: &str, error: &str) -> McpServerStatus {
        McpServerStatus {
            name: name.to_owned(),
            availability: McpAvailability::Failed,
            needs_auth: false,
            credentials_rejected: false,
            error: Some(error.to_owned()),
            restart_on_use: false,
        }
    }

    #[test]
    fn down_server_reason_strips_url_credentials_paths_queries_and_long_text() {
        let raw = concat!(
            "connect https://unit-user:unit-password@tools.example.invalid/private/path?",
            "access_token=unit-query-secret#fragment failed ",
            "while reading https://other.example.invalid/second-private-path"
        );
        let safe = model_safe_connect_error(raw);
        assert!(safe.contains("https://tools.example.invalid"));
        assert!(safe.contains("https://other.example.invalid"));
        for private in [
            "unit-user",
            "unit-password",
            "private",
            "unit-query-secret",
            "fragment",
        ] {
            assert!(!safe.contains(private), "leaked {private}: {safe}");
        }
        assert!(
            model_safe_connect_error(&"é".repeat(500)).chars().count() <= DOWN_REASON_MAX_CHARS
        );

        let status = failed_status("tools", raw);
        let rows = down_mcp_servers(std::slice::from_ref(&status), |_| true);
        assert_eq!(rows.len(), 1);
        assert!(!rows[0].reason.contains("unit-password"));
        assert!(!format!("{status:?}").contains("unit-query-secret"));
    }

    #[test]
    fn down_reporting_preserves_input_order_and_skips_restart_on_use() {
        let mut lazy = failed_status("lazy", "offline");
        lazy.restart_on_use = true;
        let ready = McpServerStatus::unavailable("ready", McpAvailability::Ready);
        let statuses = vec![
            failed_status("zeta", "offline"),
            lazy,
            ready,
            failed_status("alpha", "offline"),
            failed_status("hidden", "offline"),
        ];
        let selected = ["alpha", "zeta", "lazy", "ready"];
        let rows = down_mcp_servers(&statuses, |name| selected.contains(&name));
        assert_eq!(
            rows.iter().map(|row| row.name.as_str()).collect::<Vec<_>>(),
            ["zeta", "alpha"]
        );
    }

    #[test]
    fn hosted_app_only_match_does_not_hide_down_mcp_server() {
        let hosted = ToolSearchGroup {
            loaded: false,
            outcome: ToolSearchOutcome::Found,
            matches: vec![ToolSearchMatch::HostedApp],
        };
        assert!(search_should_report_down_servers(&[hosted]));
        let local = ToolSearchGroup {
            loaded: true,
            outcome: ToolSearchOutcome::Found,
            matches: vec![ToolSearchMatch::Local],
        };
        assert!(!search_should_report_down_servers(&[local]));
        let mixed = ToolSearchGroup {
            loaded: false,
            outcome: ToolSearchOutcome::Found,
            matches: vec![ToolSearchMatch::HostedApp, ToolSearchMatch::Local],
        };
        assert!(!search_should_report_down_servers(&[mixed]));
        let missed = ToolSearchGroup {
            loaded: false,
            outcome: ToolSearchOutcome::None,
            matches: Vec::new(),
        };
        assert!(search_should_report_down_servers(&[missed]));
    }

    #[test]
    fn byte_bounded_script_reader_preserves_text_and_rejects_overflow() {
        let directory = tempfile::tempdir().unwrap();
        let script = directory.path().join("job.sh");
        std::fs::write(&script, b"printf unit-test\n").unwrap();
        assert_eq!(
            read_script_for_scan(&script, 100),
            ScriptScan::Text(b"printf unit-test\n".to_vec())
        );
        assert_eq!(read_script_for_scan(&script, 2), ScriptScan::Unsafe("size"));
        assert_eq!(
            read_script_for_scan(directory.path(), 100),
            ScriptScan::Skip
        );
        assert_eq!(
            read_script_for_scan(&directory.path().join("missing"), 100),
            ScriptScan::Skip
        );
        let binary = directory.path().join("program.bin");
        std::fs::write(&binary, b"\x7fELFhidden").unwrap();
        assert_eq!(read_script_for_scan(&binary, 100), ScriptScan::Skip);
        for magic in [
            &b"\xfe\xed\xfa\xce"[..],
            b"\xfe\xed\xfa\xcf",
            b"\xce\xfa\xed\xfe",
            b"\xcf\xfa\xed\xfe",
            b"\xca\xfe\xba\xbe",
            b"MZ\x90\x00",
            b"!<arch>\n",
            b"\x1f\x8bcompressed",
            b"PK\x03\x04archived",
        ] {
            let path = directory.path().join("sniffed.bin");
            std::fs::write(&path, magic).unwrap();
            assert_eq!(
                read_script_for_scan(&path, 100),
                ScriptScan::Skip,
                "magic {magic:?} was not skipped"
            );
        }
        let shebang = directory.path().join("job2.sh");
        std::fs::write(&shebang, b"#!/bin/sh\nprintf past-a-nul\n").unwrap();
        assert_eq!(
            read_script_for_scan(&shebang, 100),
            ScriptScan::Text(b"#!/bin/sh\nprintf past-a-nul\n".to_vec())
        );
    }

    #[cfg(unix)]
    #[test]
    fn writer_less_fifo_fails_closed_promptly_instead_of_blocking_the_scan() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("pipe.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        // The candidate is opened O_NONBLOCK on Unix, so the scan must refuse the FIFO at once;
        // a blocking open here would hang until a writer appears and fail the recv timeout.
        let (sender, receiver) = std::sync::mpsc::channel();
        let scanned = fifo.clone();
        std::thread::spawn(move || {
            let _ignored = sender.send(read_script_for_scan(&scanned, 100));
        });
        let scan = receiver
            .recv_timeout(Duration::from_secs(10))
            .unwrap_or_else(|_| panic!("read_script_for_scan blocked on a writer-less FIFO"));
        assert_eq!(scan, ScriptScan::Unsafe("special"));
    }

    #[cfg(unix)]
    #[test]
    fn null_device_is_empty_but_other_devices_fail_closed() {
        assert_eq!(
            read_script_for_scan(Path::new("/dev/null"), 100),
            ScriptScan::Skip
        );
        if Path::new("/dev/zero").exists() {
            assert_eq!(
                read_script_for_scan(Path::new("/dev/zero"), 100),
                ScriptScan::Unsafe("special")
            );
        }
        assert_ne!(
            script_visit_key(Path::new("/dev/stdin"), Path::new("/dev/null")),
            script_visit_key(Path::new("/dev/null"), Path::new("/dev/null"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn stdin_script_is_a_pipe_not_the_null_device_even_after_a_null_check() {
        const CHILD: &str = "HERMES_TEST_STDIN_SCRIPT_READER";
        if std::env::var_os(CHILD).is_some() {
            assert_eq!(
                read_script_for_scan(Path::new("/dev/null"), 100),
                ScriptScan::Skip
            );
            assert_eq!(
                read_script_for_scan(Path::new("/dev/stdin"), 100),
                ScriptScan::Unsafe("special")
            );
            return;
        }
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .arg("stdin_script_is_a_pipe_not_the_null_device_even_after_a_null_check")
            .env(CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_script_reader(&mut command);
        let mut child = command.spawn().unwrap();
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write as _;
            stdin.write_all(b"printf child-script\n").unwrap();
        }
        assert!(child.wait().unwrap().success());
    }

    #[test]
    fn kernel_cells_get_eof_and_script_readers_get_a_pipe() {
        const CELL_CHILD: &str = "HERMES_TEST_KERNEL_CELL_STDIN_CHILD";
        const READER_CHILD: &str = "HERMES_TEST_SCRIPT_READER_STDIN_CHILD";
        const SCRIPT: &[u8] = b"printf child-script\n";
        let test_name = "kernel_cells_get_eof_and_script_readers_get_a_pipe";
        if std::env::var_os(CELL_CHILD).is_some() {
            // A kernel-cell child must see an immediate EOF, never a held-open pipe.
            use std::io::Read as _;
            let mut byte = [0_u8; 1];
            assert_eq!(
                std::io::stdin().lock().read(&mut byte).unwrap(),
                0,
                "kernel-cell stdin carried a byte instead of EOF"
            );
            return;
        }
        if std::env::var_os(READER_CHILD).is_some() {
            // A script-reader child must receive the parent's bytes through a live pipe.
            use std::io::Read as _;
            let mut text = String::new();
            std::io::stdin().lock().read_to_string(&mut text).unwrap();
            assert_eq!(text.as_bytes(), SCRIPT);
            return;
        }

        let exe = std::env::current_exe().unwrap();
        let mut cell = Command::new(&exe);
        cell.arg(test_name)
            .env(CELL_CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_session_kernel_cell(&mut cell);
        let mut child = cell.spawn().unwrap();
        let started = std::time::Instant::now();
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "kernel-cell child failed: {status}");
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "kernel-cell child blocked on stdin instead of reading EOF"
            );
            std::thread::sleep(Duration::from_millis(20));
        }

        let mut reader = Command::new(&exe);
        reader
            .arg(test_name)
            .env(READER_CHILD, "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        configure_script_reader(&mut reader);
        let mut child = reader.spawn().unwrap();
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write as _;
            stdin.write_all(SCRIPT).unwrap();
        }
        assert!(child.wait().unwrap().success());
    }

    #[test]
    fn electron_node_mode_is_removed_case_insensitively_from_child_environments() {
        let environment = BTreeMap::from([
            (OsString::from("ELECTRON_RUN_AS_NODE"), OsString::from("1")),
            (OsString::from("electron_run_as_node"), OsString::from("0")),
            (OsString::from("SAFE_VALUE"), OsString::from("kept")),
        ]);
        let sanitized = sanitize_spawn_environment(&environment);
        assert_eq!(sanitized.len(), 1);
        assert_eq!(
            sanitized.get(OsStr::new("SAFE_VALUE")),
            Some(&OsString::from("kept"))
        );
        assert_eq!(environment.len(), 3);

        let mut command = Command::new("unit-child");
        apply_sanitized_spawn_environment(&mut command, &environment);
        assert!(command.get_envs().all(|(name, _)| {
            !name
                .to_string_lossy()
                .eq_ignore_ascii_case("ELECTRON_RUN_AS_NODE")
        }));
    }

    #[test]
    fn local_pattern_kill_command_is_off_wrapper_argv_and_fails_if_env_was_lost() {
        let command = "pkill -f 'sleep 9'; printf after-kill";
        let launch = local_shell_launch(command, false, false);
        if cfg!(windows) {
            assert_eq!(launch.strategy, LocalShellStrategy::Arguments);
        } else {
            assert_eq!(launch.strategy, LocalShellStrategy::Environment);
            assert!(
                !launch
                    .argv
                    .iter()
                    .any(|part| part.to_string_lossy().contains("pkill"))
            );
            assert_eq!(
                launch.environment.get(OsStr::new(COMMAND_ENV_VAR)),
                Some(&OsString::from(command))
            );
            let wrapper = launch.argv.last().unwrap().to_string_lossy();
            assert!(wrapper.contains("unset HERMES_RUN_COMMAND"));
            assert!(wrapper.contains(":?was cleared"));
            assert!(!format!("{launch:?}").contains("after-kill"));
        }

        let wrapped = local_shell_launch(command, true, true);
        assert_eq!(wrapped.strategy, LocalShellStrategy::Arguments);
        assert!(wrapped.argv.iter().any(|part| part == command));
    }

    #[test]
    fn docker_command_survives_cleared_client_env_without_exposing_other_values() {
        let secret = "synthetic-docker-secret";
        let environment = BTreeMap::from([
            (OsString::from("SERVICE_TOKEN"), OsString::from(secret)),
            (OsString::from("ELECTRON_RUN_AS_NODE"), OsString::from("1")),
        ]);
        let command = "printf wrapped-command";
        let launch = docker_exec_launch("unit-container", command, false, &environment);
        let container = launch
            .argv
            .iter()
            .position(|part| part == "unit-container")
            .unwrap();
        let command_assignment = format!("{COMMAND_ENV_VAR}={command}");
        assert_eq!(
            launch.argv.get(container - 1),
            Some(&OsString::from(&command_assignment))
        );
        assert!(
            !launch.argv[container..]
                .iter()
                .any(|part| part.to_string_lossy().contains("wrapped-command"))
        );
        assert!(
            launch.argv[..container]
                .iter()
                .any(|part| part == "SERVICE_TOKEN")
        );
        assert!(
            !launch.argv[..container]
                .iter()
                .any(|part| part.to_string_lossy().contains(secret))
        );
        assert!(
            !launch.argv[..container]
                .iter()
                .any(|part| part == "ELECTRON_RUN_AS_NODE")
        );
        assert_eq!(
            launch.environment.get(OsStr::new("SERVICE_TOKEN")),
            Some(&OsString::from(secret))
        );
        assert!(!format!("{launch:?}").contains(secret));
        assert!(!format!("{launch:?}").contains("wrapped-command"));
    }
}
