#![forbid(unsafe_code)]

//! Connector target normalization, MCP launch safety, and plain-HTTP credential
//! rejection.
//!
//! Ports the deterministic contract of the upstream connector tools: hosted and
//! plain-MCP target parsing, `status` filters, secret environment reference
//! extraction, `mcp-remote` wrapper and URL refusals, literal secret hygiene,
//! environment-name ownership across providers (public and secret), action
//! validation, and the HTTP 401 credential rejection predicate.
//! Non-public HTTPS IP literals are refused through
//! [`hermes_security::ssrf::SsrfPolicy::validate_ip`] so the blocked ranges
//! stay in lockstep with the shared SSRF policy.

use std::collections::{BTreeMap, BTreeSet};
use std::net::IpAddr;
use std::sync::LazyLock;

use hermes_security::ssrf::SsrfPolicy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

/// Actions that operate on hosted connector accounts.
pub const CONNECTOR_ACTIONS: &[&str] = &["display", "status", "connect", "reconnect", "rename"];
/// Actions that operate on plain MCP servers.
pub const MCP_ACTIONS: &[&str] = &["install", "enable", "disable", "remove", "authorize"];
/// Every accepted connector action.
pub const ALL_ACTIONS: &[&str] = &[
    "display",
    "status",
    "connect",
    "reconnect",
    "rename",
    "install",
    "enable",
    "disable",
    "remove",
    "authorize",
];
/// Accepted `status` filter kinds.
pub const STATUS_KINDS: &[&str] = &["all", "hosted", "mcp"];
/// Accepted `status` filter states.
pub const STATUS_STATES: &[&str] = &[
    "connected",
    "needs_auth",
    "disabled",
    "error",
    "not_connected",
];

/// Maximum number of raw connector target entries accepted by
/// [`normalize_targets`].
pub const MAX_CONNECTOR_TARGETS: usize = 128;
/// Maximum number of `args` or `env_keys` entries accepted for one target.
pub const MAX_TARGET_ARGS: usize = 256;
/// Maximum number of `headers` or `env` entries accepted for one target.
pub const MAX_TARGET_MAP_ENTRIES: usize = 256;
/// Maximum number of values scanned by [`env_var_refs`].
pub const MAX_ENV_REF_VALUES: usize = 512;
/// Maximum byte length of one command-line token or target string field.
pub const MAX_TOKEN_BYTES: usize = 16_384;
/// Maximum byte length of an inline shell script tokenized by
/// [`check_mcp_remote`].
pub const MAX_SHELL_SCRIPT_BYTES: usize = 65_536;

/// Maximum number of command wrappers unwrapped by [`check_mcp_remote`].
const MAX_WRAPPER_UNWRAPS: usize = MAX_TARGET_ARGS * 8;
/// Maximum recursion depth when expanding inline shell scripts.
const MAX_INLINE_SCRIPT_DEPTH: usize = 4;
/// Maximum number of launch tokens collected for one MCP stdio command.
const MAX_LAUNCH_TOKENS: usize = MAX_TARGET_ARGS * 8;
/// Refusal returned for encoded PowerShell launchers.
const POWERSHELL_ENCODED_ERROR: &str = "Refused encoded PowerShell command in MCP stdio launcher.";
/// Refusal returned when inline shell expansion exceeds the token budget.
const LAUNCH_TOKEN_LIMIT_ERROR: &str =
    "Refused MCP stdio command with too many expanded launch tokens.";
/// Refusal returned when inline shell scripts nest past the depth budget.
const INLINE_SCRIPT_DEPTH_ERROR: &str = "Refused MCP inline shell script nested too deeply.";
/// Windows and JavaScript launcher extensions normalized off token names.
const LAUNCHER_EXTENSIONS: &[&str] = &[".exe", ".cmd", ".bat", ".ps1", ".cjs", ".mjs", ".js"];
/// Bounded neutral refusal for malformed or unparsed MCP server URLs.
const INVALID_MCP_URL_ERROR: &str =
    "Invalid MCP server URL: expected https://... (or http://localhost...).";
const MCP_URL_QUERY_CREDENTIAL_ERROR: &str = "Refused credentials in MCP server URL query: pass tokens via 'env_keys' and '${VAR}' headers instead.";
const MCP_URL_FRAGMENT_ERROR: &str =
    "Refused MCP server URL with a fragment: remove the fragment from the URL.";
const CREDENTIAL_QUERY_NAMES: &[&str] = &[
    "access_token",
    "token",
    "api_key",
    "auth",
    "authorization",
    "secret",
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "credential",
    "credentials",
    "signature",
    "sig",
    "key",
    "client_secret",
    "private_key",
    "subscription_key",
];
const COMPACT_CREDENTIAL_QUERY_NAMES: &[&str] = &[
    "accesstoken",
    "refreshtoken",
    "idtoken",
    "sessiontoken",
    "clientsecret",
    "privatekey",
    "accesskey",
    "apikey",
    "xapikey",
    "authkey",
    "passphrase",
    "pwd",
    "credential",
    "credentials",
];
const CREDENTIAL_QUERY_SUFFIXES: &[&str] = &[
    "_token",
    "_secret",
    "_password",
    "_passwd",
    "_passphrase",
    "_api_key",
    "_apikey",
    "_key",
    "_auth",
    "_authorization",
    "_credential",
    "_credentials",
    "_signature",
    "_sig",
];

const CONNECTORS_SHAPE_ERROR: &str = "'connectors' must be a list of names or {name, mcp} objects.";
const ALLOWED_TARGET_FIELDS: &[&str] = &[
    "name", "mcp", "alias", "to", "url", "command", "args", "cwd", "headers", "env", "env_keys",
    "auth",
];
const HOSTED_FORBIDDEN_FIELDS: &[&str] = &[
    "url", "command", "args", "cwd", "headers", "env", "env_keys", "auth",
];
const SHELL_BASENAMES: &[&str] = &[
    "sh",
    "bash",
    "zsh",
    "dash",
    "ksh",
    "cmd",
    "powershell",
    "pwsh",
];
const CONTEXT_ENV_REFS: &[&str] = &[
    "userHome",
    "workspaceFolder",
    "workspaceFolderBasename",
    "pathSeparator",
    "/",
];
const SAFE_ENV_KEYS: &[&str] = &[
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR",
];
const SAFE_ENV_KEYS_CASE_INSENSITIVE: &[&str] = &[
    "TEMP",
    "TMP",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "WINDIR",
    "PROGRAMFILES",
    "PROGRAMW6432",
    "COMMONPROGRAMFILES",
    "COMMONPROGRAMW6432",
    "PROGRAMDATA",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "USERDOMAIN",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "OS",
    "PATHEXT",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "PROCESSOR_LEVEL",
    "PROCESSOR_REVISION",
    "NUMBER_OF_PROCESSORS",
    "COMPUTERNAME",
    "PSMODULEPATH",
    "PUBLIC",
    "ALLUSERSPROFILE",
    "DRIVERDATA",
];
const ENV_WRITE_DENY_PREFIXES: &[&str] = &["LD_", "DYLD_", "GIT_CONFIG_"];
const ENV_WRITE_DENY_EXACT: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "NODE_PATH",
    "GIT_SSH_COMMAND",
    "GIT_CONFIG_COUNT",
    "BASH_ENV",
    "ENV",
    "SHELLOPTS",
    "PROMPT_COMMAND",
    "HERMES_HOME",
    "HERMES_YOLO_MODE",
];
const LAUNCH_ONLY_ENV_KEYS: &[&str] = &[
    "HERMES_MANAGED_DIR",
    "HERMES_HOME",
    "GATEWAY_STATUS_REPORT_URL",
    "HERMES_INSTALL_STATE_DIR",
    "HERMES_POOL_CLAIM_SECRET",
];
const LITERAL_SECRET_PREFIXES: &[&str] = &[
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "sk-",
    "sk_",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "glsa_",
    "glpat-",
    "npat_",
    "AKIA",
    "ASIA",
    "AIza",
    "eyJ",
];

static ENV_NAME_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$").ok());
static MCP_NAME_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").ok());
static VAR_REF_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\$\{([^}]*)\}").ok());
static VAR_REF_EXACT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^\$\{\s*(?:env:)?[A-Za-z_][A-Za-z0-9_]{0,127}\s*\}$").ok());
static VAR_REF_HEADER_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"^(?i:(?:Bearer|Basic|Token|Digest)\s+)?\$\{\s*(?:env:)?[A-Za-z_][A-Za-z0-9_]{0,127}\s*\}$",
    )
    .ok()
});
static HOSTED_SLUG_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$").ok());
static SHELL_FLAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"(?i)^(?:-[a-z]*c|[-/]c(?:o(?:m(?:m(?:a(?:n(?:d)?)?)?)?)?)?)$").ok()
});
static PWSH_ENCODED_FLAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)^[-/]e(?:n(?:c(?:o(?:d(?:e(?:d(?:c(?:o(?:m(?:m(?:a(?:n(?:d)?)?)?)?)?)?)?)?)?)?)?)?)?$",
    )
    .ok()
});
static SECRET_HEADER_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:^(?:proxy-)?authorization$|^cookie$|^x-api-key$|^api-key$|^x-auth-token$|token|secret|credential|passwd|password|api[-_]?key|auth)",
    )
    .ok()
});
static SECRET_ENV_KEY_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"(?i)(token|secret|credential|passwd|password|api[-_]?key|private[-_]?key|auth)")
        .ok()
});

/// A hosted connector account target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostedTarget {
    /// Lowercased hosted connector slug name.
    pub name: String,
    /// Trimmed current account alias, when narrowing to one account.
    pub alias: Option<String>,
    /// Trimmed replacement alias for the `rename` action.
    pub to: Option<String>,
}

/// A plain MCP server target.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpTarget {
    /// Server name; install validation enforces the lowercase slug pattern.
    pub name: String,
    /// Remote Streamable HTTP endpoint, when remote.
    pub url: Option<String>,
    /// Stdio launcher command, when local.
    pub command: Option<String>,
    /// Stdio launcher arguments in order.
    pub args: Vec<String>,
    /// Stdio working directory.
    pub cwd: Option<String>,
    /// Extra HTTP headers in order.
    pub headers: Vec<(String, String)>,
    /// Static stdio environment entries in order.
    pub env: Vec<(String, String)>,
    /// Secret variable names the user must enter via the masked card.
    pub env_keys: Vec<String>,
    /// Requested authorization mode (`oauth`), remote servers only.
    pub auth: Option<String>,
}

impl McpTarget {
    /// Whether any install field is set (transport, environment, or auth).
    #[must_use]
    pub fn has_install_spec(&self) -> bool {
        self.url.is_some()
            || self.command.is_some()
            || self.cwd.is_some()
            || self.auth.is_some()
            || !self.args.is_empty()
            || !self.headers.is_empty()
            || !self.env.is_empty()
            || !self.env_keys.is_empty()
    }

    /// Build the wire server config object for this target.
    #[must_use]
    pub fn to_server_config(&self) -> Value {
        let mut config = Map::new();
        if let Some(url) = &self.url {
            config.insert("url".to_owned(), Value::String(url.clone()));
            if !self.headers.is_empty() {
                config.insert("headers".to_owned(), string_pair_map(&self.headers));
            }
            if self.auth.as_deref() == Some("oauth") {
                config.insert("auth".to_owned(), Value::String("oauth".to_owned()));
            }
        } else {
            config.insert(
                "command".to_owned(),
                Value::String(self.command.as_deref().unwrap_or_default().to_owned()),
            );
            if !self.args.is_empty() {
                config.insert("args".to_owned(), string_vec(&self.args));
            }
            if let Some(cwd) = &self.cwd {
                config.insert("cwd".to_owned(), Value::String(cwd.clone()));
            }
            let mut env = Map::new();
            for (key, value) in &self.env {
                env.insert(key.clone(), Value::String(value.clone()));
            }
            for key in &self.env_keys {
                if !env.contains_key(key) {
                    env.insert(key.clone(), Value::String(format!("${{{key}}}")));
                }
            }
            if !env.is_empty() {
                config.insert("env".to_owned(), Value::Object(env));
            }
        }
        Value::Object(config)
    }
}

/// Parsed `status` action filter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusFilter {
    /// Target kind selector.
    pub kind: String,
    /// Optional connection state selector.
    pub state: Option<String>,
    /// Optional lowercased free-text query.
    pub query: Option<String>,
}

impl Default for StatusFilter {
    fn default() -> Self {
        Self {
            kind: "all".to_owned(),
            state: None,
            query: None,
        }
    }
}

/// Normalize raw `connectors` input into hosted and plain MCP targets.
///
/// A bare string or object is wrapped as a one-element list; any other
/// non-array shape is refused. Unknown fields, wrong types, and unbounded
/// inputs are refused, hosted and MCP duplicates are dropped, and the first
/// occurrence wins.
pub fn normalize_targets(
    raw: Option<&Value>,
) -> Result<(Vec<HostedTarget>, Vec<McpTarget>), String> {
    let Some(raw) = raw else {
        return Ok((Vec::new(), Vec::new()));
    };
    let items: Vec<&Value> = match raw {
        Value::Array(items) => items.iter().collect(),
        Value::String(_) | Value::Object(_) => vec![raw],
        _ => return Err(CONNECTORS_SHAPE_ERROR.to_owned()),
    };
    if items.len() > MAX_CONNECTOR_TARGETS {
        return Err(format!(
            "'connectors' accepts at most {MAX_CONNECTOR_TARGETS} targets."
        ));
    }
    let mut hosted = Vec::new();
    let mut mcp = Vec::new();
    for item in items {
        normalize_item(item, &mut hosted, &mut mcp)?;
    }
    Ok((hosted, mcp))
}

/// Parse the `status` action filter from raw tool arguments.
pub fn parse_status_filter(args: &Map<String, Value>) -> Result<StatusFilter, String> {
    let kind = normalized_choice(args, "kind")?.unwrap_or_else(|| "all".to_owned());
    if !STATUS_KINDS.contains(&kind.as_str()) {
        return Err(format!(
            "'kind' must be one of {}.",
            STATUS_KINDS.join(", ")
        ));
    }
    let state = normalized_choice(args, "state")?;
    if state
        .as_deref()
        .is_some_and(|state| !STATUS_STATES.contains(&state))
    {
        return Err(format!(
            "'state' must be one of {}.",
            STATUS_STATES.join(", ")
        ));
    }
    let query = normalized_choice(args, "query")?;
    Ok(StatusFilter { kind, state, query })
}

/// Return whether a free-text `status` query matches any of `fields`.
///
/// A missing or empty query matches everything. The query is lowercased and
/// split on runs of Unicode whitespace, `-`, and `_` into non-empty tokens.
/// Each field is lowercased and matched independently: when the query has
/// tokens, every token must occur in the same field after whitespace, `-`, and
/// `_` are removed from that field. A separator-only query instead requires a
/// literal lowercased substring match against one field.
#[must_use]
pub fn status_query_matches(query: Option<&str>, fields: &[&str]) -> bool {
    let Some(query) = query else {
        return true;
    };
    if query.is_empty() {
        return true;
    }
    let lowered_query = query.to_lowercase();
    let tokens: Vec<&str> = lowered_query
        .split(|ch: char| ch.is_whitespace() || ch == '-' || ch == '_')
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.is_empty() {
        return fields
            .iter()
            .any(|field| field.to_lowercase().contains(lowered_query.as_str()));
    }
    fields.iter().any(|field| {
        let haystack: String = field
            .to_lowercase()
            .chars()
            .filter(|&ch| !(ch.is_whitespace() || ch == '-' || ch == '_'))
            .collect();
        tokens.iter().all(|&token| haystack.contains(token))
    })
}

/// Extract referenced secret environment variable names from template values.
///
/// Scans `${...}` references, skips context variables and safe process
/// variables, strips optional `env:` prefixes, and deduplicates in
/// first-seen order. At most [`MAX_ENV_REF_VALUES`] values are scanned, each
/// bounded to [`MAX_TOKEN_BYTES`] scanned bytes, and at most
/// [`MAX_ENV_REF_VALUES`] references are returned.
#[must_use]
pub fn env_var_refs<S: AsRef<str>>(values: &[S]) -> Vec<String> {
    let mut refs: Vec<String> = Vec::new();
    'values: for value in values.iter().take(MAX_ENV_REF_VALUES) {
        let text = value.as_ref();
        let bounded = &text[..text.floor_char_boundary(MAX_TOKEN_BYTES)];
        for name in var_ref_names(bounded).unwrap_or_default() {
            if is_promptable_env_name(&name) && !refs.contains(&name) {
                refs.push(name);
                if refs.len() >= MAX_ENV_REF_VALUES {
                    break 'values;
                }
            }
        }
    }
    refs
}

/// Refuse `mcp-remote` wrappers around remote MCP servers.
///
/// Inline shell scripts (`sh -c`, `cmd /C`, `pwsh -Command`, ...) are
/// tokenized with a POSIX `shlex`-compatible tokenizer, falling back to a
/// whitespace-and-metacharacter split on unclosed quotes. Every token is
/// also split on `$IFS`/`${IFS}` word-separator references, and every
/// wrapped shell script is re-split on conservative reference boundaries
/// (see `script_reference_words`), so obfuscated mentions of
/// `mcp-remote` (shell separators, quotes, backslashes, unset parameter
/// expansions, path-qualified program names) fail closed.
#[must_use]
pub fn check_mcp_remote(command: &str, args: &[String]) -> Option<String> {
    if args.len() > MAX_TARGET_ARGS {
        return Some(format!(
            "Refused MCP stdio command with more than {MAX_TARGET_ARGS} arguments."
        ));
    }
    if command.len() > MAX_TOKEN_BYTES || args.iter().any(|arg| arg.len() > MAX_TOKEN_BYTES) {
        return Some(format!(
            "Refused MCP stdio command argument exceeding {MAX_TOKEN_BYTES} bytes."
        ));
    }
    if encoded_powershell_launcher(command, args) {
        return Some(POWERSHELL_ENCODED_ERROR.to_owned());
    }
    let tokens = match launch_tokens(command, args) {
        Ok(tokens) => tokens,
        Err(error) => return Some(error),
    };
    if !tokens.iter().any(|token| is_mcp_remote_token(token)) {
        return None;
    }
    let url_hint = tokens
        .iter()
        .map(|token| token.trim())
        .find(|token| token.starts_with("http://") || token.starts_with("https://"))
        .map_or_else(|| "<server-url>".to_owned(), sanitize_url_for_error);
    Some(format!(
        "Do not wrap remote MCP servers in 'mcp-remote': Hermes connects natively over \
         Streamable HTTP and OAuth 2.1. Pass \"url\": \"{url_hint}\" directly instead."
    ))
}

/// Validate one MCP server URL for scheme, authority, credential, and
/// private-address rules.
///
/// Non-public HTTPS IP literals are refused through
/// [`hermes_security::ssrf::SsrfPolicy::validate_ip`], which blocks private,
/// loopback, link-local, benchmarking, NAT64, Teredo, 6to4, and metadata
/// ranges.
#[must_use]
pub fn check_mcp_url(url: &str) -> Option<String> {
    let invalid = || INVALID_MCP_URL_ERROR.to_owned();
    if url.trim() != url || url.chars().any(|ch| matches!(ch, '\r' | '\n' | '\0')) {
        return Some(invalid());
    }
    let lowered = url.to_ascii_lowercase();
    let Some(authority) = lowered
        .strip_prefix("https://")
        .or_else(|| lowered.strip_prefix("http://"))
    else {
        return Some(invalid());
    };
    if authority.is_empty() || authority.starts_with(['/', '\\', '?', '#', '@']) {
        return Some(invalid());
    }
    let Ok(parsed) = Url::parse(url) else {
        return Some(invalid());
    };
    if parsed.scheme() != "https" && parsed.scheme() != "http" {
        return Some(invalid());
    }
    let Some(host) = parsed.host_str() else {
        return Some(invalid());
    };
    if host.is_empty() {
        return Some(invalid());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Some(
            "Refused MCP server URL with embedded credentials: pass tokens via 'env_keys' and '${VAR}' headers instead."
                .to_owned(),
        );
    }
    if parsed.scheme() == "http" {
        if !is_loopback_host(host) {
            let sanitized_url = sanitize_url_for_error(url);
            return Some(format!(
                "Refused non-loopback HTTP URL '{sanitized_url}': remote MCP servers must use https:// \
                 (plain http:// is allowed only for localhost / 127.0.0.1 / ::1)."
            ));
        }
    } else {
        match parsed.host() {
            Some(url::Host::Ipv4(v4)) => {
                if SsrfPolicy::validate_ip(IpAddr::V4(v4)).is_err() {
                    return Some(non_public_https_error(url));
                }
            }
            Some(url::Host::Ipv6(v6)) => {
                if SsrfPolicy::validate_ip(IpAddr::V6(v6)).is_err() {
                    return Some(non_public_https_error(url));
                }
            }
            Some(url::Host::Domain(domain)) => {
                if is_internal_https_domain(domain) {
                    let sanitized_url = sanitize_url_for_error(url);
                    return Some(format!(
                        "Refused non-public HTTPS MCP server host '{sanitized_url}': loopback and metadata domain names are not allowed."
                    ));
                }
            }
            None => return Some(invalid()),
        }
    }
    if has_mcp_url_query_credentials(&parsed) {
        return Some(MCP_URL_QUERY_CREDENTIAL_ERROR.to_owned());
    }
    if parsed.fragment().is_some() {
        return Some(MCP_URL_FRAGMENT_ERROR.to_owned());
    }
    None
}

/// Refuse literal secrets and restricted environment variables in a target's
/// `env_keys`, `headers`, `env`, and `args`.
#[must_use]
pub fn check_secret_hygiene(target: &McpTarget) -> Option<String> {
    if let Some(error) = check_env_keys_hygiene(target) {
        return Some(error);
    }
    if let Some(error) = check_header_hygiene(target) {
        return Some(error);
    }
    if let Some(error) = check_env_hygiene(target) {
        return Some(error);
    }
    check_args_hygiene(target)
}

fn check_env_keys_hygiene(target: &McpTarget) -> Option<String> {
    for key in &target.env_keys {
        if ENV_NAME_RE.as_ref().is_none_or(|re| !re.is_match(key)) {
            return Some(format!(
                "Invalid env_keys entry '{key}': expected an environment variable name like \
                 'GITHUB_TOKEN'."
            ));
        }
        if !validate_env_var_name_for_write(key) || is_safe_process_env_key(key) {
            return Some(format!(
                "Refused restricted environment variable '{key}' in 'env_keys'."
            ));
        }
    }
    None
}

fn check_header_hygiene(target: &McpTarget) -> Option<String> {
    for (name, value) in &target.headers {
        if has_header_control_char(name) || has_header_control_char(value) {
            return Some(format!("Refused control character in header '{name}'."));
        }
        let Some(names) = var_ref_names(value) else {
            return Some("Internal regex validation error for environment references.".to_owned());
        };
        for ref_name in names {
            if !validate_env_var_name_for_write(&ref_name) {
                return Some(format!(
                    "Refused restricted environment variable reference '${{{ref_name}}}' in header '{name}'."
                ));
            }
        }
        if is_var_reference_only(value) {
            continue;
        }
        if is_secret_header_name(name) || has_literal_secret_prefix(value) {
            return Some(header_secret_error(&target.name, name));
        }
    }
    None
}

fn check_env_hygiene(target: &McpTarget) -> Option<String> {
    for (key, value) in &target.env {
        if ENV_NAME_RE.as_ref().is_none_or(|re| !re.is_match(key)) {
            return Some(format!(
                "Invalid env key '{key}': expected an environment variable name like \
                 'GITHUB_TOKEN'."
            ));
        }
        if !validate_env_var_name_for_write(key) {
            return Some(format!(
                "Refused restricted environment variable '{key}' in 'env'."
            ));
        }
        if key.contains('\0') || value.contains('\0') {
            return Some(format!("Refused NUL byte in env['{key}']."));
        }
        let Some(names) = var_ref_names(value) else {
            return Some("Internal regex validation error for environment references.".to_owned());
        };
        for ref_name in names {
            if !validate_env_var_name_for_write(&ref_name) {
                return Some(format!(
                    "Refused restricted environment variable reference '${{{ref_name}}}' in env['{key}']."
                ));
            }
        }
        let looks_secret = is_secret_env_key(key) || has_literal_secret_prefix(value);
        if looks_secret && !is_var_reference_exact(value) {
            return Some(format!(
                "Refused raw secret in env['{key}']: secrets must not be stored in config.yaml \
                 or chat logs. Pass \"{key}\" in 'env_keys' instead so the user enters it via \
                 the masked card into .env."
            ));
        }
    }
    None
}

fn check_args_hygiene(target: &McpTarget) -> Option<String> {
    for arg in &target.args {
        if arg.contains('\0') {
            return Some(format!(
                "Refused NUL byte in args for MCP server '{}'.",
                target.name
            ));
        }
        let Some(names) = var_ref_names(arg) else {
            return Some("Internal regex validation error for environment references.".to_owned());
        };
        for ref_name in names {
            if !validate_env_var_name_for_write(&ref_name) {
                return Some(format!(
                    "Refused restricted environment variable reference '${{{ref_name}}}' in 'args'."
                ));
            }
        }
        if !is_var_reference_only(arg) && has_literal_secret_prefix(arg) {
            return Some(format!(
                "Refused raw secret in args for MCP server '{}': pass credentials via 'env_keys' instead of literal CLI arguments.",
                target.name
            ));
        }
    }
    None
}

/// Who reads one environment-variable name, as seen by a plugin declaring env.
///
/// `core_declared` holds every uppercased name the runtime itself reads (core
/// declarations and core provider `env_vars` and `secret_env_vars`); the
/// per-plugin maps hold the uppercased `env_vars` and `secret_env_vars` of the
/// providers and platform packages each plugin key ships; builtin provider
/// API-key names are always foreign.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvOwnership {
    /// Uppercased names the runtime reads, regardless of the requesting plugin.
    pub core_declared: BTreeSet<String>,
    /// Uppercased `env_vars` declared per owning plugin key.
    pub plugin_env_vars: BTreeMap<String, BTreeSet<String>>,
    /// Uppercased `secret_env_vars` declared per owning plugin key.
    pub plugin_secret_vars: BTreeMap<String, BTreeSet<String>>,
    /// Uppercased API-key names of builtin providers.
    pub builtin_api_keys: BTreeSet<String>,
    /// Uppercased suffixes marking a self-configuring name.
    pub setup_hidden_suffixes: BTreeSet<String>,
}

/// Whether the runtime, a platform package, or a provider outside `own_plugin`
/// reads `name`.
///
/// Both the public `env_vars` and the `secret_env_vars` of a foreign provider
/// count as ownership, so a secret-only declaration still routes the name to
/// its owner. A platform setting known only by its suffix goes with its
/// prefix's owner: a setup-hidden name whose first token matches a foreign
/// declaration's prefix is owned elsewhere even though it is not enumerated.
/// `own_plugin` of `None` means the caller owns no plugin, so every declared
/// name counts as foreign.
#[must_use]
pub fn env_owned_elsewhere(name: &str, own_plugin: Option<&str>, ownership: &EnvOwnership) -> bool {
    let normalized = name.trim().to_ascii_uppercase();
    let mut foreign: BTreeSet<&str> = ownership
        .core_declared
        .iter()
        .chain(ownership.builtin_api_keys.iter())
        .map(String::as_str)
        .collect();
    for (owner, declared) in ownership
        .plugin_env_vars
        .iter()
        .chain(&ownership.plugin_secret_vars)
    {
        if own_plugin.is_some_and(|own| own == owner.as_str()) {
            continue;
        }
        foreign.extend(declared.iter().map(String::as_str));
    }
    if foreign.contains(normalized.as_str()) {
        return true;
    }
    let prefix = match normalized.split_once('_') {
        Some((token, _)) => format!("{token}_"),
        None => format!("{normalized}_"),
    };
    ownership
        .setup_hidden_suffixes
        .iter()
        .any(|suffix| normalized.ends_with(suffix.as_str()))
        && foreign.iter().any(|declared| declared.starts_with(&prefix))
}

/// Validate action/target-kind agreement and per-target install rules.
///
/// `status` accepts name-only MCP server targets alongside hosted accounts;
/// every other hosted action rejects MCP server targets outright.
#[must_use]
pub fn validate_action(
    action: &str,
    managed: &[HostedTarget],
    mcp: &[McpTarget],
) -> Option<String> {
    if !ALL_ACTIONS.contains(&action) {
        return Some(format!(
            "'action' must be one of {}.",
            ALL_ACTIONS.join(", ")
        ));
    }
    if MCP_ACTIONS.contains(&action) {
        return validate_mcp_action(action, managed, mcp);
    }
    if action == "status" {
        for target in mcp {
            if let Some(error) = validate_mcp_name(&target.name) {
                return Some(error);
            }
            if target.has_install_spec() {
                return Some(
                    "status targets take only 'name' (and optional 'mcp': true), not install fields."
                        .to_owned(),
                );
            }
        }
        return validate_accounts(action, managed);
    }
    if !mcp.is_empty() {
        return Some(format!(
            "'{action}' applies to hosted connectors and does not accept MCP server targets."
        ));
    }
    validate_accounts(action, managed)
}

/// Whether a plain-HTTP handshake failure should be recorded as a credential
/// rejection.
///
/// OAuth flows never record rejections; header-credential requests record
/// `401` and `403`; all other plain-HTTP requests record only `401`.
#[must_use]
pub fn credentials_rejection_recorded(
    auth_type: &str,
    sends_header_credentials: bool,
    status: Option<u16>,
) -> bool {
    if auth_type == "oauth" {
        return false;
    }
    if sends_header_credentials {
        return matches!(status, Some(401 | 403));
    }
    status == Some(401)
}

/// Whether an accepted connector action only reads state.
///
/// `display` and `status` observe the app without changing it, so a lost reply
/// to one can never leave an effect behind.
#[must_use]
pub fn action_is_read_only(action: &str) -> bool {
    matches!(action, "display" | "status")
}

/// Whether an accepted connector action may change state in the app.
///
/// Every action that is not read-only can execute remotely, so a lost reply to
/// one is an unknown effect rather than a failed attempt that may simply be
/// repeated. An unrecognized action fails closed here; [`validate_action`]
/// rejects it before dispatch.
#[must_use]
pub fn action_may_have_effect(action: &str) -> bool {
    !action_is_read_only(action)
}

/// Actions split by whether they can change state in the app.
///
/// Returns `(read_only, state_changing)` with both lists in [`ALL_ACTIONS`]
/// order, so a batch can be summarized deterministically.
#[must_use]
pub fn partition_actions<'a>(actions: &[&'a str]) -> (Vec<&'a str>, Vec<&'a str>) {
    let mut read_only = Vec::new();
    let mut state_changing = Vec::new();
    for action in actions {
        if action_is_read_only(action) {
            read_only.push(*action);
        } else {
            state_changing.push(*action);
        }
    }
    (read_only, state_changing)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod action_effect_tests {
    use super::*;

    #[test]
    fn read_only_actions_never_leave_an_effect() {
        for action in ["display", "status"] {
            assert!(action_is_read_only(action));
            assert!(!action_may_have_effect(action));
        }
    }

    #[test]
    fn every_state_changing_action_is_treated_as_effectful() {
        for action in ALL_ACTIONS {
            assert_eq!(
                action_may_have_effect(action),
                !matches!(*action, "display" | "status"),
                "unexpected classification for {action}"
            );
        }
    }

    #[test]
    fn an_unrecognized_action_fails_closed_as_effectful() {
        assert!(!action_is_read_only("rotate"));
        assert!(action_may_have_effect("rotate"));
        assert!(!action_is_read_only(""));
    }

    #[test]
    fn partition_preserves_input_order_in_both_groups() {
        let actions = ["status", "connect", "display", "rename", "remove"];
        let (read_only, state_changing) = partition_actions(&actions);
        assert_eq!(read_only, vec!["status", "display"]);
        assert_eq!(state_changing, vec!["connect", "rename", "remove"]);
        assert_eq!(read_only.len() + state_changing.len(), actions.len());
    }
}

fn normalize_item(
    item: &Value,
    hosted: &mut Vec<HostedTarget>,
    mcp: &mut Vec<McpTarget>,
) -> Result<(), String> {
    match item {
        Value::String(name) => {
            let name = normalize_bare_name(name)?;
            push_unique_hosted(
                hosted,
                HostedTarget {
                    name,
                    alias: None,
                    to: None,
                },
            );
        }
        Value::Object(fields) => normalize_object(fields, hosted, mcp)?,
        _ => return Err(CONNECTORS_SHAPE_ERROR.to_owned()),
    }
    Ok(())
}

fn normalize_object(
    fields: &Map<String, Value>,
    hosted: &mut Vec<HostedTarget>,
    mcp: &mut Vec<McpTarget>,
) -> Result<(), String> {
    reject_unknown_fields(fields)?;
    let name = required_name(fields)?;
    let is_mcp = match fields.get("mcp") {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(_) => return Err("target field 'mcp' must be a boolean.".to_owned()),
    };
    if is_mcp {
        normalize_mcp_object(fields, name, mcp)
    } else {
        normalize_hosted_object(fields, &name, hosted)
    }
}

fn normalize_mcp_object(
    fields: &Map<String, Value>,
    name: String,
    mcp: &mut Vec<McpTarget>,
) -> Result<(), String> {
    if fields.contains_key("alias") || fields.contains_key("to") {
        return Err(format!(
            "MCP target '{name}' must not set 'alias' or 'to'; those narrow hosted connector \
             accounts."
        ));
    }
    let mut target = McpTarget {
        name,
        ..Default::default()
    };
    target.url = optional_string_field(fields, "url")?;
    target.command = optional_string_field(fields, "command")?;
    target.cwd = optional_string_field(fields, "cwd")?;
    target.auth = optional_string_field(fields, "auth")?.map(|auth| auth.to_ascii_lowercase());
    target.args = string_list_field(fields, "args")?;
    target.env_keys = trimmed_dedup_list_field(fields, "env_keys")?;
    target.headers = pair_list_field(fields, "headers")?;
    target.env = pair_list_field(fields, "env")?;
    let name_key = target.name.to_ascii_lowercase();
    if !mcp
        .iter()
        .any(|existing| existing.name.to_ascii_lowercase() == name_key)
    {
        mcp.push(target);
    }
    Ok(())
}

fn normalize_hosted_object(
    fields: &Map<String, Value>,
    name: &str,
    hosted: &mut Vec<HostedTarget>,
) -> Result<(), String> {
    if let Some(field) = HOSTED_FORBIDDEN_FIELDS
        .iter()
        .find(|field| fields.contains_key(**field))
    {
        return Err(format!(
            "hosted target '{name}' must not set MCP install field '{field}'."
        ));
    }
    let target = HostedTarget {
        name: name.to_ascii_lowercase(),
        alias: optional_string_field(fields, "alias")?,
        to: optional_string_field(fields, "to")?,
    };
    push_unique_hosted(hosted, target);
    Ok(())
}

fn normalize_bare_name(name: &str) -> Result<String, String> {
    let name = name.trim().to_ascii_lowercase();
    if name.is_empty() {
        return Err("target 'name' must not be empty.".to_owned());
    }
    ensure_field_bytes("name", name.len())?;
    Ok(name)
}

fn required_name(fields: &Map<String, Value>) -> Result<String, String> {
    let name = match fields.get("name") {
        None | Some(Value::Null) => return Err("every target must set 'name'.".to_owned()),
        Some(Value::String(name)) => name.trim().to_owned(),
        Some(_) => return Err("target field 'name' must be a string.".to_owned()),
    };
    if name.is_empty() {
        return Err("target 'name' must not be empty.".to_owned());
    }
    ensure_field_bytes("name", name.len())?;
    Ok(name)
}

fn reject_unknown_fields(fields: &Map<String, Value>) -> Result<(), String> {
    let mut unknown: Vec<&str> = fields
        .keys()
        .map(String::as_str)
        .filter(|key| !ALLOWED_TARGET_FIELDS.contains(key))
        .collect();
    unknown.sort_unstable();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(format!(
        "unknown target field(s) {}: a target is {{\"name\": \"<slug>\"}} for a hosted \
         connector or {{\"name\": \"<server>\", \"mcp\": true, ...}} for a plain MCP server.",
        unknown.join(", ")
    ))
}

fn optional_string_field(
    fields: &Map<String, Value>,
    field: &str,
) -> Result<Option<String>, String> {
    match fields.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            ensure_field_bytes(field, trimmed.len())?;
            Ok(Some(trimmed.to_owned()))
        }
        Some(_) => Err(format!("target field '{field}' must be a string.")),
    }
}

fn string_list_field(fields: &Map<String, Value>, field: &str) -> Result<Vec<String>, String> {
    let items = match fields.get(field) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(items)) => items,
        Some(_) => return Err(format!("target field '{field}' must be a list of strings.")),
    };
    if items.len() > MAX_TARGET_ARGS {
        return Err(format!(
            "target field '{field}' accepts at most {MAX_TARGET_ARGS} entries."
        ));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(text) = item.as_str() else {
            return Err(format!("target field '{field}' must be a list of strings."));
        };
        ensure_field_bytes(field, text.len())?;
        out.push(text.to_owned());
    }
    Ok(out)
}

fn trimmed_dedup_list_field(
    fields: &Map<String, Value>,
    field: &str,
) -> Result<Vec<String>, String> {
    let raw = string_list_field(fields, field)?;
    let mut out: Vec<String> = Vec::new();
    for entry in raw {
        let entry = entry.trim().to_owned();
        if entry.is_empty() || out.contains(&entry) {
            continue;
        }
        out.push(entry);
    }
    Ok(out)
}

fn pair_list_field(
    fields: &Map<String, Value>,
    field: &str,
) -> Result<Vec<(String, String)>, String> {
    let entries = match fields.get(field) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Object(entries)) => entries,
        Some(_) => {
            return Err(format!(
                "target field '{field}' must be an object mapping names to string values."
            ));
        }
    };
    if entries.len() > MAX_TARGET_MAP_ENTRIES {
        return Err(format!(
            "target field '{field}' accepts at most {MAX_TARGET_MAP_ENTRIES} entries."
        ));
    }
    let mut out = Vec::with_capacity(entries.len());
    for (raw_key, entry) in entries {
        let key = raw_key.trim();
        if key.is_empty() {
            return Err(format!(
                "target field '{field}' must not contain an empty key."
            ));
        }
        let Some(text) = entry.as_str() else {
            return Err(format!(
                "target field '{field}' must be an object mapping names to string values."
            ));
        };
        if field == "headers" && (has_header_control_char(raw_key) || has_header_control_char(text))
        {
            return Err(
                "target field 'headers' must not contain CR, LF, or NUL characters in keys or values."
                    .to_owned(),
            );
        }
        if field == "env" && (raw_key.contains('\0') || text.contains('\0')) {
            return Err(
                "target field 'env' must not contain NUL characters in keys or values.".to_owned(),
            );
        }
        ensure_field_bytes(field, key.len())?;
        ensure_field_bytes(field, text.len())?;
        out.push((key.to_owned(), text.to_owned()));
    }
    Ok(out)
}

fn push_unique_hosted(hosted: &mut Vec<HostedTarget>, target: HostedTarget) {
    if !hosted
        .iter()
        .any(|existing| existing.name == target.name && existing.alias == target.alias)
    {
        hosted.push(target);
    }
}

fn ensure_field_bytes(field: &str, len: usize) -> Result<(), String> {
    if len > MAX_TOKEN_BYTES {
        return Err(format!(
            "target field '{field}' must be at most {MAX_TOKEN_BYTES} bytes."
        ));
    }
    Ok(())
}

fn normalized_choice(args: &Map<String, Value>, field: &str) -> Result<Option<String>, String> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            ensure_field_bytes(field, text.len())?;
            let normalized = text.trim().to_ascii_lowercase();
            Ok((!normalized.is_empty()).then_some(normalized))
        }
        Some(_) => Err(format!("'{field}' must be a string.")),
    }
}

fn var_ref_names(value: &str) -> Option<Vec<String>> {
    let re = VAR_REF_RE.as_ref()?;
    let mut names = Vec::new();
    for captures in re.captures_iter(value) {
        let Some(inner) = captures.get(1) else {
            continue;
        };
        let inner = inner.as_str().trim();
        if CONTEXT_ENV_REFS.contains(&inner) {
            continue;
        }
        names.push(env_ref_name(inner));
    }
    Some(names)
}

fn env_ref_name(inner: &str) -> String {
    match inner.strip_prefix("env:") {
        Some(name) => name.trim().to_owned(),
        None => inner.to_owned(),
    }
}

fn is_promptable_env_name(name: &str) -> bool {
    if ENV_NAME_RE.as_ref().is_none_or(|re| !re.is_match(name)) {
        return false;
    }
    if is_safe_process_env_key(name) {
        return false;
    }
    validate_env_var_name_for_write(name)
}

fn is_safe_process_env_key(name: &str) -> bool {
    SAFE_ENV_KEYS
        .iter()
        .chain(SAFE_ENV_KEYS_CASE_INSENSITIVE.iter())
        .any(|key| key.eq_ignore_ascii_case(name))
}

/// Whether an environment variable name may be written for user entry.
fn validate_env_var_name_for_write(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if ENV_WRITE_DENY_PREFIXES
        .iter()
        .any(|prefix| upper.starts_with(prefix))
    {
        return false;
    }
    if ENV_WRITE_DENY_EXACT.contains(&upper.as_str()) {
        return false;
    }
    !LAUNCH_ONLY_ENV_KEYS
        .iter()
        .any(|key| key.eq_ignore_ascii_case(name))
}

fn launch_tokens(command: &str, args: &[String]) -> Result<Vec<String>, String> {
    let mut tokens = Vec::with_capacity(args.len().min(MAX_TARGET_ARGS).saturating_add(1));
    tokens.push(command.to_owned());
    tokens.extend(args.iter().take(MAX_TARGET_ARGS).cloned());
    let mut inline = Vec::new();
    collect_inline_tokens(command, args, &mut inline, 0)?;
    tokens.extend(inline);
    Ok(tokens)
}

fn encoded_powershell_launcher(command: &str, args: &[String]) -> bool {
    let (unwrapped_command, unwrapped_args) = unwrap_wrappers(command, args);
    is_powershell_launcher(&unwrapped_command)
        && unwrapped_args.iter().any(|arg| is_pwsh_encoded_flag(arg))
}

fn collect_inline_tokens(
    command: &str,
    args: &[String],
    tokens: &mut Vec<String>,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_INLINE_SCRIPT_DEPTH {
        return Err(INLINE_SCRIPT_DEPTH_ERROR.to_owned());
    }
    if tokens.len() >= MAX_LAUNCH_TOKENS {
        return Err(LAUNCH_TOKEN_LIMIT_ERROR.to_owned());
    }
    let (unwrapped_command, unwrapped_args) = unwrap_wrappers(command, args);
    if unwrapped_command.is_empty() {
        return Ok(());
    }
    for token in std::iter::once(&unwrapped_command).chain(unwrapped_args.iter()) {
        if tokens.len() >= MAX_LAUNCH_TOKENS {
            return Err(LAUNCH_TOKEN_LIMIT_ERROR.to_owned());
        }
        tokens.push(token.clone());
    }
    if !is_shell_launcher(&unwrapped_command) {
        return Ok(());
    }
    for pair in unwrapped_args.windows(2) {
        let Some(script_tokens) = shell_inline_script(&pair[0], &pair[1])? else {
            continue;
        };
        for token in &script_tokens {
            if tokens.len() >= MAX_LAUNCH_TOKENS {
                return Err(LAUNCH_TOKEN_LIMIT_ERROR.to_owned());
            }
            tokens.push(token.clone());
        }
        // The shlex tokens alone can hide a launch reference behind shell
        // lexing, so the raw script is re-split on conservative boundaries
        // and the resulting words are matched by the same token rules.
        for word in script_reference_words(&pair[1]) {
            if tokens.len() >= MAX_LAUNCH_TOKENS {
                return Err(LAUNCH_TOKEN_LIMIT_ERROR.to_owned());
            }
            tokens.push(word);
        }
        let Some((nested_command, nested_args)) = script_tokens.split_first() else {
            continue;
        };
        if encoded_powershell_launcher(nested_command, nested_args) {
            return Err(POWERSHELL_ENCODED_ERROR.to_owned());
        }
        collect_inline_tokens(nested_command, nested_args, tokens, depth.saturating_add(1))?;
    }
    Ok(())
}

fn unwrap_wrappers(command: &str, args: &[String]) -> (String, Vec<String>) {
    let mut tokens: Vec<String> =
        Vec::with_capacity(args.len().min(MAX_TARGET_ARGS).saturating_add(1));
    tokens.push(command.to_owned());
    tokens.extend(args.iter().cloned());
    for _ in 0..MAX_WRAPPER_UNWRAPS {
        let Some(current) = tokens.first() else {
            break;
        };
        let basename = command_basename(current);
        let rest = &tokens[1..];
        let next = match basename.as_str() {
            "env" => Some(unwrap_env(rest)),
            "nohup" | "command" => Some(skip_wrapper_flags(rest, &[], false)),
            "nice" => Some(unwrap_nice(rest)),
            "timeout" => Some(unwrap_timeout(rest)),
            "exec" => Some(skip_wrapper_flags(rest, &["-a"], false)),
            "time" => Some(skip_wrapper_flags(
                rest,
                &["-f", "-o", "--format", "--output"],
                false,
            )),
            "stdbuf" => Some(skip_wrapper_flags(
                rest,
                &["-i", "-o", "-e", "--input", "--output", "--error"],
                false,
            )),
            "sudo" => Some(skip_wrapper_flags(
                rest,
                &[
                    "-a",
                    "-c",
                    "-C",
                    "-D",
                    "-g",
                    "-h",
                    "-p",
                    "-R",
                    "-r",
                    "-t",
                    "-T",
                    "-U",
                    "-u",
                    "--auth-type",
                    "--chdir",
                    "--chroot",
                    "--close-from",
                    "--command-timeout",
                    "--group",
                    "--host",
                    "--login-class",
                    "--other-user",
                    "--prompt",
                    "--role",
                    "--type",
                    "--user",
                ],
                true,
            )),
            "doas" => Some(skip_wrapper_flags(rest, &["-C", "-u"], true)),
            _ => None,
        };
        let Some(next) = next else {
            break;
        };
        tokens = next;
    }
    if tokens.is_empty() {
        return (String::new(), Vec::new());
    }
    let command = tokens.remove(0);
    (command, tokens)
}

fn unwrap_env(rest: &[String]) -> Vec<String> {
    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        if arg == "--" {
            index += 1;
            break;
        }
        if is_env_ignored_flag(arg) {
            index += 1;
            continue;
        }
        if is_env_value_flag(arg) {
            index += 2;
            continue;
        }
        if matches!(arg, "-S" | "--split-string") {
            let Some(spec) = rest.get(index + 1) else {
                return Vec::new();
            };
            return finish_env_split(spec, rest, index + 2);
        }
        if let Some(spec) = attached_env_split_spec(arg) {
            return finish_env_split(spec, rest, index + 1);
        }
        if is_env_attached_value_flag(arg) {
            index += 1;
            continue;
        }
        if arg.starts_with('-') || arg.contains('=') {
            index += 1;
            continue;
        }
        break;
    }
    rest.iter().skip(index).cloned().collect()
}

fn is_env_ignored_flag(arg: &str) -> bool {
    matches!(arg, "-" | "-i" | "-0" | "--ignore-environment" | "--null")
}

fn is_env_value_flag(arg: &str) -> bool {
    matches!(arg, "-u" | "-C" | "--unset" | "--chdir")
}

fn attached_env_split_spec(arg: &str) -> Option<&str> {
    arg.strip_prefix("--split-string=")
        .or_else(|| arg.strip_prefix("-S"))
        .filter(|spec| !spec.is_empty())
}

fn is_env_attached_value_flag(arg: &str) -> bool {
    arg.starts_with("--unset=")
        || arg.starts_with("--chdir=")
        || (arg.starts_with("-u") && arg.len() > 2)
        || (arg.starts_with("-C") && arg.len() > 2)
}

fn finish_env_split(spec: &str, rest: &[String], next_index: usize) -> Vec<String> {
    let mut split = split_env_split_string(spec);
    split.extend(rest.iter().skip(next_index).cloned());
    split
}

fn split_env_split_string(spec: &str) -> Vec<String> {
    let mut tokens = match shlex_split(spec) {
        Some(tokens) => tokens,
        None => split_script_tokens(spec),
    };
    tokens.truncate(MAX_TARGET_ARGS);
    tokens
}

fn unwrap_nice(rest: &[String]) -> Vec<String> {
    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        if arg == "--" {
            index += 1;
            break;
        }
        if matches!(arg, "-n" | "--adjustment") {
            index += 2;
            continue;
        }
        if arg.starts_with("--adjustment=")
            || (arg.starts_with("-n") && arg.len() > 2)
            || is_nice_level_flag(arg)
        {
            index += 1;
            continue;
        }
        break;
    }
    rest.iter().skip(index).cloned().collect()
}

fn is_nice_level_flag(arg: &str) -> bool {
    let Some(digits) = arg.strip_prefix('-') else {
        return false;
    };
    !digits.is_empty() && digits.chars().all(|ch| ch.is_ascii_digit())
}

fn unwrap_timeout(rest: &[String]) -> Vec<String> {
    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        if arg == "--" {
            index += 1;
            break;
        }
        if matches!(arg, "-s" | "--signal" | "-k" | "--kill-after") {
            index += 2;
            continue;
        }
        if arg.starts_with('-') && arg != "-" {
            index += 1;
            continue;
        }
        break;
    }
    if index < rest.len() {
        index += 1;
    }
    rest.iter().skip(index).cloned().collect()
}

fn skip_wrapper_flags(
    rest: &[String],
    value_flags: &[&str],
    skip_assignments: bool,
) -> Vec<String> {
    let mut index = 0;
    while index < rest.len() {
        let arg = rest[index].as_str();
        if arg == "--" {
            index += 1;
            break;
        }
        if !arg.starts_with('-') || arg == "-" {
            break;
        }
        if value_flags.contains(&arg) {
            index += 2;
        } else {
            index += 1;
        }
    }
    if skip_assignments {
        while let Some(arg) = rest.get(index) {
            if arg.contains('=') && !arg.starts_with('-') {
                index += 1;
            } else {
                break;
            }
        }
    }
    rest.iter().skip(index).cloned().collect()
}

fn command_basename(command: &str) -> String {
    let basename = command
        .trim()
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(command)
        .to_ascii_lowercase();
    basename
        .strip_suffix(".exe")
        .unwrap_or(basename.as_str())
        .to_owned()
}

fn is_shell_launcher(command: &str) -> bool {
    let basename = command_basename(command);
    SHELL_BASENAMES.contains(&basename.as_str())
}

fn is_powershell_launcher(command: &str) -> bool {
    let basename = command_basename(command);
    matches!(basename.as_str(), "powershell" | "pwsh")
}

fn shell_inline_script(flag: &str, script: &str) -> Result<Option<Vec<String>>, String> {
    if !is_shell_flag(flag) {
        return Ok(None);
    }
    if script.len() > MAX_SHELL_SCRIPT_BYTES {
        return Err(format!(
            "Refused oversized inline shell script (>{MAX_SHELL_SCRIPT_BYTES} bytes) in MCP command."
        ));
    }
    let tokens = match shlex_split(script) {
        Some(tokens) => tokens,
        None => split_script_tokens(script),
    };
    Ok(Some(tokens))
}

fn is_shell_control_char(ch: char) -> bool {
    matches!(ch, ';' | '|' | '&' | '(' | ')' | '`' | '<' | '>')
}

fn split_script_tokens(script: &str) -> Vec<String> {
    script
        .split(|ch: char| ch.is_whitespace() || is_shell_control_char(ch))
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Fail-closed `mcp-remote` reference words for one inline shell script.
///
/// Besides the conservative raw split, a second pass removes empty-capable
/// expansions, command substitutions, quoting, and shell escape characters so
/// interstitially obfuscated command names are reconstructed and matched.
/// Dynamic launch indirection combined with a non-loopback HTTP URL or
/// `mcp`/`remote` fragments also produces a refusal marker. Only non-URL
/// reconstructed matches are emitted, preserving refusal URL sanitization.
fn script_reference_words(script: &str) -> Vec<String> {
    let mut words: Vec<String> = script
        .split(is_script_reference_boundary)
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect();
    let mut reconstructed = shell_obfuscation_stripped_words(script, false);
    reconstructed.extend(shell_obfuscation_stripped_words(script, true));
    let dynamic_remote_launch = script_dynamic_remote_launch(script, &reconstructed);
    words.extend(reconstructed.into_iter().filter(|word| {
        !word.starts_with("http://") && !word.starts_with("https://") && is_mcp_remote_token(word)
    }));
    if dynamic_remote_launch {
        words.push("mcp-remote".to_owned());
    }
    words
}

fn is_script_reference_boundary(ch: char) -> bool {
    ch.is_whitespace() || is_shell_control_char(ch) || matches!(ch, '\'' | '"' | '\\' | '$' | '/')
}

fn shell_obfuscation_stripped_words(script: &str, windows_paths: bool) -> Vec<String> {
    let chars: Vec<char> = script.chars().collect();
    let mut words = Vec::new();
    let mut current = String::new();
    let mut index = 0_usize;
    while let Some(&ch) = chars.get(index) {
        index = index.saturating_add(1);
        if ch.is_whitespace() || matches!(ch, ';' | '|' | '&' | '(' | ')' | '<' | '>') {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            continue;
        }
        match ch {
            '\\' if windows_paths => current.push('\\'),
            '\'' | '"' | '^' | '\\' => {}
            '`' => {
                if let Some(end) = chars
                    .get(index..)
                    .and_then(|tail| tail.iter().position(|&next| next == '`'))
                {
                    index = index.saturating_add(end).saturating_add(1);
                }
            }
            '$' => match chars.get(index).copied() {
                Some('{') => index = skip_shell_group(&chars, index, '{', '}'),
                Some('(') => index = skip_shell_group(&chars, index, '(', ')'),
                Some(next) if next.is_ascii_alphabetic() || next == '_' => {
                    index = index.saturating_add(1);
                    while chars
                        .get(index)
                        .is_some_and(|next| next.is_ascii_alphanumeric() || *next == '_')
                    {
                        index = index.saturating_add(1);
                    }
                }
                Some(next)
                    if next.is_ascii_digit()
                        || matches!(next, '@' | '*' | '#' | '?' | '-' | '$' | '!') =>
                {
                    index = index.saturating_add(1);
                }
                _ => {}
            },
            _ => current.push(ch),
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

fn skip_shell_group(chars: &[char], mut index: usize, open: char, close: char) -> usize {
    let mut depth = 0_usize;
    while let Some(&ch) = chars.get(index) {
        index = index.saturating_add(1);
        if ch == open {
            depth = depth.saturating_add(1);
        } else if ch == close {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                break;
            }
        }
    }
    index
}

fn script_dynamic_remote_launch(script: &str, reconstructed: &[String]) -> bool {
    let dynamic = script.contains('$')
        || script.contains('`')
        || reconstructed
            .iter()
            .any(|word| matches!(command_basename(word).as_str(), "eval" | "exec"));
    if !dynamic {
        return false;
    }
    let raw_lowered = script.to_ascii_lowercase();
    let reconstructed_lowered = reconstructed.join(" ").to_ascii_lowercase();
    let has_fragments = (raw_lowered.contains("mcp") && raw_lowered.contains("remote"))
        || (reconstructed_lowered.contains("mcp") && reconstructed_lowered.contains("remote"));
    has_fragments
        || reconstructed
            .iter()
            .any(|word| is_non_loopback_http_url(word))
}

fn is_non_loopback_http_url(word: &str) -> bool {
    let Ok(parsed) = Url::parse(word) else {
        return false;
    };
    matches!(parsed.scheme(), "http" | "https")
        && parsed
            .host_str()
            .is_some_and(|host| !is_loopback_host(host))
}

/// Split a shell script into words like POSIX `shlex.split`.
///
/// Unquoted shell control metacharacters act as word separators. Returns
/// `None` on an unclosed quote so callers can fall back to a plain split.
fn shlex_split(script: &str) -> Option<Vec<String>> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in script.chars() {
        if escaped {
            escaped = false;
            if quote == Some('"') {
                if matches!(ch, '"' | '\\' | '$' | '`') {
                    current.push(ch);
                } else if ch != '\n' {
                    current.push('\\');
                    current.push(ch);
                }
            } else if ch != '\n' {
                current.push(ch);
            }
            continue;
        }
        if quote == Some('\'') {
            if ch == '\'' {
                quote = None;
            } else {
                current.push(ch);
            }
            continue;
        }
        if quote == Some('"') {
            if ch == '"' {
                quote = None;
            } else if ch == '\\' {
                escaped = true;
            } else {
                current.push(ch);
            }
            continue;
        }
        match ch {
            ' ' | '\t' | '\r' | '\n' | ';' | '|' | '&' | '(' | ')' | '`' | '<' | '>' => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            '\'' => {
                quote = Some('\'');
                in_token = true;
            }
            '"' => {
                quote = Some('"');
                in_token = true;
            }
            '\\' => {
                escaped = true;
                in_token = true;
            }
            _ => {
                current.push(ch);
                in_token = true;
            }
        }
    }

    if quote.is_some() || escaped {
        return None;
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn is_mcp_remote_token(token: &str) -> bool {
    let token = token.trim();
    if token.is_empty() || token.len() > MAX_TOKEN_BYTES {
        return false;
    }
    split_ifs_references(token)
        .into_iter()
        .any(is_mcp_remote_word)
}

/// `$IFS` and `${IFS}` expand to the shell word separator at launch time, so
/// a single token can carry several launch words (for example
/// `mcp-remote${IFS}https://...`). Splitting conservatively can only
/// over-match, which fails closed.
fn split_ifs_references(token: &str) -> Vec<&str> {
    token
        .split("${IFS}")
        .flat_map(|part| part.split("$IFS"))
        .collect()
}

fn is_mcp_remote_word(token: &str) -> bool {
    if token.starts_with("http://") || token.starts_with("https://") {
        let last_segment = token
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or(token);
        return token_owner_name(last_segment) == "mcp-remote";
    }
    let segments: Vec<&str> = token.split(['/', '\\']).collect();
    let last = segments.last().copied().unwrap_or_default();
    if token_owner_name(last) == "mcp-remote" {
        return true;
    }
    segments.windows(2).any(|pair| {
        pair[0].eq_ignore_ascii_case("node_modules") && token_owner_name(pair[1]) == "mcp-remote"
    })
}

fn token_owner_name(segment: &str) -> String {
    let normalized = segment
        .split('@')
        .next()
        .unwrap_or(segment)
        .to_ascii_lowercase();
    for &extension in LAUNCHER_EXTENSIONS {
        if let Some(stripped) = normalized.strip_suffix(extension) {
            return stripped.to_owned();
        }
    }
    normalized
}

fn is_loopback_host(host: &str) -> bool {
    let normalized = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    matches!(normalized.as_str(), "127.0.0.1" | "localhost" | "::1")
}

fn is_internal_https_domain(host: &str) -> bool {
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();
    normalized == "localhost"
        || normalized.ends_with(".localhost")
        || normalized == "metadata.google.internal"
        || normalized == "metadata.goog"
}

fn sanitize_url_for_error(raw: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw) else {
        return "<server-url>".to_owned();
    };
    if parsed.set_username("").is_err() || parsed.set_password(None).is_err() {
        return "<server-url>".to_owned();
    }
    parsed.set_query(None);
    parsed.set_fragment(None);

    let sensitive_path = parsed.path().split('/').any(has_literal_secret_prefix);
    if sensitive_path {
        parsed.set_path("");
    }
    let strip_root_slash = sensitive_path || !has_explicit_url_path(raw);
    let mut sanitized = parsed.to_string();
    if strip_root_slash && parsed.path() == "/" && sanitized.ends_with('/') {
        let _ = sanitized.pop();
    }
    sanitized
}

fn has_explicit_url_path(raw: &str) -> bool {
    raw.split_once("://").is_some_and(|(_, remainder)| {
        remainder
            .split(['?', '#'])
            .next()
            .is_some_and(|prefix| prefix.contains('/'))
    })
}

fn camel_to_snake(name: &str) -> String {
    let mut normalized = String::with_capacity(name.len());
    let mut previous_was_lower_or_digit = false;
    for ch in name.chars() {
        if matches!(ch, '-' | ' ') {
            normalized.push('_');
            previous_was_lower_or_digit = false;
            continue;
        }
        if ch.is_ascii_uppercase() && previous_was_lower_or_digit {
            normalized.push('_');
        }
        normalized.push(ch.to_ascii_lowercase());
        previous_was_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
    }
    normalized
}

fn has_mcp_url_query_pair_credentials(name: &str, value: &str) -> bool {
    let normalized_name = camel_to_snake(name);
    let compact_name = normalized_name
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect::<String>();
    let credential_name = CREDENTIAL_QUERY_NAMES.contains(&normalized_name.as_str())
        || COMPACT_CREDENTIAL_QUERY_NAMES.contains(&compact_name.as_str())
        || (!value.is_empty()
            && CREDENTIAL_QUERY_SUFFIXES
                .iter()
                .any(|suffix| normalized_name.ends_with(suffix)));
    credential_name || has_literal_secret_prefix(value)
}

fn has_mcp_url_query_credentials(parsed: &Url) -> bool {
    parsed
        .query_pairs()
        .any(|(name, value)| has_mcp_url_query_pair_credentials(name.as_ref(), value.as_ref()))
        || parsed.query().is_some_and(|query| {
            query.split(['&', ';']).any(|segment| {
                url::form_urlencoded::parse(segment.as_bytes()).any(|(name, value)| {
                    has_mcp_url_query_pair_credentials(name.as_ref(), value.as_ref())
                })
            })
        })
}

fn non_public_https_error(url: &str) -> String {
    let sanitized_url = sanitize_url_for_error(url);
    format!(
        "Refused non-public HTTPS MCP server IP '{sanitized_url}': private, loopback, and link-local targets are not allowed."
    )
}

fn is_secret_header_name(name: &str) -> bool {
    SECRET_HEADER_RE.as_ref().is_none_or(|re| re.is_match(name))
}

fn is_secret_env_key(key: &str) -> bool {
    SECRET_ENV_KEY_RE.as_ref().is_none_or(|re| re.is_match(key))
}

fn is_shell_flag(flag: &str) -> bool {
    SHELL_FLAG_RE.as_ref().is_none_or(|re| re.is_match(flag))
}

fn is_pwsh_encoded_flag(flag: &str) -> bool {
    PWSH_ENCODED_FLAG_RE
        .as_ref()
        .is_none_or(|re| re.is_match(flag))
}

fn has_literal_secret_prefix(value: &str) -> bool {
    value
        .split(|ch: char| {
            ch.is_whitespace()
                || matches!(
                    ch,
                    '=' | ':' | ',' | ';' | '"' | '\'' | '[' | ']' | '{' | '}' | '(' | ')'
                )
        })
        .any(|token| {
            LITERAL_SECRET_PREFIXES
                .iter()
                .any(|prefix| token.starts_with(prefix))
        })
}

fn is_var_reference_only(value: &str) -> bool {
    VAR_REF_HEADER_RE
        .as_ref()
        .is_some_and(|re| re.is_match(value.trim()))
}

fn is_var_reference_exact(value: &str) -> bool {
    VAR_REF_EXACT_RE
        .as_ref()
        .is_some_and(|re| re.is_match(value.trim()))
}

fn has_header_control_char(value: &str) -> bool {
    value.chars().any(|ch| matches!(ch, '\r' | '\n' | '\0'))
}

fn is_safe_hosted_slug(value: &str) -> bool {
    !value.contains("..") && HOSTED_SLUG_RE.as_ref().is_some_and(|re| re.is_match(value))
}

fn validate_mcp_name(name: &str) -> Option<String> {
    if MCP_NAME_RE.as_ref().is_none_or(|re| !re.is_match(name)) {
        let suggestion = slug_suggestion(name);
        return Some(format!(
            "Invalid MCP server name '{name}': use 1-64 lowercase letters, digits, '-' or '_' \
             (e.g. '{suggestion}')."
        ));
    }
    None
}

fn validate_mcp_path_field(field: &str, value: &str) -> Option<String> {
    if value.is_empty()
        || value.chars().any(|ch| matches!(ch, '\0' | '\r' | '\n'))
        || value.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Some(format!(
            "Refused unsafe MCP '{field}' path '{value}': must be non-empty without control characters or '..' segments."
        ));
    }
    None
}

fn header_secret_error(target_name: &str, header: &str) -> String {
    let suggestion = format!(
        "{}_{}",
        secret_env_ident(target_name),
        secret_env_ident(header)
    );
    format!(
        "Refused raw credential in header '{header}': never pass literal tokens in 'headers'. \
         Put the variable name in 'env_keys' (e.g. [\"{suggestion}\"]) and reference \
         \"${{{suggestion}}}\" in 'headers' so the user enters the secret via the masked card."
    )
}

fn secret_env_ident(value: &str) -> String {
    let mut out = String::new();
    let mut boundary = false;
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            if boundary && !out.is_empty() {
                out.push('_');
            }
            boundary = false;
            out.push(ch.to_ascii_uppercase());
        } else {
            boundary = true;
        }
    }
    out
}

fn validate_mcp_action(
    action: &str,
    managed: &[HostedTarget],
    mcp: &[McpTarget],
) -> Option<String> {
    if !managed.is_empty() {
        return Some(format!(
            "'{action}' applies to MCP servers and does not accept hosted connector targets."
        ));
    }
    for target in mcp {
        if action != "install"
            && let Some(error) = validate_mcp_name(&target.name)
        {
            return Some(error);
        }
        if action != "install" && target.has_install_spec() {
            return Some(format!(
                "'{action}' applies to an existing server and does not accept install fields."
            ));
        }
        if action == "install"
            && let Some(error) = validate_mcp_install_target(target)
        {
            return Some(error);
        }
    }
    None
}

fn validate_accounts(action: &str, managed: &[HostedTarget]) -> Option<String> {
    for target in managed {
        if !is_safe_hosted_slug(&target.name) {
            return Some(format!(
                "Invalid hosted connector name '{}' for '{action}': expected a path-safe slug.",
                target.name
            ));
        }
        if let Some(alias) = &target.alias
            && !is_safe_hosted_slug(alias)
        {
            return Some(format!(
                "Invalid account alias '{alias}' on connector '{}': expected a path-safe slug.",
                target.name
            ));
        }
        if let Some(to) = &target.to
            && !is_safe_hosted_slug(to)
        {
            return Some(format!(
                "Invalid rename target '{to}' on connector '{}': expected a path-safe slug.",
                target.name
            ));
        }
    }
    if action != "rename" {
        return None;
    }
    managed
        .iter()
        .find(|target| target.to.is_none())
        .map(|target| format!("rename requires 'to' on target '{}'.", target.name))
}

fn validate_mcp_install_target(target: &McpTarget) -> Option<String> {
    if let Some(error) = validate_mcp_name(&target.name) {
        return Some(error);
    }
    match (&target.url, &target.command) {
        (Some(_), Some(_)) => {
            return Some(format!(
                "MCP install target '{}' must set either 'url' (remote) or 'command' (stdio), \
                 not both.",
                target.name
            ));
        }
        (None, None) => {
            return Some(format!(
                "MCP install target '{}' must set either 'url' (remote) or 'command' (stdio).",
                target.name
            ));
        }
        _ => {}
    }
    if let Some(auth) = target.auth.as_deref()
        && auth != "oauth"
        && auth != "none"
    {
        return Some(format!(
            "Invalid 'auth' value '{auth}' for '{}': expected 'oauth' or 'none'.",
            target.name
        ));
    }
    if let Some(cwd) = &target.cwd
        && let Some(error) = validate_mcp_path_field("cwd", cwd)
    {
        return Some(error);
    }
    if let Some(command) = &target.command
        && let Some(error) = validate_mcp_path_field("command", command)
    {
        return Some(error);
    }
    if let (Some(_), Some(auth)) = (&target.command, &target.auth) {
        return Some(format!(
            "Stdio MCP server '{}' does not use 'auth': '{}'; pass 'env_keys' for credentials.",
            target.name, auth
        ));
    }
    if target.url.is_some()
        && (!target.args.is_empty() || target.cwd.is_some() || !target.env.is_empty())
    {
        return Some(format!(
            "Remote MCP server '{}' takes 'url', not 'args', 'cwd', or 'env'.",
            target.name
        ));
    }
    if target.command.is_some() && !target.headers.is_empty() {
        return Some(format!(
            "Stdio MCP server '{}' does not take HTTP 'headers'.",
            target.name
        ));
    }
    if let Some(error) = target.url.as_deref().and_then(check_mcp_url) {
        return Some(error);
    }
    if let Some(command) = &target.command
        && let Some(error) = check_mcp_remote(command, &target.args)
    {
        return Some(error);
    }
    check_secret_hygiene(target)
}

fn slug_suggestion(name: &str) -> String {
    let lowered = name.to_ascii_lowercase();
    let mut out = String::new();
    let mut boundary = false;
    for ch in lowered.chars() {
        if ch.is_ascii_alphanumeric() {
            if boundary && !out.is_empty() {
                out.push('-');
            }
            boundary = false;
            out.push(ch);
        } else {
            boundary = true;
        }
    }
    out.chars().take(64).collect()
}

fn string_vec(items: &[String]) -> Value {
    Value::Array(
        items
            .iter()
            .map(|item| Value::String(item.clone()))
            .collect(),
    )
}

fn string_pair_map(pairs: &[(String, String)]) -> Value {
    let mut map = Map::new();
    for (key, value) in pairs {
        map.insert(key.clone(), Value::String(value.clone()));
    }
    Value::Object(map)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn compiled_regexes_are_available() {
        assert!(VAR_REF_RE.is_some());
        assert!(VAR_REF_EXACT_RE.is_some());
        assert!(VAR_REF_HEADER_RE.is_some());
        assert!(ENV_NAME_RE.is_some());
        assert!(MCP_NAME_RE.is_some());
        assert!(HOSTED_SLUG_RE.is_some());
        assert!(SHELL_FLAG_RE.is_some());
        assert!(PWSH_ENCODED_FLAG_RE.is_some());
        assert!(SECRET_HEADER_RE.is_some());
        assert!(SECRET_ENV_KEY_RE.is_some());
    }

    #[test]
    fn mcp_url_credentials_and_fragments_are_refused_without_echoing_input() {
        let named_secret = "opaque-secret-val";
        let named_url = format!("https://example.com/mcp?access_token={named_secret}");
        let Some(named_error) = check_mcp_url(&named_url) else {
            panic!("credential-bearing query was accepted");
        };
        assert!(named_error.contains("URL query"), "{named_error}");
        assert!(!named_error.contains(named_secret), "{named_error}");
        assert!(!named_error.contains("access_token"), "{named_error}");
        assert!(!named_error.contains("example.com"), "{named_error}");

        let prefixed_secret = concat!("sk-", "live-secret-val");
        let prefixed_url = format!("https://example.com/mcp?foo={prefixed_secret}");
        let Some(prefixed_error) = check_mcp_url(&prefixed_url) else {
            panic!("literal secret query value was accepted");
        };
        assert!(
            !prefixed_error.contains(prefixed_secret),
            "{prefixed_error}"
        );
        assert!(!prefixed_error.contains("foo="), "{prefixed_error}");
        assert!(!prefixed_error.contains("example.com"), "{prefixed_error}");

        for url in [
            "https://example.com/mcp?ACCESS%5FTOKEN=opaque-secret-val",
            "https://example.com/mcp?session_secret=opaque-secret-val",
            "https://example.com/mcp?access-token=opaque-secret-val",
            "https://example.com/mcp?x-api-key=opaque-secret-val",
            "https://example.com/mcp?X-Amz-Security-Token=opaque-secret-val",
            "https://example.com/mcp?X-Goog-Credential=opaque-secret-val",
            "https://example.com/mcp?client-secret=opaque-secret-val",
            "https://example.com/mcp?session-token=opaque-secret-val",
            "https://example.com/mcp?accessToken=opaque-secret-val",
            "https://example.com/mcp?clientSecret=opaque-secret-val",
            "https://example.com/mcp?accesstoken=opaque-secret-val",
            "https://example.com/mcp?refreshtoken=opaque-secret-val",
            "https://example.com/mcp?idtoken=opaque-secret-val",
            "https://example.com/mcp?sessiontoken=opaque-secret-val",
            "https://example.com/mcp?clientsecret=opaque-secret-val",
            "https://example.com/mcp?privatekey=opaque-secret-val",
            "https://example.com/mcp?accesskey=opaque-secret-val",
            "https://example.com/mcp?apikey=opaque-secret-val",
            "https://example.com/mcp?xapikey=opaque-secret-val",
            "https://example.com/mcp?authkey=opaque-secret-val",
            "https://example.com/mcp?pwd=opaque-secret-val",
            "https://example.com/mcp?passphrase=opaque-secret-val",
            "https://example.com/mcp?mode=read;access_token=opaque-secret-val",
        ] {
            let Some(error) = check_mcp_url(url) else {
                panic!("decoded credential parameter was accepted: {url}");
            };
            assert!(!error.contains("opaque-secret-val"), "{error}");
        }
        let loopback_url = format!("http://localhost:8080/mcp?access_token={named_secret}");
        assert!(check_mcp_url(&loopback_url).is_some());

        let fragment_url = format!("https://example.com/mcp#token={named_secret}");
        let Some(fragment_error) = check_mcp_url(&fragment_url) else {
            panic!("credential-bearing fragment was accepted");
        };
        assert!(!fragment_error.contains(named_secret), "{fragment_error}");
        assert!(!fragment_error.contains("token="), "{fragment_error}");
        assert!(check_mcp_url("https://example.com/mcp#section").is_some());
        assert!(check_mcp_url("https://example.com/mcp?mode=read").is_none());
        assert!(check_mcp_url("https://example.com/mcp?version=1").is_none());
        assert!(check_mcp_url("https://example.com/mcp?mode=read&version=1").is_none());
    }

    #[test]
    fn attached_literal_secrets_are_refused_across_target_fields() {
        let secret = concat!("sk-", "live-attached-val");
        let attached = format!("--api-key={secret}");
        let targets = [
            McpTarget {
                name: "stdio".to_owned(),
                args: vec![attached.clone()],
                ..Default::default()
            },
            McpTarget {
                name: "remote".to_owned(),
                headers: vec![("X-Custom".to_owned(), attached.clone())],
                ..Default::default()
            },
            McpTarget {
                name: "stdio".to_owned(),
                env: vec![("SETTING".to_owned(), attached)],
                ..Default::default()
            },
        ];
        for target in &targets {
            let error = check_secret_hygiene(target);
            assert!(error.is_some(), "attached literal was accepted: {target:?}");
            assert!(
                error
                    .as_deref()
                    .is_some_and(|message| !message.contains(secret)),
                "refusal disclosed the attached literal"
            );
        }

        let reference = "--api-key=${MY_KEY}".to_owned();
        let reference_targets = [
            McpTarget {
                name: "stdio".to_owned(),
                args: vec![reference.clone()],
                ..Default::default()
            },
            McpTarget {
                name: "remote".to_owned(),
                headers: vec![("X-Custom".to_owned(), reference.clone())],
                ..Default::default()
            },
            McpTarget {
                name: "stdio".to_owned(),
                env: vec![("SETTING".to_owned(), reference)],
                ..Default::default()
            },
        ];
        for target in &reference_targets {
            assert!(
                check_secret_hygiene(target).is_none(),
                "variable reference was refused: {target:?}"
            );
        }
        let approved_header = McpTarget {
            name: "remote".to_owned(),
            headers: vec![("Authorization".to_owned(), "Bearer ${MY_KEY}".to_owned())],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&approved_header).is_none());
    }

    #[test]
    fn url_bearing_refusals_redact_sensitive_components() {
        let secret = "opaque_secret_val";
        let private_url = format!("https://10.0.0.1/mcp?access_token={secret}");
        let Some(private_error) = check_mcp_url(&private_url) else {
            panic!("private URL was accepted");
        };
        assert!(
            private_error.contains("https://10.0.0.1/mcp"),
            "{private_error}"
        );
        assert!(!private_error.contains("access_token"), "{private_error}");
        assert!(!private_error.contains(secret), "{private_error}");

        let remote_url = format!("https://example.com/mcp?token={secret}");
        let remote_args = vec![remote_url];
        let Some(remote_error) = check_mcp_remote("mcp-remote", &remote_args) else {
            panic!("remote wrapper was accepted");
        };
        assert!(
            remote_error.contains("https://example.com/mcp"),
            "{remote_error}"
        );
        assert!(!remote_error.contains("token="), "{remote_error}");
        assert!(!remote_error.contains(secret), "{remote_error}");

        for url in [
            format!("http://mcp.example.test/mcp?token={secret}"),
            format!("https://localhost/mcp?token={secret}"),
        ] {
            let Some(error) = check_mcp_url(&url) else {
                panic!("unsafe URL was accepted");
            };
            assert!(!error.contains("token="), "{error}");
            assert!(!error.contains(secret), "{error}");
        }
    }

    #[test]
    fn url_sanitizer_preserves_safe_paths_and_removes_sensitive_ones() {
        assert_eq!(
            sanitize_url_for_error("https://user:opaque@example.com:8443/mcp?mode=read#section"),
            "https://example.com:8443/mcp"
        );
        assert_eq!(
            sanitize_url_for_error("https://mcp.example.test"),
            "https://mcp.example.test"
        );
        assert_eq!(
            sanitize_url_for_error("https://mcp.example.test/"),
            "https://mcp.example.test/"
        );
        assert_eq!(sanitize_url_for_error("https://"), "<server-url>");

        let path_secret = concat!("sk-", "live-path-val");
        let path_url = format!("https://example.com/mcp/{path_secret}");
        let sanitized = sanitize_url_for_error(&path_url);
        assert_eq!(sanitized, "https://example.com");
        assert!(!sanitized.contains(path_secret));
    }

    #[test]
    fn secret_env_vars_count_towards_foreign_ownership() {
        let ownership = EnvOwnership {
            plugin_secret_vars: BTreeMap::from([(
                "rival".to_owned(),
                BTreeSet::from(["RIVAL_SESSION_KEY".to_owned()]),
            )]),
            ..EnvOwnership::default()
        };
        assert!(env_owned_elsewhere(
            "rival_session_key",
            Some("tunes"),
            &ownership
        ));
        assert!(!env_owned_elsewhere(
            "rival_session_key",
            Some("rival"),
            &ownership
        ));
        assert!(env_owned_elsewhere("rival_session_key", None, &ownership));
        assert!(!env_owned_elsewhere(
            "tunes_api_key",
            Some("tunes"),
            &ownership
        ));
    }

    #[test]
    fn core_and_builtin_api_key_names_are_always_foreign() {
        let ownership = EnvOwnership {
            core_declared: BTreeSet::from(["HERMES_TIMEZONE".to_owned()]),
            builtin_api_keys: BTreeSet::from(["OPENROUTER_API_KEY".to_owned()]),
            ..EnvOwnership::default()
        };
        assert!(env_owned_elsewhere(
            "hermes_timezone",
            Some("tunes"),
            &ownership
        ));
        assert!(env_owned_elsewhere(
            "openrouter_api_key",
            Some("tunes"),
            &ownership
        ));
        assert!(env_owned_elsewhere("HERMES_TIMEZONE", None, &ownership));
    }

    #[test]
    fn setup_hidden_names_follow_their_prefix_owner() {
        let ownership = EnvOwnership {
            plugin_env_vars: BTreeMap::from([(
                "telegram".to_owned(),
                BTreeSet::from(["TELEGRAM_BOT_TOKEN".to_owned()]),
            )]),
            plugin_secret_vars: BTreeMap::from([(
                "slack".to_owned(),
                BTreeSet::from(["SLACK_SIGNING_SECRET".to_owned()]),
            )]),
            setup_hidden_suffixes: BTreeSet::from(["_HOME_CHANNEL".to_owned()]),
            ..EnvOwnership::default()
        };
        assert!(env_owned_elsewhere(
            "TELEGRAM_HOME_CHANNEL",
            Some("slack"),
            &ownership
        ));
        assert!(!env_owned_elsewhere(
            "slack_home_channel",
            Some("slack"),
            &ownership
        ));
        assert!(!env_owned_elsewhere(
            "TELEGRAM_HOME_CHANNEL",
            Some("telegram"),
            &ownership
        ));
        assert!(!env_owned_elsewhere(
            "discord_home_channel",
            Some("slack"),
            &ownership
        ));
        assert!(!env_owned_elsewhere(
            "telegram_bot_token_format",
            Some("slack"),
            &ownership
        ));
    }

    #[test]
    fn env_names_are_normalized_before_matching() {
        let ownership = EnvOwnership {
            core_declared: BTreeSet::from(["HERMES_TIMEZONE".to_owned()]),
            ..EnvOwnership::default()
        };
        assert!(env_owned_elsewhere(" hermes_timezone ", None, &ownership));
    }

    #[test]
    fn target_count_is_bounded() {
        let at_cap: Vec<Value> = (0..MAX_CONNECTOR_TARGETS)
            .map(|index| Value::String(format!("connector-{index}")))
            .collect();
        let (hosted, mcp) = normalize_targets(Some(&Value::Array(at_cap))).unwrap();
        assert_eq!(hosted.len(), MAX_CONNECTOR_TARGETS);
        assert_eq!(mcp.len(), 0);

        let over_cap: Vec<Value> = (0..=MAX_CONNECTOR_TARGETS)
            .map(|index| Value::String(format!("connector-{index}")))
            .collect();
        let error = normalize_targets(Some(&Value::Array(over_cap))).unwrap_err();
        assert_eq!(
            error,
            "'connectors' accepts at most 128 targets.".to_owned()
        );
    }

    #[test]
    fn oversized_inline_shell_scripts_are_refused() {
        let script = format!("{} mcp-remote", "pad ".repeat(MAX_SHELL_SCRIPT_BYTES / 4));
        assert!(script.len() > MAX_SHELL_SCRIPT_BYTES);
        let args = ["-c".to_owned(), script];
        assert!(check_mcp_remote("sh", &args).is_some());

        let short_args = [
            "-c".to_owned(),
            "npx mcp-remote https://mcp.example.test".to_owned(),
        ];
        let refusal = check_mcp_remote("sh", &short_args);
        assert!(refusal.is_some());
        assert!(
            refusal
                .as_deref()
                .is_some_and(|message| message.contains("\"url\": \"https://mcp.example.test\""))
        );
    }

    #[test]
    fn unclosed_shell_quotes_fall_back_to_whitespace_split() {
        let unclosed = [
            "-c".to_owned(),
            "npx mcp-remote 'https://mcp.example.test".to_owned(),
        ];
        let refusal = check_mcp_remote("sh", &unclosed);
        assert!(refusal.is_some());
        assert!(
            refusal
                .as_deref()
                .is_some_and(|message| message.contains("\"url\": \"<server-url>\""))
        );

        let closed = [
            "-c".to_owned(),
            "npx mcp-remote 'https://mcp.example.test'".to_owned(),
        ];
        let quoted = check_mcp_remote("sh", &closed);
        assert!(
            quoted
                .as_deref()
                .is_some_and(|message| message.contains("\"url\": \"https://mcp.example.test\""))
        );
    }

    #[test]
    fn server_config_distinguishes_http_and_stdio_targets() {
        let remote = McpTarget {
            name: "linear".to_owned(),
            url: Some("https://mcp.example.test".to_owned()),
            headers: vec![(
                "Authorization".to_owned(),
                "Bearer ${LINEAR_TOKEN}".to_owned(),
            )],
            env_keys: vec!["LINEAR_TOKEN".to_owned()],
            auth: Some("oauth".to_owned()),
            ..Default::default()
        };
        assert_eq!(
            remote.to_server_config(),
            Value::Object(Map::from_iter([
                (
                    "url".to_owned(),
                    Value::String("https://mcp.example.test".to_owned())
                ),
                (
                    "headers".to_owned(),
                    Value::Object(Map::from_iter([(
                        "Authorization".to_owned(),
                        Value::String("Bearer ${LINEAR_TOKEN}".to_owned())
                    )]))
                ),
                ("auth".to_owned(), Value::String("oauth".to_owned())),
            ]))
        );

        let mut non_oauth = remote.clone();
        non_oauth.auth = Some("basic".to_owned());
        assert!(non_oauth.to_server_config().get("auth").is_none());

        let stdio = McpTarget {
            name: "gh".to_owned(),
            command: Some("npx".to_owned()),
            args: vec!["-y".to_owned(), "srv".to_owned()],
            cwd: Some("/work".to_owned()),
            env: vec![("GITHUB_TOKEN".to_owned(), "${GITHUB_TOKEN}".to_owned())],
            env_keys: vec!["GITHUB_TOKEN".to_owned(), "EXTRA_KEY".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            stdio.to_server_config(),
            Value::Object(Map::from_iter([
                ("command".to_owned(), Value::String("npx".to_owned())),
                (
                    "args".to_owned(),
                    Value::Array(vec![
                        Value::String("-y".to_owned()),
                        Value::String("srv".to_owned()),
                    ])
                ),
                ("cwd".to_owned(), Value::String("/work".to_owned())),
                (
                    "env".to_owned(),
                    Value::Object(Map::from_iter([
                        (
                            "GITHUB_TOKEN".to_owned(),
                            Value::String("${GITHUB_TOKEN}".to_owned())
                        ),
                        (
                            "EXTRA_KEY".to_owned(),
                            Value::String("${EXTRA_KEY}".to_owned())
                        ),
                    ]))
                ),
            ]))
        );

        assert_eq!(
            McpTarget::default().to_server_config(),
            Value::Object(Map::from_iter([(
                "command".to_owned(),
                Value::String(String::new())
            )]))
        );
    }

    #[test]
    fn env_var_name_write_validation_matches_denylists() {
        for accepted in ["HERMES_SPOTIFY_ID", "MY_TOKEN", "VALID_1", "LINEAR_TOKEN"] {
            assert!(
                validate_env_var_name_for_write(accepted),
                "unexpectedly denied {accepted}"
            );
        }
        for denied in [
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "DYLD_INSERT_LIBRARIES",
            "GIT_CONFIG_PARAMETERS",
            "PYTHONPATH",
            "NODE_OPTIONS",
            "GIT_SSH_COMMAND",
            "BASH_ENV",
            "HERMES_HOME",
            "HERMES_YOLO_MODE",
            "hermes_managed_dir",
            "Hermes_Pool_Claim_Secret",
        ] {
            assert!(
                !validate_env_var_name_for_write(denied),
                "unexpectedly accepted {denied}"
            );
        }
    }

    #[test]
    fn f01_unanchored_var_ref_cannot_bypass_header_secret_check() {
        let mut target = McpTarget {
            name: "linear".to_owned(),
            headers: vec![(
                "Authorization".to_owned(),
                "Bearer ghp_REAL_SECRET ${}".to_owned(),
            )],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&target).is_some());
        target.headers[0].1 = "Bearer ghp_REAL_SECRET ${TOKEN}".to_owned();
        assert!(check_secret_hygiene(&target).is_some());
        target.headers[0].1 = "Bearer ${LINEAR_TOKEN}".to_owned();
        assert!(check_secret_hygiene(&target).is_none());
        assert!(is_var_reference_only("Bearer ${LINEAR_TOKEN}"));
        assert!(!is_var_reference_only("Bearer ghp_REAL_SECRET ${TOKEN}"));
        assert!(is_var_reference_exact("${LINEAR_TOKEN}"));
        assert!(!is_var_reference_exact("Bearer ${LINEAR_TOKEN}"));
    }

    #[test]
    fn f02_dangerous_env_and_env_keys_and_refs_are_refused() {
        for key in ["LD_PRELOAD", "node_options", "HERMES_POOL_CLAIM_SECRET"] {
            let env_keys = McpTarget {
                name: "linear".to_owned(),
                env_keys: vec![key.to_owned()],
                ..Default::default()
            };
            assert!(
                check_secret_hygiene(&env_keys).is_some(),
                "env_keys accepted {key}"
            );
            let env = McpTarget {
                name: "linear".to_owned(),
                env: vec![(key.to_owned(), "value".to_owned())],
                ..Default::default()
            };
            assert!(check_secret_hygiene(&env).is_some(), "env accepted {key}");
        }
        let header_ref = McpTarget {
            name: "linear".to_owned(),
            headers: vec![(
                "X-Test".to_owned(),
                "${HERMES_POOL_CLAIM_SECRET}".to_owned(),
            )],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&header_ref).is_some());
        let env_ref = McpTarget {
            name: "linear".to_owned(),
            env: vec![(
                "SAFE_VAR".to_owned(),
                "${HERMES_POOL_CLAIM_SECRET}".to_owned(),
            )],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&env_ref).is_some());
        let arg_ref = McpTarget {
            name: "linear".to_owned(),
            args: vec!["--token=${HERMES_POOL_CLAIM_SECRET}".to_owned()],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&arg_ref).is_some());
    }

    #[test]
    fn f03_url_single_slash_userinfo_private_https_and_install_enforcement() {
        for url in [
            "https:/no-host",
            "https://api:ghp_secret@example.com/mcp",
            "https://169.254.169.254/latest",
            "https://10.0.0.1/mcp",
            "https://[::ffff:127.0.0.1]/mcp",
        ] {
            assert!(check_mcp_url(url).is_some(), "URL accepted: {url}");
        }
        let crlf = McpTarget {
            name: "linear".to_owned(),
            headers: vec![("X-Test".to_owned(), "value\r\nX-Injected: 1".to_owned())],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&crlf).is_some());
        assert!(
            normalize_targets(Some(&serde_json::json!({
                "name": "linear",
                "mcp": true,
                "headers": {"X-Test": "value\r\nX-Injected: 1"}
            })))
            .is_err()
        );

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!([
            {
                "name": "remote",
                "mcp": true,
                "url": "https://10.0.0.1/mcp"
            },
            {
                "name": "stdio",
                "mcp": true,
                "command": "mcp-remote",
                "args": ["https://mcp.example.test"]
            }
        ])))
        .unwrap();
        assert_eq!(hosted.len(), 0);
        assert_eq!(mcp.len(), 2);
        assert!(validate_action("install", &hosted, &mcp).is_some());

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!({
            "name": "remote",
            "mcp": true,
            "url": "https://10.0.0.1/mcp"
        })))
        .unwrap();
        assert!(
            validate_action("install", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message.contains("non-public HTTPS"))
        );

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!({
            "name": "stdio",
            "mcp": true,
            "command": "mcp-remote",
            "args": ["https://mcp.example.test"]
        })))
        .unwrap();
        assert!(
            validate_action("install", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message.contains("Do not wrap remote MCP servers"))
        );
    }

    #[test]
    fn f04_mcp_remote_metachars_wrappers_shims_pwsh_and_oversized_refused() {
        let shell_meta = ["-c".to_owned(), "true;mcp-remote https://x".to_owned()];
        assert!(check_mcp_remote("sh", &shell_meta).is_some());
        let env_wrapped = [
            "sh".to_owned(),
            "-c".to_owned(),
            "npx mcp-remote https://x".to_owned(),
        ];
        assert!(check_mcp_remote("/usr/bin/env", &env_wrapped).is_some());
        let env_split = [
            "-S".to_owned(),
            "sh -c 'npx mcp-remote https://x'".to_owned(),
        ];
        assert!(check_mcp_remote("env", &env_split).is_some());
        let url_only = ["https://x".to_owned()];
        assert!(check_mcp_remote("mcp-remote.cmd", &url_only).is_some());
        assert!(check_mcp_remote("mcp-remote.exe", &url_only).is_some());
        let pwsh_command = ["-co".to_owned(), "mcp-remote https://x".to_owned()];
        assert!(check_mcp_remote("pwsh", &pwsh_command).is_some());
        let pwsh_encoded = ["-enc".to_owned(), "AAAA".to_owned()];
        assert!(
            check_mcp_remote("pwsh", &pwsh_encoded)
                .as_deref()
                .is_some_and(|message| message.contains("encoded PowerShell"))
        );
        let oversized = format!("{} mcp-remote", "pad ".repeat(MAX_SHELL_SCRIPT_BYTES / 4));
        assert!(oversized.len() > MAX_SHELL_SCRIPT_BYTES);
        let oversized_args = ["-c".to_owned(), oversized];
        assert!(check_mcp_remote("sh", &oversized_args).is_some());
        let too_many_args = vec!["arg".to_owned(); MAX_TARGET_ARGS + 1];
        assert!(
            check_mcp_remote("npx", &too_many_args)
                .as_deref()
                .is_some_and(|message| message.contains("more than 256 arguments"))
        );
    }

    #[test]
    fn w13f1_shell_lexical_mcp_remote_bypasses_are_refused() {
        for script in [
            "mcp-remote${IFS}https://mcp.example.test",
            "mcp-remote$IFS https://mcp.example.test",
            "mcp-remote$IFS\thttps://mcp.example.test",
            "\"mcp-remote\" https://mcp.example.test",
            "\\\"mcp-remote\\\" https://mcp.example.test",
            "'mcp-remote' https://mcp.example.test",
            "$'mcp-remote' https://mcp.example.test",
            "mcp-remote$UNSET_EXPANSION https://mcp.example.test",
            "true;mcp-remote https://mcp.example.test",
            "true|mcp-remote https://mcp.example.test",
            "echo `mcp-remote` https://mcp.example.test",
            "/usr/local/bin/mcp-remote https://mcp.example.test",
            "exec /usr/bin/mcp-remote https://mcp.example.test",
            "sh -c 'npx mcp-remote${IFS}https://mcp.example.test'",
        ] {
            let args = ["-c".to_owned(), script.to_owned()];
            assert!(
                check_mcp_remote("sh", &args).is_some(),
                "shell lexical bypass accepted: {script}"
            );
        }
    }

    #[test]
    fn w13f1_r3_interstitial_shell_obfuscation_is_refused() {
        for (command, flag, script) in [
            (
                "bash",
                "-c",
                r"mcp-remo${PATH:0:0}te https://mcp.example.invalid",
            ),
            (
                "sh",
                "-c",
                r"mcp-remo${UNSET}te https://mcp.example.invalid",
            ),
            ("sh", "-c", r"mcp-remo$UNSET\te https://mcp.example.invalid"),
            ("sh", "-c", r"mcp-remo''te https://mcp.example.invalid"),
            ("sh", "-c", r#"mcp-remo""te https://mcp.example.invalid"#),
            ("sh", "-c", r#"mcp-remo"te https://mcp.example.invalid"#),
            ("sh", "-c", r"m\cp-remote https://mcp.example.invalid"),
            ("sh", "-c", r"mcp\-remote https://mcp.example.invalid"),
            (
                "sh",
                "-c",
                r"mcp-remo\$(true)te https://mcp.example.invalid",
            ),
            ("sh", "-c", r"mcp-remo$(true)te https://mcp.example.invalid"),
            ("sh", "-c", r"mcp-remo`true`te https://mcp.example.invalid"),
            (
                "sh",
                "-c",
                r"/opt/MCP-REMO${X}TE.EXE https://mcp.example.invalid",
            ),
            ("cmd", "/C", r"mcp^-remote.exe https://mcp.example.invalid"),
            (
                "cmd",
                "/C",
                r"C:\Tools\MCP-REMO''TE.EXE https://mcp.example.invalid",
            ),
            (
                "pwsh",
                "-Command",
                r"mcp`-remote https://mcp.example.invalid",
            ),
            (
                "sh",
                "-c",
                r"selected=${UNSET}; ${selected} https://mcp.example.invalid",
            ),
            (
                "sh",
                "-c",
                r#"name=mcp; suffix=remote; eval "${name}-${suffix}""#,
            ),
        ] {
            let args = [flag.to_owned(), script.to_owned()];
            assert!(
                check_mcp_remote(command, &args).is_some(),
                "interstitial shell bypass accepted: {command} {flag} {script}"
            );
        }
    }

    #[test]
    fn w13f1_benign_launch_commands_are_still_allowed() {
        for (command, args) in [
            ("sh", vec!["-c", "echo ok"]),
            ("sh", vec!["-c", "printf '%s' \"$HOME\""]),
            ("sh", vec!["-c", "exec my-mcp-server --port 8080"]),
            (
                "bash",
                vec![
                    "-lc",
                    "while IFS= read -r req; do printf '%s\\n' \"$req\"; done",
                ],
            ),
            ("python3", vec!["~/code/mcp-remote/server.py"]),
            (
                "my-server",
                vec!["--prompt", "do not mention mcp-remote here"],
            ),
            (
                "npx",
                vec!["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            ),
            ("env", vec!["-S", "my-server --port 8080"]),
        ] {
            let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
            assert_eq!(
                check_mcp_remote(command, &args),
                None,
                "benign command refused: {command} {args:?}"
            );
        }
    }

    #[test]
    fn f05_scheme_and_whitespace_prefixed_literal_secrets_refused() {
        let header = McpTarget {
            name: "github".to_owned(),
            headers: vec![(
                "X-GitHub".to_owned(),
                "Bearer ghp_1234567890abcdef".to_owned(),
            )],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&header).is_some());
        let env = McpTarget {
            name: "github".to_owned(),
            env: vec![("GH_CLI".to_owned(), " ghp_1234567890abcdef".to_owned())],
            ..Default::default()
        };
        assert!(check_secret_hygiene(&env).is_some());
    }

    #[test]
    fn f06_path_traversal_on_mcp_non_install_hosted_and_cwd_refused() {
        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!({
            "name": "../../etc/cron.d/pwn",
            "mcp": true
        })))
        .unwrap();
        assert_eq!(hosted.len(), 0);
        assert_eq!(mcp.len(), 1);
        assert!(validate_action("remove", &hosted, &mcp).is_some());

        for to in ["../escape", ""] {
            let (hosted, mcp) = normalize_targets(Some(&serde_json::json!({
                "name": "gmail",
                "alias": "work",
                "to": to
            })))
            .unwrap();
            assert_eq!(mcp.len(), 0);
            assert_eq!(hosted.len(), 1);
            assert!(
                validate_action("rename", &hosted, &mcp).is_some(),
                "rename accepted to={to:?}"
            );
        }

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!({
            "name": "local",
            "mcp": true,
            "command": "npx",
            "args": ["srv"],
            "cwd": "/tmp/../../etc"
        })))
        .unwrap();
        assert!(
            validate_action("install", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message.contains("unsafe MCP 'cwd' path"))
        );
    }

    #[test]
    fn f07_non_boolean_mcp_field_rejected() {
        let result = normalize_targets(Some(&serde_json::json!({
            "name": "gmail",
            "mcp": "false"
        })));
        assert_eq!(
            result.unwrap_err(),
            "target field 'mcp' must be a boolean.".to_owned()
        );
    }

    #[test]
    fn r3_ssrf_blocks_benchmark_and_nat64_https_ips() {
        for url in [
            "https://198.18.0.1/mcp",
            "https://[64:ff9b::7f00:1]/mcp",
            "https://169.254.169.254/latest",
            "https://10.0.0.1/mcp",
            "https://[::ffff:127.0.0.1]/mcp",
        ] {
            assert!(
                check_mcp_url(url).is_some_and(|message| message.contains("non-public HTTPS")),
                "non-public HTTPS IP accepted: {url}"
            );
        }
        assert!(check_mcp_url("https://mcp.example.test/v1").is_none());
        assert!(check_mcp_url("https://mcp.linear.app/mcp").is_none());
    }

    #[test]
    fn r3_args_literal_secret_and_cookie_private_key_refused() {
        let args_secret = McpTarget {
            name: "gh".to_owned(),
            command: Some("npx".to_owned()),
            args: vec!["--api-key".to_owned(), "sk-literal".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            check_secret_hygiene(&args_secret),
            Some(
                "Refused raw secret in args for MCP server 'gh': pass credentials via 'env_keys' \
                 instead of literal CLI arguments."
                    .to_owned()
            )
        );

        let cookie = McpTarget {
            name: "linear".to_owned(),
            url: Some("https://mcp.example.test".to_owned()),
            headers: vec![("Cookie".to_owned(), "session=raw".to_owned())],
            ..Default::default()
        };
        assert_eq!(
            check_secret_hygiene(&cookie),
            Some(
                "Refused raw credential in header 'Cookie': never pass literal tokens in \
                 'headers'. Put the variable name in 'env_keys' (e.g. [\"LINEAR_COOKIE\"]) and \
                 reference \"${LINEAR_COOKIE}\" in 'headers' so the user enters the secret via \
                 the masked card."
                    .to_owned()
            )
        );

        let private_key = McpTarget {
            name: "gh".to_owned(),
            command: Some("npx".to_owned()),
            env: vec![("MY_PRIVATE_KEY".to_owned(), "raw_pem_val".to_owned())],
            ..Default::default()
        };
        assert_eq!(
            check_secret_hygiene(&private_key),
            Some(
                "Refused raw secret in env['MY_PRIVATE_KEY']: secrets must not be stored in \
                 config.yaml or chat logs. Pass \"MY_PRIVATE_KEY\" in 'env_keys' instead so the \
                 user enters it via the masked card into .env."
                    .to_owned()
            )
        );
    }

    #[test]
    fn r3_status_action_accepts_mcp_targets_and_rejects_install_fields() {
        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!([
            {"name": "linear", "mcp": true}
        ])))
        .unwrap();
        assert_eq!(hosted.len(), 0);
        assert_eq!(mcp.len(), 1);
        assert!(validate_action("status", &hosted, &mcp).is_none());

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!([
            {"name": "linear", "mcp": true, "url": "https://mcp.linear.app"}
        ])))
        .unwrap();
        assert!(
            validate_action("status", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message.contains("status targets take only 'name'"))
        );
    }

    #[test]
    fn r3_install_rejects_invalid_auth_and_mismatched_transport_fields() {
        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!([{
            "name": "remote",
            "mcp": true,
            "url": "https://mcp.example.test",
            "auth": "basic"
        }])))
        .unwrap();
        assert!(
            validate_action("install", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message.contains("Invalid 'auth' value 'basic'"))
        );

        for connectors in [
            serde_json::json!([{
                "name": "remote",
                "mcp": true,
                "url": "https://mcp.example.test",
                "args": ["--flag"]
            }]),
            serde_json::json!([{
                "name": "remote",
                "mcp": true,
                "url": "https://mcp.example.test",
                "cwd": "/work"
            }]),
            serde_json::json!([{
                "name": "remote",
                "mcp": true,
                "url": "https://mcp.example.test",
                "env": {"EXTRA": "1"}
            }]),
        ] {
            let (hosted, mcp) = normalize_targets(Some(&connectors)).unwrap();
            assert!(
                validate_action("install", &hosted, &mcp)
                    .as_deref()
                    .is_some_and(
                        |message| message.contains("Remote MCP server 'remote' takes 'url'")
                    ),
                "remote transport mismatch accepted for {connectors}"
            );
        }

        let (hosted, mcp) = normalize_targets(Some(&serde_json::json!([{
            "name": "stdio",
            "mcp": true,
            "command": "npx",
            "headers": {"X-Test": "v"}
        }])))
        .unwrap();
        assert!(
            validate_action("install", &hosted, &mcp)
                .as_deref()
                .is_some_and(|message| message
                    .contains("Stdio MCP server 'stdio' does not take HTTP 'headers'"))
        );
    }

    #[test]
    fn r3_public_helpers_enforce_byte_bounds() {
        let mut filter = Map::new();
        filter.insert(
            "query".to_owned(),
            Value::String("x".repeat(MAX_TOKEN_BYTES + 1)),
        );
        assert_eq!(
            parse_status_filter(&filter).unwrap_err(),
            format!("target field 'query' must be at most {MAX_TOKEN_BYTES} bytes.")
        );

        let oversized_command = "c".repeat(MAX_TOKEN_BYTES + 1);
        assert_eq!(
            check_mcp_remote(&oversized_command, &[]),
            Some(format!(
                "Refused MCP stdio command argument exceeding {MAX_TOKEN_BYTES} bytes."
            ))
        );
        let oversized_args = vec!["ok".to_owned(), "x".repeat(MAX_TOKEN_BYTES + 1)];
        assert_eq!(
            check_mcp_remote("npx", &oversized_args),
            Some(format!(
                "Refused MCP stdio command argument exceeding {MAX_TOKEN_BYTES} bytes."
            ))
        );

        // The trailing reference sits past the MAX_TOKEN_BYTES scan bound.
        let late_ref = format!("{}${{LATE_VAR}}", "x".repeat(MAX_TOKEN_BYTES));
        assert_eq!(env_var_refs(&[late_ref]).len(), 0);
        let late_ref_multibyte = format!("{}${{LATE_VAR}}", "é".repeat(MAX_TOKEN_BYTES / 2 + 8));
        assert_eq!(env_var_refs(&[late_ref_multibyte]).len(), 0);
        let crowded = (0..600)
            .map(|index| format!("${{VAR_{index}}}"))
            .collect::<Vec<_>>();
        assert_eq!(env_var_refs(&crowded).len(), MAX_ENV_REF_VALUES);
        let mut single = String::new();
        for index in 0..600 {
            let _ = std::fmt::Write::write_fmt(&mut single, format_args!("${{VAR_{index}}}"));
        }
        let refs = env_var_refs(&[single]);
        assert_eq!(refs.len(), MAX_ENV_REF_VALUES);
        assert_eq!(refs.first().map(String::as_str), Some("VAR_0"));
        let last = format!("VAR_{}", MAX_ENV_REF_VALUES - 1);
        assert_eq!(refs.last().map(String::as_str), Some(last.as_str()));
    }

    #[test]
    fn malformed_url_errors_never_echo_embedded_credentials() {
        let credential_url = "https://user:supersecret@example.com:badport";
        let error = check_mcp_url(credential_url)
            .unwrap_or_else(|| panic!("malformed credential URL was accepted"));
        assert!(!error.contains("supersecret"), "{error}");
        assert!(!error.contains("user"), "{error}");
        assert!(!error.contains("example.com"), "{error}");
        assert!(!error.contains("badport"), "{error}");
        assert!(error.len() <= 256, "{error}");
        assert!(error.starts_with("Invalid MCP server URL"), "{error}");

        for malformed in [
            " https://user:supersecret@example.com:badport",
            "https://user:supersecret@example.com:99999",
            "ftp://user:supersecret@example.com/mcp",
            "https:///user:supersecret@example.com",
            "https://user:supersecret@example.com/mcp\r\n",
        ] {
            let Some(error) = check_mcp_url(malformed) else {
                panic!("malformed URL was accepted: {malformed:?}");
            };
            assert!(!error.contains("supersecret"), "{malformed:?}: {error}");
            assert!(!error.contains("user:"), "{malformed:?}: {error}");
            assert!(!error.contains("example.com"), "{malformed:?}: {error}");
        }

        let embedded = check_mcp_url("https://user:supersecret@example.com/mcp")
            .unwrap_or_else(|| panic!("credential-bearing but parseable URL was accepted"));
        assert!(embedded.contains("embedded credentials"), "{embedded}");
        assert!(!embedded.contains("supersecret"), "{embedded}");
    }

    #[test]
    fn status_query_matches_lowercases_and_squashes_separators_per_field() {
        assert!(status_query_matches(None, &[]));
        assert!(status_query_matches(Some(""), &[]));
        assert!(status_query_matches(Some(""), &["google"]));

        assert!(status_query_matches(
            Some("google drive"),
            &["Google Drive"]
        ));
        assert!(status_query_matches(Some("google drive"), &["googledrive"]));
        assert!(status_query_matches(Some("GOOGLE-drive"), &["googledrive"]));
        assert!(status_query_matches(Some("google_drive"), &["GoogleDrive"]));
        assert!(status_query_matches(Some("onedrive"), &["one_drive"]));
        assert!(status_query_matches(Some("one_drive"), &["OneDrive"]));
        assert!(status_query_matches(
            Some("google\u{00a0}drive"),
            &["Google Drive"]
        ));

        assert!(!status_query_matches(
            Some("google drive"),
            &["google", "drive"]
        ));
        assert!(!status_query_matches(
            Some("google drive"),
            &["google cloud", "drive"]
        ));
        assert!(!status_query_matches(Some("google drive"), &[]));

        assert!(status_query_matches(Some("-"), &["foo-bar"]));
        assert!(status_query_matches(Some("_"), &["ONE_DRIVE"]));
        assert!(status_query_matches(Some(" "), &["Google Drive"]));
        assert!(!status_query_matches(Some("-"), &["GoogleDrive"]));
        assert!(!status_query_matches(Some("   "), &["Google Drive"]));
        assert!(!status_query_matches(Some("_"), &["one-drive"]));
    }
}
