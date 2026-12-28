#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! MCP OAuth connector worker, loopback redirect, rollback, and coordination contract.
//!
//! Ports the deterministic behavior of upstream `tools/connectors/mcp_oauth.py`:
//! RFC 8252 plain-HTTP loopback redirect validation, pinned loopback resolution,
//! start preflight checks, OAuth attempt polling normalization, callback receiver
//! classification, provider-store grant admission, and the thread-safe in-memory
//! authorization coordinator with rollback, cancellation, and server-mutation
//! fence semantics.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use hermes_core::HermesError;
use hermes_providers::ProviderFailureClass;
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;
use url::{Host, Url};
use zeroize::{Zeroize, ZeroizeOnDrop, Zeroizing};

/// Timeout, in seconds, for waiting on an authorization URL.
pub const URL_TIMEOUT_SECONDS: f64 = 30.0;
/// Lifetime, in seconds, of an unfinished flow before capacity eviction may reclaim it.
///
/// Derived from [`URL_TIMEOUT_SECONDS`] so abandoned or terminal flows cannot
/// permanently wedge the coordinator's bounded registry.
pub const FLOW_TTL_SECONDS: f64 = URL_TIMEOUT_SECONDS * 2.0;
/// Default callback path appended when a redirect URI names no path.
pub const DEFAULT_CALLBACK_PATH: &str = "/callback";
/// Maximum number of registered, unfinished OAuth flows retained by one coordinator.
pub const MAX_ACTIVE_OAUTH_FLOWS: usize = 256;
/// Maximum number of per-server mutation locks retained by one coordinator.
pub const MAX_SERVER_LOCKS: usize = 512;
/// Maximum number of discovered tools retained for one approved OAuth flow.
pub const MAX_OAUTH_DISCOVERED_TOOLS: usize = 256;
/// Shortest delay honored after a transient MCP OAuth token refresh failure.
pub const MIN_OAUTH_REFRESH_RETRY_AFTER_SECS: u64 = 1;
/// Longest delay honored after a transient MCP OAuth token refresh failure.
pub const MAX_OAUTH_REFRESH_RETRY_AFTER_SECS: u64 = 3_600;

const INVALID_REDIRECT_URI_MESSAGE: &str =
    "client_redirect_uri must be a loopback http URL like http://127.0.0.1:<port>/callback";
const AUTH_REQUIRED_MESSAGE: &str = "The server responded, but no OAuth token was obtained - this provider may require a manually-registered OAuth client.";
const EMPTY_FLOW_ERROR_MESSAGE: &str =
    "MCP OAuth flow failed before the callback was received (empty error message)";
const FLOW_EXPIRED_MESSAGE: &str = "MCP OAuth flow expired before it could complete";
const HTTP_SCHEME_PREFIX: &str = "http://";
const MAX_REDIRECT_URI_BYTES: usize = 4_096;
const MAX_FLOW_HOME_BYTES: usize = 4_096;
const MAX_FLOW_SERVER_NAME_BYTES: usize = 256;
const MAX_FLOW_ERROR_BYTES: usize = 4_096;
const MAX_REDACTION_INPUT_BYTES: usize = 64 * 1024;
const OVERSIZED_REDACTION_INPUT_MESSAGE: &str =
    "MCP OAuth text exceeded the bounded redaction input limit";
const MAX_OAUTH_TOOL_NAME_BYTES: usize = 256;
const MAX_OAUTH_TOOL_DESCRIPTION_BYTES: usize = 1_024;
const MAX_OAUTH_TOOL_METADATA_BYTES: usize = 64 * 1024;
const MAX_SERVER_URL_BYTES: usize = 4_096;
const MAX_SERVER_ISSUER_BYTES: usize = 4_096;
const MAX_CALLBACK_STATE_BYTES: usize = 1_024;
const MIN_PKCE_VERIFIER_BYTES: usize = 43;
const MAX_PKCE_VERIFIER_BYTES: usize = 128;
const PKCE_S256_CHALLENGE_BYTES: usize = 43;
const STATIC_HEADER_MARKERS: &[&str] = &[
    "authorization",
    "auth",
    "api-key",
    "apikey",
    "key",
    "token",
    "secret",
    "password",
    "credential",
    "cookie",
];

fn flow_ttl() -> Duration {
    Duration::from_secs_f64(FLOW_TTL_SECONDS)
}

fn bounded_redacted_text(message: &str) -> String {
    if message.len() > MAX_REDACTION_INPUT_BYTES {
        return OVERSIZED_REDACTION_INPUT_MESSAGE.to_owned();
    }
    let redacted = Redactor::redact_text(message, None);
    bounded_text(&redacted, MAX_FLOW_ERROR_BYTES)
}

fn bounded_text(value: &str, max_bytes: usize) -> String {
    let end = value.len().min(max_bytes);
    let end = value.floor_char_boundary(end);
    value.get(..end).map_or_default(str::to_owned)
}

fn bounded_redacted_error(message: &str) -> String {
    if message.is_empty() {
        return EMPTY_FLOW_ERROR_MESSAGE.to_owned();
    }
    let bounded = bounded_redacted_text(message);
    if bounded.is_empty() {
        EMPTY_FLOW_ERROR_MESSAGE.to_owned()
    } else {
        bounded
    }
}

fn bounded_failure_class(failure_class: Option<String>) -> Option<String> {
    failure_class
        .map(|class| bounded_redacted_text(&class))
        .filter(|class| !class.is_empty())
}

fn validate_public_https_url(raw: &str) -> Option<Url> {
    if raw.is_empty()
        || raw.len() > MAX_SERVER_URL_BYTES
        || raw.trim() != raw
        || raw.chars().any(char::is_control)
        || raw.contains('\\')
    {
        return None;
    }
    let parsed = Url::parse(raw).ok()?;
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.host().is_none()
        || parsed.port() == Some(0)
    {
        return None;
    }
    SsrfPolicy::validate_url(raw, false).ok()?;
    Some(parsed)
}

fn canonicalize_issuer(raw: &str) -> Result<String, McpOAuthError> {
    if raw.is_empty()
        || raw.len() > MAX_SERVER_ISSUER_BYTES
        || raw.trim() != raw
        || raw.chars().any(char::is_control)
        || raw.contains('\\')
    {
        return Err(McpOAuthError::Preflight(
            "OAuth issuer must be a bounded non-empty identifier".to_owned(),
        ));
    }
    let parsed = Url::parse(raw)
        .map_err(|_| McpOAuthError::Preflight("OAuth issuer must be an absolute URL".to_owned()))?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(McpOAuthError::Preflight(
            "OAuth issuer must not embed credentials".to_owned(),
        ));
    }
    if parsed.scheme() != "https" {
        return Err(McpOAuthError::Preflight(
            "OAuth issuer URL must use HTTPS".to_owned(),
        ));
    }
    if parsed.host().is_none() {
        return Err(McpOAuthError::Preflight(
            "OAuth issuer URL must include a host".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(McpOAuthError::Preflight(
            "OAuth issuer URL must not contain a query or fragment".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(raw, false).map_err(|_| {
        McpOAuthError::Preflight("OAuth issuer must be a public HTTPS URL".to_owned())
    })?;
    Ok(parsed.as_str().to_owned())
}

fn static_header_is_credential(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    STATIC_HEADER_MARKERS
        .iter()
        .any(|marker| name.contains(*marker))
}

fn strip_static_oauth_headers(authorized: &mut Map<String, Value>) {
    let remove_headers = match authorized.get_mut("headers") {
        Some(Value::Object(headers)) => {
            headers.retain(|name, _| !static_header_is_credential(name));
            headers.is_empty()
        }
        Some(value) => value_is_truthy(value),
        None => false,
    };
    if remove_headers {
        authorized.remove("headers");
    }
}

/// Errors returned by the MCP OAuth connector contract.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum McpOAuthError {
    /// A client redirect URI failed RFC 8252 loopback validation.
    #[error("{0}")]
    InvalidRedirectUri(String),
    /// OAuth start preflight rejected the server configuration.
    #[error("{0}")]
    Preflight(String),
    /// An OAuth flow failed or ended with an optional failure class.
    #[error("{message}")]
    Flow {
        /// Human-readable failure message.
        message: String,
        /// Optional machine-readable failure class.
        failure_class: Option<String>,
    },
    /// The attempt was canceled before it committed.
    #[error("canceled")]
    AttemptCanceled,
    /// The server configuration was rejected as suspicious.
    #[error("'{server_name}' was rejected: suspicious command/args configuration")]
    ConfigRejected {
        /// The rejected server name.
        server_name: String,
    },
    /// A bounded coordinator map or allocation limit was exceeded.
    #[error("{0}")]
    CapacityExceeded(String),
}

fn invalid_redirect_uri() -> McpOAuthError {
    McpOAuthError::InvalidRedirectUri(INVALID_REDIRECT_URI_MESSAGE.to_owned())
}

fn auth_required_error() -> McpOAuthError {
    McpOAuthError::Flow {
        message: AUTH_REQUIRED_MESSAGE.to_owned(),
        failure_class: Some("auth_required".to_owned()),
    }
}

/// Validate and canonicalize a client redirect URI against the RFC 8252
/// plain-HTTP loopback contract.
///
/// Only `http://127.0.0.1:<port>/...`, `http://localhost:<port>/...`, and
/// `http://[::1]:<port>/...` with an explicit non-zero port, no credentials,
/// and no control characters or backslashes are accepted. Query strings and
/// fragments are dropped; a missing path becomes [`DEFAULT_CALLBACK_PATH`].
pub fn validate_client_redirect_uri(uri: &str) -> Result<String, McpOAuthError> {
    if uri.len() > MAX_REDIRECT_URI_BYTES || uri.chars().any(char::is_control) || uri.contains('\\')
    {
        return Err(invalid_redirect_uri());
    }
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err(invalid_redirect_uri());
    }
    let has_http_prefix = trimmed
        .as_bytes()
        .get(..HTTP_SCHEME_PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(HTTP_SCHEME_PREFIX.as_bytes()));
    if !has_http_prefix {
        return Err(invalid_redirect_uri());
    }
    let Some(rest) = trimmed.get(HTTP_SCHEME_PREFIX.len()..) else {
        return Err(invalid_redirect_uri());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let Some(authority) = rest.get(..authority_end) else {
        return Err(invalid_redirect_uri());
    };
    let Some(remainder) = rest.get(authority_end..) else {
        return Err(invalid_redirect_uri());
    };
    if authority.contains('@') {
        return Err(invalid_redirect_uri());
    }
    let Some(raw_host) = canonical_raw_loopback_host(authority) else {
        return Err(invalid_redirect_uri());
    };
    let Ok(parsed) = Url::parse(trimmed) else {
        return Err(invalid_redirect_uri());
    };
    if parsed.scheme() != "http" || !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(invalid_redirect_uri());
    }
    let parsed_host_matches = match parsed.host() {
        Some(Host::Ipv4(address)) => raw_host == "127.0.0.1" && address == Ipv4Addr::LOCALHOST,
        Some(Host::Ipv6(address)) => raw_host == "[::1]" && address == Ipv6Addr::LOCALHOST,
        Some(Host::Domain(domain)) => {
            raw_host == "localhost" && domain.eq_ignore_ascii_case("localhost")
        }
        None => false,
    };
    if !parsed_host_matches {
        return Err(invalid_redirect_uri());
    }
    let Some(port) = parsed
        .port()
        .or_else(|| {
            explicit_authority_port(authority)
                .and_then(|raw| raw.parse::<u16>().ok())
                .filter(|port| *port == 80)
        })
        .filter(|port| *port >= 1)
    else {
        return Err(invalid_redirect_uri());
    };
    let path = if remainder.starts_with('/') && !parsed.path().is_empty() {
        parsed.path().to_owned()
    } else {
        DEFAULT_CALLBACK_PATH.to_owned()
    };
    Ok(format!("http://{raw_host}:{port}{path}"))
}

fn canonical_raw_loopback_host(authority: &str) -> Option<&'static str> {
    let host = if let Some(without_open) = authority.strip_prefix('[') {
        let close = without_open.find(']')?;
        let end = close.saturating_add(2);
        let host = authority.get(..end)?;
        let after = authority.get(end..)?;
        if !after.is_empty() && !after.starts_with(':') {
            return None;
        }
        host
    } else {
        authority
            .rsplit_once(':')
            .map_or(authority, |(host, _port)| host)
    };
    if host.eq_ignore_ascii_case("localhost") {
        Some("localhost")
    } else if host == "127.0.0.1" {
        Some("127.0.0.1")
    } else if host == "[::1]" {
        Some("[::1]")
    } else {
        None
    }
}

fn explicit_authority_port(authority: &str) -> Option<&str> {
    if let Some(without_open) = authority.strip_prefix('[') {
        let close = without_open.find(']')?;
        let after = without_open.get(close.saturating_add(1)..)?;
        after.strip_prefix(':')
    } else {
        authority.rsplit_once(':').map(|(_, port)| port)
    }
}

fn value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn pinned_redirect_port(oauth: &Map<String, Value>) -> Option<u16> {
    let port = match oauth.get("redirect_port") {
        Some(Value::Number(number)) => number.as_u64().and_then(|port| u16::try_from(port).ok()),
        Some(Value::String(text)) if !text.is_empty() => text.parse::<u16>().ok(),
        _ => None,
    }?;
    (port >= 1).then_some(port)
}

/// Whether `cfg` pins a pre-registered loopback redirect.
///
/// True only when the server's `oauth` object has a truthy `client_id` and a
/// positive `redirect_port` in `1..=65535`.
#[must_use]
pub fn pinned_loopback(cfg: &Value) -> bool {
    let Some(oauth) = cfg.get("oauth").and_then(Value::as_object) else {
        return false;
    };
    let client_id_truthy = oauth.get("client_id").is_some_and(value_is_truthy);
    let port_truthy = pinned_redirect_port(oauth).is_some();
    client_id_truthy && port_truthy
}

/// Resolve the pinned loopback redirect URI for `cfg`.
///
/// `redirect_host` defaults to `127.0.0.1` when absent, null, or empty. The
/// constructed URI is validated through [`validate_client_redirect_uri`] as
/// defense-in-depth against CRLF or host injection.
pub fn pinned_redirect_uri(cfg: &Value) -> Result<String, McpOAuthError> {
    let oauth = cfg
        .get("oauth")
        .and_then(Value::as_object)
        .ok_or_else(invalid_redirect_uri)?;
    let host = match oauth.get("redirect_host") {
        None | Some(Value::Null) => "127.0.0.1",
        Some(Value::String(host)) if host.is_empty() => "127.0.0.1",
        Some(Value::String(host)) => host.as_str(),
        Some(_) => return Err(invalid_redirect_uri()),
    };
    let port = pinned_redirect_port(oauth).ok_or_else(invalid_redirect_uri)?;
    validate_client_redirect_uri(&format!("http://{host}:{port}{DEFAULT_CALLBACK_PATH}"))
}

/// Selected callback redirect URI and whether it uses an ephemeral port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallbackSelection {
    /// Canonical redirect URI consumed by the OAuth client.
    pub redirect_uri: String,
    /// Whether the URI was built from the ephemeral backend listener port.
    pub uses_ephemeral: bool,
}

/// Choose the OAuth callback redirect URI.
///
/// Priority: pinned loopback config, then an explicit client redirect URI,
/// then the ephemeral loopback listener port.
pub fn choose_redirect_uri(
    cfg: &Value,
    client_redirect_uri: Option<&str>,
    ephemeral_port: u16,
) -> Result<CallbackSelection, McpOAuthError> {
    if pinned_loopback(cfg) {
        return Ok(CallbackSelection {
            redirect_uri: pinned_redirect_uri(cfg)?,
            uses_ephemeral: false,
        });
    }
    if let Some(uri) = client_redirect_uri {
        return Ok(CallbackSelection {
            redirect_uri: validate_client_redirect_uri(uri)?,
            uses_ephemeral: false,
        });
    }
    if ephemeral_port == 0 {
        return Err(invalid_redirect_uri());
    }
    Ok(CallbackSelection {
        redirect_uri: format!("http://127.0.0.1:{ephemeral_port}{DEFAULT_CALLBACK_PATH}"),
        uses_ephemeral: true,
    })
}

/// Run the upstream OAuth start preflight against one server configuration.
///
/// The server must be configured with a non-empty `url` string that parses as a
/// public, credential-free `https://` URL. Non-string, empty, control-character,
/// loopback, private, link-local, metadata, and other SSRF destinations are
/// rejected. Header/API-key authentication remains incompatible with OAuth, but
/// when `auth` is already `"oauth"` credential-bearing static headers are removed
/// from the returned configuration while benign custom headers are preserved.
///
/// Returns a cloned configuration object with `auth` set to `"oauth"`.
pub fn validate_oauth_start_preflight(
    server_name: &str,
    cfg: &Value,
) -> Result<Map<String, Value>, McpOAuthError> {
    let Some(object) = cfg.as_object().filter(|object| !object.is_empty()) else {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' is not a configured MCP server"
        )));
    };
    let Some(url_value) = object.get("url") else {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' is a stdio server: it takes env keys, not OAuth"
        )));
    };
    let Some(raw_url) = url_value.as_str() else {
        return Err(invalid_oauth_server_url(server_name));
    };
    if validate_public_https_url(raw_url).is_none() {
        return Err(invalid_oauth_server_url(server_name));
    }
    let oauth_auth = object.get("auth").and_then(Value::as_str) == Some("oauth");
    if object.get("headers").is_some_and(value_is_truthy) && !oauth_auth {
        return Err(McpOAuthError::Preflight(format!(
            "'{server_name}' uses header/API-key auth, not OAuth"
        )));
    }
    let mut authorized = object.clone();
    if oauth_auth {
        strip_static_oauth_headers(&mut authorized);
    }
    authorized.insert("auth".to_owned(), Value::String("oauth".to_owned()));
    Ok(authorized)
}

fn invalid_oauth_server_url(server_name: &str) -> McpOAuthError {
    McpOAuthError::Preflight(format!(
        "'{server_name}' url must be a public https:// URL without credentials or control characters"
    ))
}

/// Snapshot of the provider identities that gate provider-store OAuth admission.
///
/// `core_provider_ids` names every provider the runtime itself ships or
/// registers; `plugin_owned_providers` maps a provider id to the plugin key of
/// the package that registered it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProviderStoreRegistry {
    /// Provider ids owned by the runtime, never available to a plugin grant.
    pub core_provider_ids: BTreeSet<String>,
    /// Provider id to the plugin key of the package that ships it.
    pub plugin_owned_providers: BTreeMap<String, String>,
}

impl ProviderStoreRegistry {
    /// Whether `provider_id` names a runtime-owned provider.
    #[must_use]
    pub fn is_core_provider(&self, provider_id: &str) -> bool {
        self.core_provider_ids.contains(provider_id)
    }

    /// Whether the plugin identified by `plugin_key` itself ships `provider_id`.
    #[must_use]
    pub fn ships_provider(&self, plugin_key: &str, provider_id: &str) -> bool {
        self.plugin_owned_providers
            .get(provider_id)
            .is_some_and(|owner| owner == plugin_key)
    }
}

/// Why the OAuth client `oauth_id` may not keep its grant in the provider record
/// slot; `None` when it may.
///
/// That record is the plugin's own earlier login, never one the runtime or
/// another plugin signs in to itself: the client id must be the plugin's own
/// name, and only a provider the plugin's own package ships may hold the grant.
#[must_use]
pub fn provider_store_problem(
    oauth_id: &str,
    plugin_key: &str,
    registry: &ProviderStoreRegistry,
) -> Option<String> {
    if oauth_id != plugin_key {
        return Some(format!(
            "oauth '{oauth_id}': store: provider needs the id to be the plugin's own name ('{plugin_key}')"
        ));
    }
    if registry.is_core_provider(oauth_id)
        || (registry.plugin_owned_providers.contains_key(oauth_id)
            && !registry.ships_provider(plugin_key, oauth_id))
    {
        return Some(format!(
            "oauth '{oauth_id}': store: provider cannot use the record of a Hermes provider"
        ));
    }
    None
}

/// Whether `state` holds a flat grant written by a plugin OAuth client: a
/// mapping under a non-core provider slot that carries a non-empty string
/// `fingerprint`, which only that writer records there.
#[must_use]
pub fn is_plugin_provider_grant(
    state: &Value,
    record_key: &str,
    registry: &ProviderStoreRegistry,
) -> bool {
    state.as_object().is_some_and(|record| {
        !registry.is_core_provider(record_key)
            && record
                .get("fingerprint")
                .and_then(Value::as_str)
                .is_some_and(|fingerprint| !fingerprint.is_empty())
    })
}

/// Page status rendered by the loopback callback receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallbackPageStatus {
    /// Authorization code received.
    Success,
    /// The user canceled authorization (`access_denied`).
    Canceled,
    /// Request or authorization failed.
    Error,
}

/// HTTP classification for one loopback callback request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallbackHttpResult {
    /// HTTP status code to return to the browser.
    pub http_status: u16,
    /// Callback page status, or `None` for unknown paths.
    pub page_status: Option<CallbackPageStatus>,
}

/// Whether `path` is one of the exact callback paths accepted by the receiver.
///
/// Only the empty path, `/`, `/callback`, and a single trailing slash on
/// `/callback/` are accepted. Repeated or arbitrary trailing slashes are rejected
/// instead of being collapsed into a valid callback route.
fn is_callback_path(path: &str) -> bool {
    matches!(path, "" | "/" | "/callback" | "/callback/")
}

/// Classify one loopback callback request.
///
/// Unknown paths return `404` without a page. A rejected delivery returns
/// `400` with an error page; otherwise the browser page reflects `access_denied`,
/// another OAuth error or missing code, or success. Accepted paths are exactly
/// `""`, `/`, `/callback`, and `/callback/`.
#[must_use]
pub fn classify_callback_request(
    path: &str,
    error_code: Option<&str>,
    code: Option<&str>,
    deliver_rejected: bool,
) -> CallbackHttpResult {
    if !is_callback_path(path) {
        return CallbackHttpResult {
            http_status: 404,
            page_status: None,
        };
    }
    if deliver_rejected {
        return CallbackHttpResult {
            http_status: 400,
            page_status: Some(CallbackPageStatus::Error),
        };
    }
    if error_code == Some("access_denied") {
        return CallbackHttpResult {
            http_status: 200,
            page_status: Some(CallbackPageStatus::Canceled),
        };
    }
    let has_error = error_code.is_some_and(|value| !value.is_empty());
    let has_code = code.is_some_and(|value| !value.is_empty());
    if has_error || !has_code {
        return CallbackHttpResult {
            http_status: 200,
            page_status: Some(CallbackPageStatus::Error),
        };
    }
    CallbackHttpResult {
        http_status: 200,
        page_status: Some(CallbackPageStatus::Success),
    }
}

/// Compare the expected OAuth `state` with the callback value in constant time.
///
/// Empty, oversized, control-character-bearing, or missing values never match.
#[must_use]
pub fn verify_oauth_state(expected: &str, received: Option<&str>) -> bool {
    if expected.is_empty()
        || expected.len() > MAX_CALLBACK_STATE_BYTES
        || expected.chars().any(char::is_control)
    {
        return false;
    }
    let Some(received) = received else {
        return false;
    };
    received.len() <= MAX_CALLBACK_STATE_BYTES
        && !received.chars().any(char::is_control)
        && Redactor::constant_time_eq(expected.as_bytes(), received.as_bytes())
}

/// Classify a callback request only after verifying its OAuth `state`.
///
/// Unknown paths return `404`. A rejected delivery or a missing/mismatched
/// `state` returns `400` with an error page; state is verified before OAuth
/// success/error semantics are interpreted so a forged `access_denied` cannot
/// impersonate a valid cancellation.
#[must_use]
pub fn classify_callback_request_with_state(
    path: &str,
    error_code: Option<&str>,
    code: Option<&str>,
    expected_state: &str,
    received_state: Option<&str>,
    deliver_rejected: bool,
) -> CallbackHttpResult {
    if !is_callback_path(path) {
        return CallbackHttpResult {
            http_status: 404,
            page_status: None,
        };
    }
    if deliver_rejected || !verify_oauth_state(expected_state, received_state) {
        return CallbackHttpResult {
            http_status: 400,
            page_status: Some(CallbackPageStatus::Error),
        };
    }
    classify_callback_request(path, error_code, code, false)
}

fn valid_pkce_verifier(verifier: &str) -> bool {
    (MIN_PKCE_VERIFIER_BYTES..=MAX_PKCE_VERIFIER_BYTES).contains(&verifier.len())
        && verifier
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~'))
}

/// Compute an RFC 7636 `S256` PKCE challenge for a code verifier.
///
/// The verifier must contain 43–128 unreserved characters. The returned value is
/// unpadded base64url of the SHA-256 digest, exactly as expected by OAuth 2.1
/// authorization servers.
pub fn pkce_s256_challenge(verifier: &str) -> Result<String, McpOAuthError> {
    if !valid_pkce_verifier(verifier) {
        return Err(McpOAuthError::Flow {
            message: "PKCE code_verifier must contain 43-128 unreserved characters".to_owned(),
            failure_class: Some("pkce_invalid_verifier".to_owned()),
        });
    }
    let digest = Sha256::digest(verifier.as_bytes());
    Ok(base64_url_no_pad(&digest))
}

/// Verify a PKCE `S256` code verifier against a previously issued challenge.
#[must_use]
pub fn verify_pkce_s256(verifier: &str, challenge: &str) -> bool {
    if challenge.len() != PKCE_S256_CHALLENGE_BYTES
        || challenge
            .bytes()
            .any(|byte| !(byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')))
    {
        return false;
    }
    let Ok(expected) = pkce_s256_challenge(verifier) else {
        return false;
    };
    Redactor::constant_time_eq(expected.as_bytes(), challenge.as_bytes())
}

fn base64_url_no_pad(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut output = String::with_capacity(input.len().div_ceil(3).saturating_mul(4));
    let (chunks, remainder) = input.as_chunks::<3>();
    for chunk in chunks {
        let block = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        output.push(ALPHABET[((block >> 18) & 0x3f) as usize] as char);
        output.push(ALPHABET[((block >> 12) & 0x3f) as usize] as char);
        output.push(ALPHABET[((block >> 6) & 0x3f) as usize] as char);
        output.push(ALPHABET[(block & 0x3f) as usize] as char);
    }
    match remainder {
        [first] => {
            let block = u32::from(*first) << 16;
            output.push(ALPHABET[((block >> 18) & 0x3f) as usize] as char);
            output.push(ALPHABET[((block >> 12) & 0x3f) as usize] as char);
        }
        [first, second] => {
            let block = (u32::from(*first) << 16) | (u32::from(*second) << 8);
            output.push(ALPHABET[((block >> 18) & 0x3f) as usize] as char);
            output.push(ALPHABET[((block >> 12) & 0x3f) as usize] as char);
            output.push(ALPHABET[((block >> 6) & 0x3f) as usize] as char);
        }
        _ => {}
    }
    output
}

fn deserialize_nullable_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_default())
}

/// Snapshot of one OAuth flow's public state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthFlowSnapshot {
    /// Flow status (`starting`, `authorization_required`, `approved`, `error`).
    #[serde(default)]
    pub status: String,
    /// Human-readable failure message, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Current authorization URL, if published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_url: Option<String>,
}

/// One discovered MCP tool recorded on an approved flow.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthToolSummary {
    /// Remote tool name; empty names are filtered out of poll results.
    #[serde(default, deserialize_with = "deserialize_nullable_string")]
    pub name: String,
    /// Remote tool description.
    #[serde(default, deserialize_with = "deserialize_nullable_string")]
    pub description: String,
}

fn bounded_tool_metadata(tools: Vec<OAuthToolSummary>) -> Vec<OAuthToolSummary> {
    let mut retained = Vec::new();
    let mut retained_bytes = 0usize;
    for tool in tools.into_iter().take(MAX_OAUTH_DISCOVERED_TOOLS) {
        let name = bounded_text(&tool.name, MAX_OAUTH_TOOL_NAME_BYTES);
        let description = bounded_text(&tool.description, MAX_OAUTH_TOOL_DESCRIPTION_BYTES);
        let cost = name.len().saturating_add(description.len());
        if cost > MAX_OAUTH_TOOL_METADATA_BYTES.saturating_sub(retained_bytes) {
            break;
        }
        retained_bytes = retained_bytes.saturating_add(cost);
        retained.push(OAuthToolSummary { name, description });
    }
    retained
}

/// Normalized poll response for an OAuth attempt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthPollResult {
    /// Normalized status: `pending`, `approved`, or `error`.
    pub status: String,
    /// Snapshot error message or an empty string.
    pub error: String,
    /// Non-empty tool names, exposed only when approved.
    pub tools: Vec<String>,
    /// Discovery error, exposed only when approved.
    pub discovery_error: String,
}

/// Pollable OAuth attempt view.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthAttempt {
    /// Authorization URL published to the user, if any.
    pub auth_url: String,
    /// Current flow state snapshot.
    pub flow: OAuthFlowSnapshot,
    /// Tools discovered while authorizing.
    pub tools: Vec<OAuthToolSummary>,
    /// Tool-discovery error recorded after authorization.
    pub discovery_error: String,
    /// Optional transport or SSH hint detail.
    pub detail: String,
}

impl OAuthAttempt {
    /// Normalize this attempt for connection-card and gateway polling.
    #[must_use]
    pub fn poll(&self) -> OAuthPollResult {
        let status = match self.flow.status.as_str() {
            "approved" => "approved",
            "error" => "error",
            _ => "pending",
        };
        let approved = status == "approved";
        let tools = if approved {
            let mut names = Vec::new();
            let mut retained_bytes = 0usize;
            for tool in self.tools.iter().take(MAX_OAUTH_DISCOVERED_TOOLS) {
                let name = bounded_text(&tool.name, MAX_OAUTH_TOOL_NAME_BYTES);
                if name.is_empty() {
                    continue;
                }
                let cost = name.len();
                if cost > MAX_OAUTH_TOOL_METADATA_BYTES.saturating_sub(retained_bytes) {
                    break;
                }
                retained_bytes = retained_bytes.saturating_add(cost);
                names.push(name);
            }
            names
        } else {
            Vec::new()
        };
        OAuthPollResult {
            status: status.to_owned(),
            error: self
                .flow
                .error
                .as_deref()
                .map_or_default(bounded_redacted_error),
            tools,
            discovery_error: if approved {
                bounded_redacted_text(&self.discovery_error)
            } else {
                String::new()
            },
        }
    }
}

/// Stable identity of one MCP OAuth account and its canonical endpoint binding.
///
/// Token snapshots are bound to this scope so the same `server_name` in another
/// profile, or reconfigured to another canonical URL/issuer, cannot reuse stale
/// tokens or server state from a different account.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OAuthTokenScope {
    hermes_home: String,
    server_name: String,
    endpoint: String,
    issuer: Option<String>,
}

impl OAuthTokenScope {
    /// Build a scope from an authorized server configuration.
    pub fn from_config(
        hermes_home: &str,
        server_name: &str,
        cfg: &Map<String, Value>,
    ) -> Result<Self, McpOAuthError> {
        let raw_url = cfg.get("url").and_then(Value::as_str).ok_or_else(|| {
            McpOAuthError::Preflight(format!(
                "'{server_name}' cannot bind OAuth state without a string url"
            ))
        })?;
        let issuer = config_issuer(server_name, cfg)?;
        Self::from_url(hermes_home, server_name, raw_url, issuer.as_deref())
    }

    /// Build a scope from a profile, server name, canonical server URL, and issuer.
    pub fn from_url(
        hermes_home: &str,
        server_name: &str,
        raw_url: &str,
        issuer: Option<&str>,
    ) -> Result<Self, McpOAuthError> {
        let mut endpoint = validate_public_https_url(raw_url)
            .ok_or_else(|| invalid_oauth_server_url(server_name))?;
        endpoint.set_fragment(None);
        let issuer = issuer.map(canonicalize_issuer).transpose()?;
        Ok(Self {
            hermes_home: hermes_home.to_owned(),
            server_name: server_name.to_owned(),
            endpoint: endpoint.as_str().to_owned(),
            issuer,
        })
    }

    /// Owning Hermes profile home.
    #[must_use]
    pub fn hermes_home(&self) -> &str {
        &self.hermes_home
    }

    /// MCP server name within the profile.
    #[must_use]
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Canonical HTTPS server endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// Canonical OAuth issuer identifier, when configured.
    #[must_use]
    pub fn issuer(&self) -> Option<&str> {
        self.issuer.as_deref()
    }
}

fn config_issuer(
    server_name: &str,
    cfg: &Map<String, Value>,
) -> Result<Option<String>, McpOAuthError> {
    let issuer = cfg.get("issuer").or_else(|| {
        cfg.get("oauth")
            .and_then(Value::as_object)
            .and_then(|oauth| oauth.get("issuer"))
    });
    match issuer {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(issuer)) if !issuer.is_empty() => Ok(Some(issuer.clone())),
        Some(_) => Err(McpOAuthError::Preflight(format!(
            "'{server_name}' OAuth issuer must be a non-empty string"
        ))),
    }
}

/// Opaque point-in-time snapshot of persisted OAuth tokens for one server.
///
/// Token material is held in [`Zeroizing`] storage and erased when the snapshot
/// is dropped or explicitly zeroized. Snapshots carry the [`OAuthTokenScope`]
/// they were captured for, and restoring requires that explicit binding so an
/// unbound or differently scoped snapshot can never wipe another scope's
/// tokens.
#[derive(Clone, Default)]
pub struct OAuthTokenSnapshot {
    payload: Option<Zeroizing<String>>,
    scope: Option<OAuthTokenScope>,
}

impl PartialEq for OAuthTokenSnapshot {
    fn eq(&self, other: &Self) -> bool {
        self.scope == other.scope
            && self.payload.as_ref().map(|payload| payload.as_str())
                == other.payload.as_ref().map(|payload| payload.as_str())
    }
}

impl Eq for OAuthTokenSnapshot {}

impl OAuthTokenSnapshot {
    /// Create a snapshot representing no stored tokens, with no scope binding.
    ///
    /// Because it carries no [`OAuthTokenScope`], it matches no scope and can
    /// never be restored; bind it with [`Self::bind_scope`] or build it with
    /// [`Self::from_scoped_payload`] when an empty snapshot must restore for
    /// one scope.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            payload: None,
            scope: None,
        }
    }

    /// Create a snapshot from opaque persisted token contents.
    #[must_use]
    pub fn from_payload(payload: impl Into<String>) -> Self {
        let payload = payload.into();
        Self {
            payload: (!payload.is_empty()).then_some(Zeroizing::new(payload)),
            scope: None,
        }
    }

    /// Create a snapshot from payload contents already bound to `scope`.
    #[must_use]
    pub fn from_scoped_payload(scope: &OAuthTokenScope, payload: impl Into<String>) -> Self {
        let mut snapshot = Self::from_payload(payload);
        snapshot.scope = Some(scope.clone());
        snapshot
    }

    /// Bind this snapshot to `scope` for restore-time isolation.
    #[must_use]
    pub fn bind_scope(mut self, scope: &OAuthTokenScope) -> Self {
        self.scope = Some(scope.clone());
        self
    }

    /// The scope this snapshot was captured for, when bound.
    #[must_use]
    pub fn scope(&self) -> Option<&OAuthTokenScope> {
        self.scope.as_ref()
    }

    /// Whether this snapshot contains no token material.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.payload
            .as_ref()
            .is_none_or(|payload| payload.is_empty())
    }

    /// Access the opaque token payload, when present.
    #[must_use]
    pub fn payload(&self) -> Option<&str> {
        self.payload.as_ref().map(|payload| payload.as_str())
    }

    fn matches_scope(&self, scope: &OAuthTokenScope) -> bool {
        self.scope.as_ref().is_some_and(|bound| bound == scope)
    }
}

impl Zeroize for OAuthTokenSnapshot {
    fn zeroize(&mut self) {
        if let Some(payload) = self.payload.as_mut() {
            payload.zeroize();
        }
        self.payload = None;
        self.scope = None;
    }
}

impl ZeroizeOnDrop for OAuthTokenSnapshot {}

impl std::fmt::Debug for OAuthTokenSnapshot {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_tuple("OAuthTokenSnapshot")
            .field(&if self.is_empty() {
                "[empty]"
            } else {
                "[REDACTED]"
            })
            .finish()
    }
}

/// Persistent OAuth token storage used by authorization probes.
///
/// Authorization probes ALWAYS use these scoped methods. Implementations must
/// key storage by the full [`OAuthTokenScope`] (profile, server, canonical
/// endpoint, and issuer) so tokens cannot cross profiles or endpoints.
pub trait OAuthTokenStore: Send + Sync {
    /// Capture the currently persisted tokens bound to `scope`.
    ///
    /// Implementations must bind the returned snapshot to `scope` even when no
    /// tokens are persisted, so an empty snapshot can never be restored
    /// against a different scope.
    fn snapshot_for(&self, scope: &OAuthTokenScope) -> OAuthTokenSnapshot;

    /// Restore a snapshot only when it was captured for the same scope.
    ///
    /// Returns `false` without mutating storage when the snapshot belongs to a
    /// different profile, server, canonical endpoint, or issuer, or carries no
    /// explicit scope binding.
    fn restore_for(&self, scope: &OAuthTokenScope, snapshot: &OAuthTokenSnapshot) -> bool;

    /// Whether scoped OAuth tokens exist for this profile, server, and endpoint.
    fn tokens_present_for(&self, scope: &OAuthTokenScope) -> bool;
}

/// MCP server registry mutations used by authorization probes.
///
/// Authorization probes ALWAYS mutate through these scoped methods so a probe
/// cannot remove or save configuration belonging to another profile or endpoint.
pub trait OAuthServerManager: Send + Sync {
    /// Remove one scoped server entry and only that scope's pre-attempt token cache.
    fn remove_for(&self, scope: &OAuthTokenScope) -> Option<Value>;

    /// Restore the entry previously returned by [`OAuthServerManager::remove_for`].
    fn restore_entry(&self, server_name: &str, entry: Option<&Value>, hermes_home: &str);

    /// Persist `cfg` for the scoped profile/server, rejecting cross-endpoint writes.
    fn save_server_for(&self, scope: &OAuthTokenScope, cfg: &Map<String, Value>) -> bool;
}

/// Failure returned by an [`OAuthProbe`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthProbeFailure {
    /// Human-readable failure message.
    pub message: String,
    /// Whether the server answered `initialize` before failing.
    pub initialized: bool,
    /// Optional machine-readable failure class.
    pub failure_class: Option<String>,
}

/// Live MCP connection probe used by authorization.
pub trait OAuthProbe: Send + Sync {
    /// Connect to the server, initialize, and discover its tools.
    fn probe_tools(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
    ) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>;
}

/// Parse a token endpoint `Retry-After` header into a bounded retry delay.
///
/// Numeric seconds and RFC 2822 dates are accepted. Negative, zero, empty,
/// malformed, and past values become one second, so a failed refresh always
/// waits before trying again. Values above one hour are capped at one hour,
/// and a missing header also means one second.
#[must_use]
pub fn oauth_refresh_retry_after(raw: Option<&str>) -> Duration {
    let minimum = Duration::from_secs(MIN_OAUTH_REFRESH_RETRY_AFTER_SECS);
    let maximum = Duration::from_secs(MAX_OAUTH_REFRESH_RETRY_AFTER_SECS);
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return minimum;
    };
    let delay = if let Ok(seconds) = raw.parse::<f64>() {
        if !seconds.is_finite() || seconds.is_sign_negative() {
            minimum
        } else {
            Duration::try_from_secs_f64(seconds).unwrap_or(maximum)
        }
    } else {
        OffsetDateTime::parse(raw, &Rfc2822).map_or(minimum, |at| {
            let seconds = (at - OffsetDateTime::now_utc()).whole_seconds();
            u64::try_from(seconds).map_or(minimum, Duration::from_secs)
        })
    };
    delay.max(minimum).min(maximum)
}

/// Whether a failed token refresh tested the stored grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthRefreshFailureKind {
    /// A token endpoint or network outage that never judged the grant.
    TransientOutage,
    /// The token endpoint rejected the grant and a sign-in is required.
    CredentialRejected,
}

/// One failed MCP OAuth token refresh, with its bounded retry delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OAuthRefreshFailure {
    kind: OAuthRefreshFailureKind,
    status: Option<u16>,
    retry_after: Duration,
}

impl OAuthRefreshFailure {
    /// Classify one token endpoint response status.
    ///
    /// HTTP 408, 425, 429, and every 5xx are transient outages. Every other
    /// non-success response rejected the grant. The header is parsed and
    /// bounded by [`oauth_refresh_retry_after`].
    #[must_use]
    pub fn from_token_endpoint_status(status: u16, retry_after_header: Option<&str>) -> Self {
        let transient = matches!(status, 408 | 425 | 429 | 500..=599);
        Self {
            kind: if transient {
                OAuthRefreshFailureKind::TransientOutage
            } else {
                OAuthRefreshFailureKind::CredentialRejected
            },
            status: Some(status),
            retry_after: oauth_refresh_retry_after(retry_after_header),
        }
    }

    /// Classify a network failure that never produced a token endpoint response.
    #[must_use]
    pub fn network_outage(retry_after_header: Option<&str>) -> Self {
        Self {
            kind: OAuthRefreshFailureKind::TransientOutage,
            status: None,
            retry_after: oauth_refresh_retry_after(retry_after_header),
        }
    }

    /// Whether the stored grant must be preserved.
    #[must_use]
    pub const fn preserves_grant(self) -> bool {
        matches!(self.kind, OAuthRefreshFailureKind::TransientOutage)
    }

    /// Failure kind.
    #[must_use]
    pub const fn kind(self) -> OAuthRefreshFailureKind {
        self.kind
    }

    /// Token endpoint status, when the failure came from an HTTP response.
    #[must_use]
    pub const fn status(self) -> Option<u16> {
        self.status
    }

    /// Bounded delay before another refresh attempt.
    #[must_use]
    pub const fn retry_after(self) -> Duration {
        self.retry_after
    }
}

/// Classify a public error raised by one MCP OAuth refresh attempt.
///
/// A provider error that judged the credential, including a wrapped 401 auth
/// edge verdict, is a definitive rejection. Every other provider failure -
/// an outage, throttle, overload, timeout, transport drop, or status the
/// classifier cannot attribute - keeps the stored grant. Untyped local and
/// protocol failures also stay transient: without a definitive token endpoint
/// response, clearing the grant would force a needless interactive sign-in.
#[must_use]
pub fn oauth_refresh_failure_from_error(error: &HermesError) -> OAuthRefreshFailure {
    match error {
        HermesError::Provider(message) => {
            if let Some(class) = ProviderFailureClass::from_agent_error(error)
                && matches!(
                    class,
                    ProviderFailureClass::Auth
                        | ProviderFailureClass::AuthPermanent
                        | ProviderFailureClass::Billing
                        | ProviderFailureClass::Format
                        | ProviderFailureClass::ContentPolicy
                        | ProviderFailureClass::ContextOverflow
                        | ProviderFailureClass::ModelNotFound
                )
            {
                return first_http_status(message).map_or_else(
                    || OAuthRefreshFailure::from_token_endpoint_status(400, None),
                    |status| OAuthRefreshFailure::from_token_endpoint_status(status, None),
                );
            }
            OAuthRefreshFailure::network_outage(None)
        }
        HermesError::Protocol(message) => first_http_status(message).map_or_else(
            || OAuthRefreshFailure::network_outage(None),
            |status| OAuthRefreshFailure::from_token_endpoint_status(status, None),
        ),
        _ => OAuthRefreshFailure::network_outage(None),
    }
}

fn first_http_status(message: &str) -> Option<u16> {
    let lower = message.to_ascii_lowercase();
    for (index, _) in lower.match_indices("http ") {
        let Some(rest) = lower.get(index.saturating_add(5)..) else {
            break;
        };
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits != 3 {
            continue;
        }
        if let Ok(status) = rest.get(..digits)?.parse::<u16>()
            && (100..=599).contains(&status)
        {
            return Some(status);
        }
    }
    None
}

fn refresh_token_digest(refresh_token: &str) -> [u8; 32] {
    Sha256::digest(refresh_token.as_bytes()).into()
}

/// Maximum number of token-bound cooldown entries retained at once.
const MAX_OAUTH_REFRESH_COOLDOWNS: usize = 64;

/// One guarded OAuth refresh, bound to the refresh token it may present.
///
/// The guard captures the refresh token and its SHA-256 digest when the
/// attempt starts. A late failure or success is applied to that captured
/// identity, so a grant another process installs in the meantime is never
/// overwritten or blocked by the earlier attempt's outcome.
pub struct RefreshAttempt {
    refresh_token: Zeroizing<String>,
    refresh_token_digest: [u8; 32],
}

impl RefreshAttempt {
    fn new(refresh_token: Zeroizing<String>) -> Self {
        let refresh_token_digest = refresh_token_digest(refresh_token.as_str());
        Self {
            refresh_token,
            refresh_token_digest,
        }
    }

    /// Refresh token this attempt presents.
    #[must_use]
    pub fn refresh_token(&self) -> &str {
        self.refresh_token.as_str()
    }

    /// SHA-256 digest of [`Self::refresh_token`].
    #[must_use]
    pub fn refresh_token_digest(&self) -> &[u8; 32] {
        &self.refresh_token_digest
    }
}

impl std::fmt::Debug for RefreshAttempt {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RefreshAttempt")
            .field("refresh_token", &"[REDACTED]")
            .field("refresh_token_digest", &"[REDACTED]")
            .finish()
    }
}

/// Token-identity-bound cooldown for MCP OAuth refresh attempts.
///
/// A `Retry-After` delay belongs to the refresh token that failed, never to
/// the provider as a whole. A new sign-in, or a grant rotated by another
/// process, presents a different token and is therefore never blocked by an
/// earlier token's cooldown.
#[derive(Default)]
pub struct OAuthRefreshCooldown {
    waits: Mutex<BTreeMap<[u8; 32], Instant>>,
}

impl std::fmt::Debug for OAuthRefreshCooldown {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OAuthRefreshCooldown")
            .field("entry_count", &self.entry_count())
            .finish()
    }
}

impl OAuthRefreshCooldown {
    /// Construct an empty cooldown.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of per-refresh-token cooldown entries currently retained.
    ///
    /// Entries are pruned lazily when a token is recorded or looked up, so the
    /// count can include an already-elapsed wait until the next operation.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.waits
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    /// Record a transient outage for exactly `refresh_token`.
    ///
    /// Only a SHA-256 digest of the refresh token is retained. The delay is
    /// clamped to one second through one hour.
    pub fn record(&self, refresh_token: &str, retry_after: Duration, now: Instant) {
        self.record_digest(refresh_token_digest(refresh_token), retry_after, now);
    }

    /// Record a transient outage for exactly one refresh token digest.
    ///
    /// The delay is clamped to one second through one hour. Expired entries
    /// are pruned, and the number of retained identities is bounded.
    pub fn record_digest(
        &self,
        refresh_token_digest: [u8; 32],
        retry_after: Duration,
        now: Instant,
    ) {
        let minimum = Duration::from_secs(MIN_OAUTH_REFRESH_RETRY_AFTER_SECS);
        let maximum = Duration::from_secs(MAX_OAUTH_REFRESH_RETRY_AFTER_SECS);
        let delay = retry_after.max(minimum).min(maximum);
        let retry_at = now.checked_add(delay).unwrap_or(now);
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        waits.retain(|_, current| *current > now);
        if waits.len() >= MAX_OAUTH_REFRESH_COOLDOWNS
            && !waits.contains_key(&refresh_token_digest)
            && let Some(oldest) = waits
                .iter()
                .min_by_key(|(_, retry_at)| **retry_at)
                .map(|(digest, _)| *digest)
        {
            let _ = waits.remove(&oldest);
        }
        let _ = waits.insert(refresh_token_digest, retry_at);
    }

    /// Return the remaining wait for `refresh_token`, if it is the failed token.
    ///
    /// A different or newly issued refresh token returns `None` immediately.
    #[must_use]
    pub fn remaining(&self, refresh_token: &str, now: Instant) -> Option<Duration> {
        self.remaining_digest(refresh_token_digest(refresh_token), now)
    }

    /// Return the remaining wait for one refresh token digest.
    #[must_use]
    pub fn remaining_digest(
        &self,
        refresh_token_digest: [u8; 32],
        now: Instant,
    ) -> Option<Duration> {
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        let retry_at = waits.get(&refresh_token_digest).copied()?;
        match retry_at.checked_duration_since(now) {
            Some(remaining) if !remaining.is_zero() => Some(remaining),
            _ => {
                let _ = waits.remove(&refresh_token_digest);
                None
            }
        }
    }

    fn remove(&self, refresh_token_digest: &[u8; 32]) {
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        let _ = waits.remove(refresh_token_digest);
    }

    /// Clear every recorded wait.
    pub fn clear(&self) {
        let mut waits = self.waits.lock().unwrap_or_else(PoisonError::into_inner);
        waits.clear();
    }
}

struct OAuthRefreshGrant {
    access_token: Zeroizing<String>,
    refresh_token: Zeroizing<String>,
    refresh_token_digest: [u8; 32],
}

impl std::fmt::Debug for OAuthRefreshGrant {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OAuthRefreshGrant")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .finish()
    }
}

/// Why an [`OAuthRefreshState`] cannot start a refresh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthRefreshStatus {
    /// No stored grant exists; the caller must sign in.
    NoGrant,
    /// The current refresh token is still inside its own `Retry-After` window.
    Deferred {
        /// Time left before the same refresh token may be presented again.
        retry_after: Duration,
    },
}

/// Outcome of one live OAuth token refresh requested by an HTTP transport.
///
/// A transient failure carries the bounded `Retry-After` decision from the
/// token endpoint while preserving the stored grant. A rejection clears the
/// grant because the endpoint judged the credential. A refresh returns the
/// replacement tokens without exposing them through `Debug`.
pub enum OAuthRefreshOutcome {
    /// The token endpoint issued a replacement access token.
    Refreshed {
        /// Replacement access token.
        access_token: String,
        /// Rotated refresh token, or `None` to keep the existing one.
        refresh_token: Option<String>,
    },
    /// A token endpoint or network outage that never judged the grant.
    Transient(OAuthRefreshFailure),
    /// The token endpoint rejected the grant and a sign-in is required.
    Rejected,
}

impl std::fmt::Debug for OAuthRefreshOutcome {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refreshed { refresh_token, .. } => formatter
                .debug_struct("Refreshed")
                .field("access_token", &"[REDACTED]")
                .field(
                    "refresh_token",
                    &refresh_token.as_ref().map(|_| "[REDACTED]"),
                )
                .finish(),
            Self::Transient(failure) => formatter.debug_tuple("Transient").field(failure).finish(),
            Self::Rejected => formatter.write_str("Rejected"),
        }
    }
}

/// Stored MCP OAuth grant plus its token-bound refresh cooldown.
///
/// Transient refresh failures keep the access and refresh tokens exactly as
/// they were. Only a definitive credential rejection clears them. A new
/// sign-in or a rotated grant replaces the tokens and drops the previous
/// token's cooldown in the same step.
pub struct OAuthRefreshState {
    grant: Mutex<Option<OAuthRefreshGrant>>,
    cooldown: OAuthRefreshCooldown,
}

impl Default for OAuthRefreshState {
    fn default() -> Self {
        Self {
            grant: Mutex::new(None),
            cooldown: OAuthRefreshCooldown::new(),
        }
    }
}

impl std::fmt::Debug for OAuthRefreshState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OAuthRefreshState")
            .field("grant_present", &self.grant_present())
            .field("cooldown", &self.cooldown)
            .finish_non_exhaustive()
    }
}

impl OAuthRefreshState {
    /// Construct a state with no stored grant.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Install a grant from a new sign-in or a grant rotated by another process.
    ///
    /// The previous token's cooldown is discarded: the new refresh token has
    /// its own identity and must not wait out an earlier token's `Retry-After`.
    pub fn install_grant(&self, access_token: impl Into<String>, refresh_token: impl Into<String>) {
        let refresh_token = Zeroizing::new(refresh_token.into());
        let refresh_token_digest = refresh_token_digest(refresh_token.as_str());
        {
            let mut grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
            *grant = Some(OAuthRefreshGrant {
                access_token: Zeroizing::new(access_token.into()),
                refresh_token,
                refresh_token_digest,
            });
        }
        self.cooldown.clear();
    }

    /// Whether a grant is stored.
    #[must_use]
    pub fn grant_present(&self) -> bool {
        self.grant
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some()
    }

    /// Copy of the stored access token, if any.
    #[must_use]
    pub fn access_token(&self) -> Option<Zeroizing<String>> {
        self.grant
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|grant| grant.access_token.clone())
    }

    /// Copy of the stored refresh token, if any.
    #[must_use]
    pub fn refresh_token(&self) -> Option<Zeroizing<String>> {
        self.grant
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(|grant| grant.refresh_token.clone())
    }

    /// Begin one guarded refresh against the current grant.
    ///
    /// On success the returned [`RefreshAttempt`] captures the exact refresh
    /// token and digest this attempt may present. A token installed later is
    /// not blocked by this attempt's failure, and a late outcome for this
    /// attempt is never applied to that newer grant.
    ///
    /// # Errors
    ///
    /// Returns [`OAuthRefreshStatus::NoGrant`] when nothing is stored, and
    /// [`OAuthRefreshStatus::Deferred`] while this exact refresh token is still
    /// inside its own bounded `Retry-After` window.
    pub fn begin_refresh(&self, now: Instant) -> Result<RefreshAttempt, OAuthRefreshStatus> {
        let grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(grant) = grant.as_ref() else {
            return Err(OAuthRefreshStatus::NoGrant);
        };
        let attempt = RefreshAttempt::new(grant.refresh_token.clone());
        if let Some(retry_after) = self
            .cooldown
            .remaining_digest(attempt.refresh_token_digest, now)
        {
            return Err(OAuthRefreshStatus::Deferred { retry_after });
        }
        Ok(attempt)
    }

    /// Apply one transient refresh failure to the attempt that observed it.
    ///
    /// The wait is recorded strictly against the refresh token digest captured
    /// by `attempt`, never against whatever refresh token is current when this
    /// call runs. A grant another process installed while the attempt was in
    /// flight therefore stays immediately refreshable. Both stored tokens are
    /// preserved.
    ///
    /// Returns `false` when `failure` judged the credential.
    pub fn record_transient_failure(
        &self,
        attempt: &RefreshAttempt,
        failure: &OAuthRefreshFailure,
        now: Instant,
    ) -> bool {
        if !failure.preserves_grant() {
            return false;
        }
        self.cooldown
            .record_digest(*attempt.refresh_token_digest(), failure.retry_after(), now);
        true
    }

    /// Apply one successful refresh, preserving the old refresh token when the
    /// provider did not rotate it.
    ///
    /// The result is applied only when `attempt` still identifies the stored
    /// refresh token. Returns `false` when no grant is stored or a newer grant
    /// replaced the token while the attempt was in flight.
    pub fn record_refresh_success(
        &self,
        attempt: &RefreshAttempt,
        access_token: impl Into<String>,
        refresh_token: Option<&str>,
    ) -> bool {
        let previous_digest = *attempt.refresh_token_digest();
        let current_digest = {
            let mut grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(grant) = grant.as_mut() else {
                return false;
            };
            if grant.refresh_token_digest != previous_digest {
                return false;
            }
            grant.access_token = Zeroizing::new(access_token.into());
            if let Some(refresh_token) = refresh_token {
                grant.refresh_token = Zeroizing::new(refresh_token.to_owned());
                grant.refresh_token_digest = refresh_token_digest(refresh_token);
            }
            grant.refresh_token_digest
        };
        self.cooldown.remove(&previous_digest);
        self.cooldown.remove(&current_digest);
        true
    }

    /// Apply a definitive credential rejection to the attempt that observed it.
    ///
    /// The grant is cleared only when `attempt` still identifies the stored
    /// refresh token, so a late rejection for an old attempt never destroys a
    /// newer grant another process installed.
    ///
    /// Returns whether the stored grant was cleared.
    pub fn record_credential_rejection(&self, attempt: &RefreshAttempt) -> bool {
        let digest = *attempt.refresh_token_digest();
        let present = {
            let mut grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
            if grant
                .as_ref()
                .is_some_and(|current| current.refresh_token_digest == digest)
            {
                grant.take().is_some()
            } else {
                false
            }
        };
        if present {
            self.cooldown.remove(&digest);
        }
        present
    }
}

/// Unique identifier for one registered OAuth flow within a coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OAuthFlowId(u64);

impl OAuthFlowId {
    /// Raw numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for OAuthFlowId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, formatter)
    }
}

struct OAuthFlowInner {
    status: String,
    authorization_url: Option<String>,
    error: Option<String>,
    tools: Vec<OAuthToolSummary>,
    discovery_error: String,
    cancelled: bool,
    committed: bool,
    worker_done: bool,
    backup: Option<OAuthTokenSnapshot>,
    inherited_backup: Option<OAuthTokenSnapshot>,
    previous_entry: Option<Value>,
    failure_class: Option<String>,
}

/// Shared handle to one registered OAuth attempt.
#[derive(Clone)]
pub struct OAuthFlow {
    id: OAuthFlowId,
    epoch: u64,
    created_at: Instant,
    hermes_home: String,
    server_name: String,
    commit_gate: Arc<Mutex<()>>,
    inner: Arc<Mutex<OAuthFlowInner>>,
}

impl std::fmt::Debug for OAuthFlow {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let record = self.lock();
        formatter
            .debug_struct("OAuthFlow")
            .field("id", &self.id)
            .field("server_name", &self.server_name)
            .field("status", &record.status)
            .field("cancelled", &record.cancelled)
            .field("committed", &record.committed)
            .finish_non_exhaustive()
    }
}

impl OAuthFlow {
    fn new(
        id: OAuthFlowId,
        epoch: u64,
        hermes_home: &str,
        server_name: &str,
        created_at: Instant,
    ) -> Self {
        Self {
            id,
            epoch,
            created_at,
            hermes_home: hermes_home.to_owned(),
            server_name: server_name.to_owned(),
            commit_gate: Arc::new(Mutex::new(())),
            inner: Arc::new(Mutex::new(OAuthFlowInner {
                status: "starting".to_owned(),
                authorization_url: None,
                error: None,
                tools: Vec::new(),
                discovery_error: String::new(),
                cancelled: false,
                committed: false,
                worker_done: false,
                backup: None,
                inherited_backup: None,
                previous_entry: None,
                failure_class: None,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, OAuthFlowInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_commit_gate(&self) -> MutexGuard<'_, ()> {
        self.commit_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn key(&self) -> (String, String) {
        (self.hermes_home.clone(), self.server_name.clone())
    }

    fn epoch(&self) -> u64 {
        self.epoch
    }

    fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.created_at) >= flow_ttl()
    }

    fn backup(&self) -> Option<OAuthTokenSnapshot> {
        self.lock().backup.clone()
    }

    fn set_backup(&self, backup: OAuthTokenSnapshot) {
        self.lock().backup = Some(backup);
    }

    fn inherited_backup(&self) -> Option<OAuthTokenSnapshot> {
        self.lock().inherited_backup.clone()
    }

    fn set_inherited_backup(&self, backup: Option<OAuthTokenSnapshot>) {
        self.lock().inherited_backup = backup;
    }

    fn previous_entry(&self) -> Option<Value> {
        self.lock().previous_entry.clone()
    }

    fn set_previous_entry(&self, previous_entry: Option<Value>) {
        self.lock().previous_entry = previous_entry;
    }

    fn clear_previous_entry(&self) {
        self.lock().previous_entry = None;
    }

    fn set_committed(&self, committed: bool) {
        self.lock().committed = committed;
    }

    fn set_failure_class(&self, failure_class: Option<String>) {
        self.lock().failure_class = bounded_failure_class(failure_class);
    }

    /// Unique flow identifier within its coordinator.
    #[must_use]
    pub fn id(&self) -> OAuthFlowId {
        self.id
    }

    /// Current flow state snapshot.
    #[must_use]
    pub fn snapshot(&self) -> OAuthFlowSnapshot {
        let record = self.lock();
        OAuthFlowSnapshot {
            status: record.status.clone(),
            error: record.error.clone(),
            authorization_url: record.authorization_url.clone(),
        }
    }

    /// Build an attempt view suitable for [`OAuthAttempt::poll`].
    #[must_use]
    pub fn attempt(&self) -> OAuthAttempt {
        let record = self.lock();
        OAuthAttempt {
            auth_url: record.authorization_url.clone().unwrap_or_default(),
            flow: OAuthFlowSnapshot {
                status: record.status.clone(),
                error: record.error.clone(),
                authorization_url: record.authorization_url.clone(),
            },
            tools: record.tools.clone(),
            discovery_error: record.discovery_error.clone(),
            detail: String::new(),
        }
    }

    /// Normalize this flow's current state for polling.
    #[must_use]
    pub fn poll(&self) -> OAuthPollResult {
        self.attempt().poll()
    }

    /// Whether this attempt was canceled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.lock().cancelled
    }

    /// Whether this attempt committed its configuration.
    #[must_use]
    pub fn is_committed(&self) -> bool {
        self.lock().committed
    }

    /// Whether this attempt's worker finished.
    #[must_use]
    pub fn is_worker_done(&self) -> bool {
        self.lock().worker_done
    }

    /// Failure class recorded for this flow, when present.
    #[must_use]
    pub fn failure_class(&self) -> Option<String> {
        self.lock().failure_class.clone()
    }

    /// Record a terminal flow error unless the flow already ended or committed.
    pub fn mark_error(&self, message: &str, cancelled: bool) {
        let _commit_gate = self.lock_commit_gate();
        let mut record = self.lock();
        if record.committed {
            return;
        }
        record.cancelled = record.cancelled || cancelled;
        if matches!(record.status.as_str(), "approved" | "error") {
            return;
        }
        "error".clone_into(&mut record.status);
        record.error = Some(bounded_redacted_error(message));
    }

    /// Mark the flow approved with its discovered tools and discovery error.
    ///
    /// Tools are capped at [`MAX_OAUTH_DISCOVERED_TOOLS`] and the discovery
    /// error is redacted and bounded. A canceled or already-ended flow cannot
    /// transition to `approved`.
    #[allow(clippy::needless_pass_by_value)]
    pub fn mark_approved(
        &self,
        tools: Vec<OAuthToolSummary>,
        discovery_error: String,
    ) -> Result<(), McpOAuthError> {
        let _commit_gate = self.lock_commit_gate();
        let mut record = self.lock();
        if record.cancelled {
            return Err(McpOAuthError::AttemptCanceled);
        }
        if matches!(record.status.as_str(), "approved" | "error") {
            return Err(McpOAuthError::Flow {
                message: "OAuth flow already ended".to_owned(),
                failure_class: None,
            });
        }
        "approved".clone_into(&mut record.status);
        record.error = None;
        record.tools = bounded_tool_metadata(tools);
        record.discovery_error = bounded_redacted_text(&discovery_error);
        Ok(())
    }
}

type ActiveFlows = BTreeMap<(String, String), OAuthFlowId>;
type FlowRegistry = BTreeMap<OAuthFlowId, OAuthFlow>;
type ServerLocks = BTreeMap<(String, String), Arc<Mutex<()>>>;

struct ProbeReservation<'a> {
    probes: &'a Mutex<BTreeSet<(String, String)>>,
    key: (String, String),
}

impl Drop for ProbeReservation<'_> {
    fn drop(&mut self) {
        let mut probes = self.probes.lock().unwrap_or_else(PoisonError::into_inner);
        probes.remove(&self.key);
    }
}

#[derive(Clone, Copy)]
struct ProbeContext<'a> {
    key: &'a (String, String),
    scope: &'a OAuthTokenScope,
    flow: Option<&'a OAuthFlow>,
    epoch: u64,
    backup: &'a OAuthTokenSnapshot,
}

/// Thread-safe in-memory coordinator for MCP OAuth attempt ownership,
/// atomic commit/cancel ordering, rollback, and server-mutation fencing.
pub struct OAuthCoordinator {
    commit_guard: Mutex<()>,
    active: Mutex<ActiveFlows>,
    flows: Mutex<FlowRegistry>,
    in_flight_probes: Mutex<BTreeSet<(String, String)>>,
    server_locks: Mutex<ServerLocks>,
    server_epochs: Mutex<BTreeMap<(String, String), u64>>,
    overflow_server_lock: Arc<Mutex<()>>,
    next_flow_id: AtomicU64,
    next_epoch: AtomicU64,
}

impl Default for OAuthCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl OAuthCoordinator {
    /// Construct an empty coordinator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            commit_guard: Mutex::new(()),
            active: Mutex::new(BTreeMap::new()),
            flows: Mutex::new(BTreeMap::new()),
            in_flight_probes: Mutex::new(BTreeSet::new()),
            server_locks: Mutex::new(BTreeMap::new()),
            server_epochs: Mutex::new(BTreeMap::new()),
            overflow_server_lock: Arc::new(Mutex::new(())),
            next_flow_id: AtomicU64::new(1),
            next_epoch: AtomicU64::new(1),
        }
    }

    fn lock_commit_guard(&self) -> MutexGuard<'_, ()> {
        self.commit_guard
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_active(&self) -> MutexGuard<'_, ActiveFlows> {
        self.active.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_flows(&self) -> MutexGuard<'_, FlowRegistry> {
        self.flows.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_in_flight_probes(&self) -> MutexGuard<'_, BTreeSet<(String, String)>> {
        self.in_flight_probes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_server_locks(&self) -> MutexGuard<'_, ServerLocks> {
        self.server_locks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_server_epochs(&self) -> MutexGuard<'_, BTreeMap<(String, String), u64>> {
        self.server_epochs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    fn allocate_epoch(&self) -> u64 {
        self.next_epoch.fetch_add(1, Ordering::Relaxed)
    }

    fn record_server_epoch_locked(
        &self,
        key: &(String, String),
        epoch: u64,
        active: &ActiveFlows,
        in_flight_probes: &BTreeSet<(String, String)>,
    ) {
        let mut epochs = self.lock_server_epochs();
        if epochs.len() >= MAX_SERVER_LOCKS && !epochs.contains_key(key) {
            // Active owners and in-flight `flow: None` probes still need their
            // epoch entry for commit and rollback identity, so capacity-based
            // retention must keep them even when the table is full.
            epochs.retain(|candidate, _| {
                active.contains_key(candidate) || in_flight_probes.contains(candidate)
            });
        }
        if epochs.len() >= MAX_SERVER_LOCKS
            && !epochs.contains_key(key)
            && let Some(oldest) = epochs.keys().next().cloned()
        {
            epochs.remove(&oldest);
        }
        epochs.insert(key.clone(), epoch);
    }

    fn current_server_epoch_locked(&self, key: &(String, String)) -> Option<u64> {
        self.lock_server_epochs().get(key).copied()
    }

    #[cfg(test)]
    fn active_owner(&self, hermes_home: &str, server_name: &str) -> Option<OAuthFlowId> {
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let active = self.lock_active();
        active.get(&key).copied()
    }

    fn server_lock(&self, server_name: &str, hermes_home: &str) -> Arc<Mutex<()>> {
        if Self::validate_flow_identity(hermes_home, server_name).is_err() {
            return Arc::clone(&self.overflow_server_lock);
        }
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let mut locks = self.lock_server_locks();
        if let Some(lock) = locks.get(&key) {
            return Arc::clone(lock);
        }
        if locks.len() >= MAX_SERVER_LOCKS {
            locks.retain(|_, lock| Arc::strong_count(lock) > 1);
        }
        if locks.len() >= MAX_SERVER_LOCKS {
            return Arc::clone(&self.overflow_server_lock);
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(key, Arc::clone(&lock));
        lock
    }

    fn mark_canceled_unless_committed(flow: &OAuthFlow) -> bool {
        let mut record = flow.lock();
        if record.committed {
            true
        } else {
            record.cancelled = true;
            false
        }
    }

    fn evict_stale_locked(
        &self,
        registry: &mut FlowRegistry,
        active: &mut ActiveFlows,
        in_flight_probes: &BTreeSet<(String, String)>,
        now: Instant,
        protected_key: &(String, String),
    ) {
        let flow_ids: Vec<OAuthFlowId> = registry.keys().copied().collect();
        let mut expired_keys = BTreeSet::new();
        for flow_id in flow_ids {
            let Some(flow) = registry.get(&flow_id).cloned() else {
                continue;
            };
            let key = flow.key();
            let owned = active.get(&key) == Some(&flow_id);
            if owned && &key == protected_key {
                continue;
            }
            let expired = flow.is_expired(now);
            let (worker_done, cancelled, status, committed) = {
                let record = flow.lock();
                (
                    record.worker_done,
                    record.cancelled,
                    record.status.clone(),
                    record.committed,
                )
            };
            let terminal = cancelled || matches!(status.as_str(), "approved" | "error");
            // A canceled or errored flow can still have a worker in flight that
            // must restore the removed server entry and token backup. Evicting it
            // here would bump the per-server epoch and silently fence that
            // rollback, so wait for `worker_done` or the TTL.
            if !(worker_done || expired) {
                continue;
            }
            if expired && !committed && !terminal {
                let mut record = flow.lock();
                if !matches!(record.status.as_str(), "approved" | "error") {
                    "error".clone_into(&mut record.status);
                    record.cancelled = true;
                    record.error = Some(FLOW_EXPIRED_MESSAGE.to_owned());
                }
            }
            registry.remove(&flow_id);
            if owned {
                active.remove(&key);
                expired_keys.insert(key);
            } else if expired && !active.contains_key(&key) {
                expired_keys.insert(key);
            }
        }
        for key in expired_keys {
            let epoch = self.allocate_epoch();
            self.record_server_epoch_locked(&key, epoch, active, in_flight_probes);
        }
    }

    fn validate_flow_identity(hermes_home: &str, server_name: &str) -> Result<(), McpOAuthError> {
        if server_name.len() > MAX_FLOW_SERVER_NAME_BYTES || hermes_home.len() > MAX_FLOW_HOME_BYTES
        {
            return Err(McpOAuthError::CapacityExceeded(format!(
                "MCP OAuth flow identity exceeds the {MAX_FLOW_SERVER_NAME_BYTES}-byte server or {MAX_FLOW_HOME_BYTES}-byte home bound"
            )));
        }
        Ok(())
    }

    /// Number of registered, unfinished flows.
    #[must_use]
    pub fn active_flow_count(&self) -> usize {
        self.lock_flows().len()
    }

    /// Register a new OAuth flow for `(hermes_home, server_name)`.
    ///
    /// A still-running, uncommitted older attempt for the same server is
    /// superseded: the new flow inherits the older attempt's pre-attempt token
    /// snapshot and the older attempt is canceled so it cannot commit later.
    /// A committed older attempt is never inherited or canceled. A `flow: None`
    /// probe holds an exclusive key reservation for its entire lifetime, so
    /// starting a flow for that key is rejected until the probe exits. When the
    /// registry is at capacity, flows whose workers have finished and
    /// TTL-expired flows are reclaimed and fenced with a new per-server epoch
    /// before new capacity is considered. A canceled or errored flow whose
    /// worker is still in flight is never evicted, so its rollback cannot be
    /// fenced out from under it.
    pub fn start_flow(
        &self,
        hermes_home: &str,
        server_name: &str,
    ) -> Result<OAuthFlow, McpOAuthError> {
        self.start_flow_at(hermes_home, server_name, Instant::now())
    }

    fn start_flow_at(
        &self,
        hermes_home: &str,
        server_name: &str,
        now: Instant,
    ) -> Result<OAuthFlow, McpOAuthError> {
        Self::validate_flow_identity(hermes_home, server_name)?;
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let commit_guard = self.lock_commit_guard();
        let (flow, older) = {
            let mut registry = self.lock_flows();
            let mut active = self.lock_active();
            let in_flight_probes = self.lock_in_flight_probes();
            if in_flight_probes.contains(&key) {
                return Err(McpOAuthError::AttemptCanceled);
            }
            if registry.len() >= MAX_ACTIVE_OAUTH_FLOWS {
                self.evict_stale_locked(&mut registry, &mut active, &in_flight_probes, now, &key);
            }
            if registry.len() >= MAX_ACTIVE_OAUTH_FLOWS {
                return Err(McpOAuthError::CapacityExceeded(format!(
                    "MCP OAuth flow capacity of {MAX_ACTIVE_OAUTH_FLOWS} reached"
                )));
            }
            let flow_id = OAuthFlowId(self.next_flow_id.fetch_add(1, Ordering::Relaxed));
            let epoch = self.allocate_epoch();
            let flow = OAuthFlow::new(flow_id, epoch, hermes_home, server_name, now);
            let older_id = active.insert(key.clone(), flow_id);
            let older = older_id.and_then(|id| registry.get(&id).cloned());
            registry.insert(flow_id, flow.clone());
            self.record_server_epoch_locked(&key, epoch, &active, &in_flight_probes);
            (flow, older)
        };
        if let Some(older) = older
            && !older.is_worker_done()
        {
            if !older.is_committed() {
                // A superseding chain must keep reaching the original
                // pre-attempt backup: when the superseded flow never probed it
                // only carries the backup it inherited from its predecessor.
                flow.set_inherited_backup(older.backup().or_else(|| older.inherited_backup()));
                flow.set_previous_entry(older.previous_entry());
            }
            let committed = Self::mark_canceled_unless_committed(&older);
            if !committed {
                older.mark_error("canceled", true);
            }
        }
        drop(commit_guard);
        Ok(flow)
    }

    /// Cancel a flow attempt.
    ///
    /// Returns `true` when the attempt had already committed: the authorization
    /// stays in place. Otherwise the attempt is marked canceled and `false` is
    /// returned.
    pub fn cancel_attempt(&self, flow: &OAuthFlow) -> bool {
        let committed = {
            let _commit_guard = self.lock_commit_guard();
            Self::mark_canceled_unless_committed(flow)
        };
        if committed {
            return true;
        }
        flow.mark_error("canceled", true);
        false
    }

    /// Serialize a config/runtime mutation for `(hermes_home, server_name)` and
    /// cancel any in-flight OAuth attempt for that server before mutating.
    ///
    /// The per-server lock is held around the caller-supplied `mutate` closure,
    /// while the global commit guard is released first. This prevents a slow or
    /// re-entrant mutation (for example, one that starts an OAuth flow for another
    /// server) from stalling unrelated servers or deadlocking the coordinator.
    pub fn fence_server_mutation<T>(
        &self,
        server_name: &str,
        hermes_home: &str,
        mutate: impl FnOnce() -> T,
    ) -> T {
        let server_lock = self.server_lock(server_name, hermes_home);
        let _server_guard = server_lock.lock().unwrap_or_else(PoisonError::into_inner);
        {
            let _commit_guard = self.lock_commit_guard();
            let key = (hermes_home.to_owned(), server_name.to_owned());
            let stale = {
                let registry = self.lock_flows();
                let mut active = self.lock_active();
                let in_flight_probes = self.lock_in_flight_probes();
                let stale_id = active.remove(&key);
                let epoch = self.allocate_epoch();
                self.record_server_epoch_locked(&key, epoch, &active, &in_flight_probes);
                stale_id.and_then(|id| registry.get(&id).cloned())
            };
            if let Some(stale) = stale {
                let committed = Self::mark_canceled_unless_committed(&stale);
                if !committed {
                    stale.mark_error("canceled", true);
                }
            }
        }
        mutate()
    }

    fn begin_probe<'a>(
        &'a self,
        key: &(String, String),
        flow: Option<&OAuthFlow>,
    ) -> Result<(u64, Option<ProbeReservation<'a>>), McpOAuthError> {
        let _commit_guard = self.lock_commit_guard();
        if let Some(flow) = flow {
            if flow.is_cancelled() {
                return Err(McpOAuthError::AttemptCanceled);
            }
            let epoch = flow.epoch();
            if !self.probe_identity_current(key, Some(flow), epoch) {
                return Err(McpOAuthError::AttemptCanceled);
            }
            return Ok((epoch, None));
        }
        let active = self.lock_active();
        let mut probes = self.lock_in_flight_probes();
        if active.contains_key(key) || probes.contains(key) {
            return Err(McpOAuthError::AttemptCanceled);
        }
        let epoch = self.allocate_epoch();
        self.record_server_epoch_locked(key, epoch, &active, &probes);
        probes.insert(key.clone());
        Ok((
            epoch,
            Some(ProbeReservation {
                probes: &self.in_flight_probes,
                key: key.clone(),
            }),
        ))
    }

    fn probe_identity_current(
        &self,
        key: &(String, String),
        flow: Option<&OAuthFlow>,
        epoch: u64,
    ) -> bool {
        if flow.is_some_and(OAuthFlow::is_committed) {
            return false;
        }
        let active = self.lock_active();
        let identity_matches = match flow {
            Some(flow) => active.get(key).copied() == Some(flow.id()),
            None => !active.contains_key(key),
        };
        if !identity_matches {
            return false;
        }
        drop(active);
        self.current_server_epoch_locked(key) == Some(epoch)
    }

    fn remove_probe_entry(
        &self,
        context: ProbeContext<'_>,
        manager: &dyn OAuthServerManager,
    ) -> Result<Option<Value>, McpOAuthError> {
        let _commit_guard = self.lock_commit_guard();
        if context.flow.is_some_and(OAuthFlow::is_cancelled)
            || !self.probe_identity_current(context.key, context.flow, context.epoch)
        {
            return Err(McpOAuthError::AttemptCanceled);
        }
        let removed = manager.remove_for(context.scope);
        if let Some(flow) = context.flow
            && let Some(entry) = removed.as_ref()
        {
            flow.set_previous_entry(Some(entry.clone()));
        }
        Ok(removed)
    }

    fn probe_was_canceled_or_superseded(&self, context: ProbeContext<'_>) -> bool {
        let _commit_guard = self.lock_commit_guard();
        context.flow.is_some_and(OAuthFlow::is_cancelled)
            || !self.probe_identity_current(context.key, context.flow, context.epoch)
    }

    fn rollback_probe(
        &self,
        context: ProbeContext<'_>,
        previous_entry: Option<&Value>,
        store: &dyn OAuthTokenStore,
        manager: &dyn OAuthServerManager,
    ) {
        let _commit_guard = self.lock_commit_guard();
        if !self.probe_identity_current(context.key, context.flow, context.epoch) {
            return;
        }
        let _ = store.restore_for(context.scope, context.backup);
        manager.restore_entry(&context.key.1, previous_entry, &context.key.0);
    }

    fn commit_probe(
        &self,
        context: ProbeContext<'_>,
        cfg: &Map<String, Value>,
        manager: &dyn OAuthServerManager,
    ) -> Result<(), McpOAuthError> {
        let _commit_guard = self.lock_commit_guard();
        let _flow_gate = context.flow.map(OAuthFlow::lock_commit_gate);
        if context.flow.is_some_and(OAuthFlow::is_cancelled)
            || !self.probe_identity_current(context.key, context.flow, context.epoch)
        {
            return Err(McpOAuthError::AttemptCanceled);
        }
        if context
            .flow
            .is_some_and(|flow| matches!(flow.lock().status.as_str(), "approved" | "error"))
        {
            return Err(McpOAuthError::Flow {
                message: "OAuth flow already ended".to_owned(),
                failure_class: None,
            });
        }
        if !manager.save_server_for(context.scope, cfg) {
            return Err(McpOAuthError::ConfigRejected {
                server_name: context.key.1.clone(),
            });
        }
        if let Some(flow) = context.flow {
            flow.set_committed(true);
            flow.clear_previous_entry();
        }
        Ok(())
    }

    #[cfg(test)]
    fn commit(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
        flow: Option<&OAuthFlow>,
        manager: &dyn OAuthServerManager,
    ) -> Result<(), McpOAuthError> {
        let key = flow.map_or_else(|| (String::new(), server_name.to_owned()), OAuthFlow::key);
        let scope = OAuthTokenScope::from_config(&key.0, server_name, cfg)?;
        let epoch = flow.map_or(0, OAuthFlow::epoch);
        let backup = OAuthTokenSnapshot::empty().bind_scope(&scope);
        let context = ProbeContext {
            key: &key,
            scope: &scope,
            flow,
            epoch,
            backup: &backup,
        };
        self.commit_probe(context, cfg, manager)
    }

    fn complete_probe_success(
        &self,
        context: ProbeContext<'_>,
        cfg: &Map<String, Value>,
        manager: &dyn OAuthServerManager,
        store: &dyn OAuthTokenStore,
        tools: Vec<OAuthToolSummary>,
        previous_entry: Option<&Value>,
    ) -> Result<(), McpOAuthError> {
        if self.probe_was_canceled_or_superseded(context) {
            self.rollback_probe(context, previous_entry, store, manager);
            return Err(McpOAuthError::AttemptCanceled);
        }
        if !store.tokens_present_for(context.scope) {
            if let Some(flow) = context.flow {
                flow.set_failure_class(Some("auth_required".to_owned()));
            }
            self.rollback_probe(context, previous_entry, store, manager);
            return Err(auth_required_error());
        }
        if let Err(error) = self.commit_probe(context, cfg, manager) {
            self.rollback_probe(context, previous_entry, store, manager);
            return Err(error);
        }
        if let Some(flow) = context.flow {
            flow.mark_approved(tools, String::new())?;
        }
        Ok(())
    }

    fn complete_probe_failure(
        &self,
        context: ProbeContext<'_>,
        cfg: &Map<String, Value>,
        manager: &dyn OAuthServerManager,
        store: &dyn OAuthTokenStore,
        failure: OAuthProbeFailure,
        previous_entry: Option<&Value>,
    ) -> Result<(), McpOAuthError> {
        if self.probe_was_canceled_or_superseded(context) {
            self.rollback_probe(context, previous_entry, store, manager);
            return Err(McpOAuthError::AttemptCanceled);
        }
        if failure.initialized && store.tokens_present_for(context.scope) {
            if let Err(error) = self.commit_probe(context, cfg, manager) {
                self.rollback_probe(context, previous_entry, store, manager);
                return Err(error);
            }
            if let Some(flow) = context.flow {
                flow.mark_approved(Vec::new(), failure.message)?;
            }
            return Ok(());
        }
        if let Some(flow) = context.flow {
            flow.set_failure_class(failure.failure_class.clone());
        }
        self.rollback_probe(context, previous_entry, store, manager);
        Err(McpOAuthError::Flow {
            message: bounded_redacted_error(&failure.message),
            failure_class: bounded_failure_class(failure.failure_class),
        })
    }

    /// Probe an MCP server and roll back unauthorized or failed attempts.
    ///
    /// The pre-attempt token snapshot and removed server entry are restored
    /// unless a newer attempt, epoch, or server-mutation fence owns the same
    /// `(hermes_home, server_name)`. A `flow: None` probe is rejected while an
    /// active flow exists and is itself fenced by a per-server epoch; it also
    /// reserves the key until it exits, so concurrent `flow: None` probes and
    /// new flows for that key are rejected, and the reservation pins its epoch
    /// entry against capacity-based eviction so unrelated server mutations
    /// cannot fence a live probe's commit or rollback. An answer to
    /// `initialize` is accepted only when a scoped OAuth token landed; a
    /// missing token raises an `auth_required` flow error and rolls back.
    /// Authorization commits atomically against [`Self::cancel_attempt`].
    pub fn probe_with_rollback(
        &self,
        server_name: &str,
        cfg: &Map<String, Value>,
        hermes_home: &str,
        flow: Option<&OAuthFlow>,
        store: &dyn OAuthTokenStore,
        manager: &dyn OAuthServerManager,
        probe: &dyn OAuthProbe,
    ) -> Result<(), McpOAuthError> {
        Self::validate_flow_identity(hermes_home, server_name)?;
        let scope = OAuthTokenScope::from_config(hermes_home, server_name, cfg)?;
        let key = (hermes_home.to_owned(), server_name.to_owned());
        let (epoch, _reservation) = self.begin_probe(&key, flow)?;
        let backup = flow
            .and_then(OAuthFlow::inherited_backup)
            .filter(|snapshot| snapshot.matches_scope(&scope))
            .unwrap_or_else(|| store.snapshot_for(&scope));
        if let Some(flow) = flow {
            flow.set_backup(backup.clone());
        }
        let context = ProbeContext {
            key: &key,
            scope: &scope,
            flow,
            epoch,
            backup: &backup,
        };
        let removed_entry = self.remove_probe_entry(context, manager)?;
        let previous_entry = removed_entry.or_else(|| flow.and_then(OAuthFlow::previous_entry));
        let probe_result = probe.probe_tools(server_name, cfg);
        if self.probe_was_canceled_or_superseded(context) {
            self.rollback_probe(context, previous_entry.as_ref(), store, manager);
            return Err(McpOAuthError::AttemptCanceled);
        }
        match probe_result {
            Ok(tools) => self.complete_probe_success(
                context,
                cfg,
                manager,
                store,
                tools,
                previous_entry.as_ref(),
            ),
            Err(failure) => self.complete_probe_failure(
                context,
                cfg,
                manager,
                store,
                failure,
                previous_entry.as_ref(),
            ),
        }
    }

    /// Remove a finished flow from the coordinator registry and active owner
    /// slot, marking its worker done and fencing any late rollback with a new
    /// per-server epoch.
    pub fn finish_flow(&self, flow_id: OAuthFlowId) {
        let _commit_guard = self.lock_commit_guard();
        let removed = {
            let mut registry = self.lock_flows();
            registry.remove(&flow_id)
        };
        let Some(flow) = removed else {
            return;
        };
        let key = flow.key();
        {
            let mut record = flow.lock();
            record.worker_done = true;
            record.previous_entry = None;
        }
        let mut active = self.lock_active();
        if active.get(&key) == Some(&flow_id) {
            active.remove(&key);
            let in_flight_probes = self.lock_in_flight_probes();
            let epoch = self.allocate_epoch();
            self.record_server_epoch_locked(&key, epoch, &active, &in_flight_probes);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use serde_json::json;

    use super::*;

    #[test]
    fn provider_store_admits_only_the_plugins_own_name_and_shipment() {
        let registry = ProviderStoreRegistry {
            core_provider_ids: BTreeSet::from(["openrouter".to_owned(), "deepseek".to_owned()]),
            plugin_owned_providers: BTreeMap::from([
                ("tunes".to_owned(), "tunes".to_owned()),
                ("shared-kit".to_owned(), "zulu".to_owned()),
            ]),
        };
        assert_eq!(provider_store_problem("tunes", "tunes", &registry), None);
        let foreign_name = provider_store_problem("other", "tunes", &registry);
        assert!(
            foreign_name
                .as_ref()
                .is_some_and(|problem| problem.contains("the plugin's own name")),
            "{foreign_name:?}"
        );
        let core = provider_store_problem("openrouter", "openrouter", &registry);
        assert!(
            core.as_ref().is_some_and(
                |problem| problem.contains("cannot use the record of a Hermes provider")
            ),
            "{core:?}"
        );
        let other_plugin = provider_store_problem("shared-kit", "shared-kit", &registry);
        assert!(
            other_plugin.as_ref().is_some_and(
                |problem| problem.contains("cannot use the record of a Hermes provider")
            ),
            "{other_plugin:?}"
        );
        let unknown = ProviderStoreRegistry {
            core_provider_ids: BTreeSet::new(),
            plugin_owned_providers: BTreeMap::new(),
        };
        assert_eq!(provider_store_problem("tunes", "tunes", &unknown), None);
    }

    #[test]
    fn plugin_provider_grants_require_a_fingerprint_on_a_non_core_slot() {
        let registry = ProviderStoreRegistry {
            core_provider_ids: BTreeSet::from(["openrouter".to_owned()]),
            plugin_owned_providers: BTreeMap::new(),
        };
        assert!(is_plugin_provider_grant(
            &json!({"fingerprint": "abc", "access_token": "at-1"}),
            "tunes",
            &registry
        ));
        assert!(!is_plugin_provider_grant(
            &json!({"access_token": "at-1"}),
            "tunes",
            &registry
        ));
        assert!(!is_plugin_provider_grant(
            &json!({"fingerprint": ""}),
            "tunes",
            &registry
        ));
        assert!(!is_plugin_provider_grant(
            &json!({"fingerprint": 7}),
            "tunes",
            &registry
        ));
        assert!(!is_plugin_provider_grant(
            &json!({"fingerprint": "abc"}),
            "openrouter",
            &registry
        ));
        assert!(!is_plugin_provider_grant(
            &json!([1, 2]),
            "tunes",
            &registry
        ));
    }

    #[derive(Default)]
    struct FakeBackend {
        entries: Mutex<BTreeMap<(String, String), Value>>,
        tokens: Mutex<BTreeMap<OAuthTokenScope, Option<String>>>,
        save_accepts: AtomicBool,
        saves: Mutex<Vec<(OAuthTokenScope, Map<String, Value>)>>,
        removes: AtomicUsize,
    }

    impl FakeBackend {
        fn new() -> Self {
            let backend = Self::default();
            backend.save_accepts.store(true, Ordering::SeqCst);
            backend
        }

        fn default_scope(server_name: &str) -> OAuthTokenScope {
            OAuthTokenScope::from_url("home", server_name, "https://mcp.example.invalid/v1", None)
                .expect("valid default test scope")
        }

        fn with_entry(self, hermes_home: &str, server_name: &str, entry: Value) -> Self {
            self.entries
                .lock()
                .unwrap()
                .insert((hermes_home.to_owned(), server_name.to_owned()), entry);
            self
        }

        fn with_tokens(self, server_name: &str, payload: Option<&str>) -> Self {
            self.with_scoped_tokens(Self::default_scope(server_name), payload)
        }

        fn with_scoped_tokens(self, scope: OAuthTokenScope, payload: Option<&str>) -> Self {
            self.tokens
                .lock()
                .unwrap()
                .insert(scope, payload.map(str::to_owned));
            self
        }

        fn entry(&self, hermes_home: &str, server_name: &str) -> Option<Value> {
            self.entries
                .lock()
                .unwrap()
                .get(&(hermes_home.to_owned(), server_name.to_owned()))
                .cloned()
        }

        fn token_payload(&self, server_name: &str) -> Option<String> {
            self.token_payload_for(&Self::default_scope(server_name))
        }

        fn token_payload_for(&self, scope: &OAuthTokenScope) -> Option<String> {
            self.tokens.lock().unwrap().get(scope).cloned().flatten()
        }

        fn set_token_payload(&self, server_name: &str, payload: Option<&str>) {
            self.set_token_for(&Self::default_scope(server_name), payload);
        }

        fn set_token_for(&self, scope: &OAuthTokenScope, payload: Option<&str>) {
            self.tokens
                .lock()
                .unwrap()
                .insert(scope.clone(), payload.map(str::to_owned));
        }

        fn save_count(&self) -> usize {
            self.saves.lock().unwrap().len()
        }

        fn remove_count(&self) -> usize {
            self.removes.load(Ordering::SeqCst)
        }
    }

    impl OAuthTokenStore for FakeBackend {
        fn snapshot_for(&self, scope: &OAuthTokenScope) -> OAuthTokenSnapshot {
            match self.token_payload_for(scope) {
                Some(payload) => OAuthTokenSnapshot::from_scoped_payload(scope, payload),
                None => OAuthTokenSnapshot::empty().bind_scope(scope),
            }
        }

        fn restore_for(&self, scope: &OAuthTokenScope, snapshot: &OAuthTokenSnapshot) -> bool {
            if !snapshot.matches_scope(scope) {
                return false;
            }
            self.tokens
                .lock()
                .unwrap()
                .insert(scope.clone(), snapshot.payload().map(str::to_owned));
            true
        }

        fn tokens_present_for(&self, scope: &OAuthTokenScope) -> bool {
            self.token_payload_for(scope)
                .is_some_and(|value| !value.is_empty())
        }
    }

    impl OAuthServerManager for FakeBackend {
        fn remove_for(&self, scope: &OAuthTokenScope) -> Option<Value> {
            self.removes.fetch_add(1, Ordering::SeqCst);
            self.tokens.lock().unwrap().insert(scope.clone(), None);
            self.entries.lock().unwrap().remove(&(
                scope.hermes_home().to_owned(),
                scope.server_name().to_owned(),
            ))
        }

        fn restore_entry(&self, server_name: &str, entry: Option<&Value>, hermes_home: &str) {
            if let Some(entry) = entry {
                self.entries
                    .lock()
                    .unwrap()
                    .entry((hermes_home.to_owned(), server_name.to_owned()))
                    .or_insert_with(|| entry.clone());
            }
        }

        fn save_server_for(&self, scope: &OAuthTokenScope, cfg: &Map<String, Value>) -> bool {
            if !self.save_accepts.load(Ordering::SeqCst) {
                return false;
            }
            let Ok(config_scope) =
                OAuthTokenScope::from_config(scope.hermes_home(), scope.server_name(), cfg)
            else {
                return false;
            };
            if &config_scope != scope {
                return false;
            }
            self.saves
                .lock()
                .unwrap()
                .push((scope.clone(), cfg.clone()));
            true
        }
    }

    struct FakeProbe<F> {
        outcome: F,
    }

    impl<F> FakeProbe<F>
    where
        F: Fn(&str, &Map<String, Value>) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>
            + Send
            + Sync,
    {
        fn new(outcome: F) -> Self {
            Self { outcome }
        }
    }

    impl<F> OAuthProbe for FakeProbe<F>
    where
        F: Fn(&str, &Map<String, Value>) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure>
            + Send
            + Sync,
    {
        fn probe_tools(
            &self,
            server_name: &str,
            cfg: &Map<String, Value>,
        ) -> Result<Vec<OAuthToolSummary>, OAuthProbeFailure> {
            (self.outcome)(server_name, cfg)
        }
    }

    fn test_cfg() -> Map<String, Value> {
        Map::from_iter([(
            "url".to_owned(),
            Value::String("https://mcp.example.invalid/v1".to_owned()),
        )])
    }

    fn tool(name: &str, description: &str) -> OAuthToolSummary {
        OAuthToolSummary {
            name: name.to_owned(),
            description: description.to_owned(),
        }
    }

    #[test]
    fn validate_client_redirect_uri_accepts_explicit_default_http_port() {
        assert_eq!(
            validate_client_redirect_uri("http://127.0.0.1:80/callback").unwrap(),
            "http://127.0.0.1:80/callback"
        );
        assert_eq!(
            validate_client_redirect_uri("http://localhost:80").unwrap(),
            "http://localhost:80/callback"
        );
        assert_eq!(
            validate_client_redirect_uri("http://[::1]:80/cb").unwrap(),
            "http://[::1]:80/cb"
        );
    }

    #[test]
    fn pinned_redirect_port_80_is_accepted() {
        let cfg = json!({"oauth": {"client_id": "client", "redirect_port": 80}});
        assert!(pinned_loopback(&cfg));
        assert_eq!(
            pinned_redirect_uri(&cfg).unwrap(),
            "http://127.0.0.1:80/callback"
        );
        assert_eq!(
            choose_redirect_uri(&cfg, None, 0).unwrap(),
            CallbackSelection {
                redirect_uri: "http://127.0.0.1:80/callback".to_owned(),
                uses_ephemeral: false,
            }
        );
    }

    #[test]
    fn validate_client_redirect_uri_rejects_missing_or_empty_port() {
        for uri in [
            "http://127.0.0.1/callback",
            "http://127.0.0.1:/callback",
            "http://localhost/callback",
            "http://[::1]/callback",
            "http://127.0.0.1:0/callback",
        ] {
            assert!(
                matches!(
                    validate_client_redirect_uri(uri),
                    Err(McpOAuthError::InvalidRedirectUri(_))
                ),
                "{uri} should be rejected"
            );
        }
    }

    #[test]
    fn probe_with_rollback_restores_on_no_token_auth_required() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe = FakeProbe::new(|_, _| Ok(vec![tool("search", "Search notes")]));

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::Flow {
                message: AUTH_REQUIRED_MESSAGE.to_owned(),
                failure_class: Some("auth_required".to_owned()),
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(backend.save_count(), 0);
        assert!(!flow.is_committed());
        assert_eq!(flow.failure_class().as_deref(), Some("auth_required"));
    }

    #[test]
    fn probe_with_rollback_restores_on_probe_error() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe = FakeProbe::new(|_, _| {
            Err(OAuthProbeFailure {
                message: "connection refused".to_owned(),
                initialized: false,
                failure_class: Some("connect_failed".to_owned()),
            })
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::Flow {
                message: "connection refused".to_owned(),
                failure_class: Some("connect_failed".to_owned()),
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(backend.save_count(), 0);
        assert!(!flow.is_committed());
        assert_eq!(flow.failure_class().as_deref(), Some("connect_failed"));
    }

    #[test]
    fn probe_with_rollback_commits_authorization_before_exposing_discovery() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("fresh-token"));
            Ok(vec![tool("search", "Search notes")])
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();

        assert_eq!(backend.save_count(), 1);
        assert_eq!(flow.snapshot().status, "approved");
        let poll = flow.poll();
        assert_eq!(poll.status, "approved");
        assert_eq!(poll.tools, vec!["search".to_owned()]);
        assert_eq!(poll.discovery_error, "");
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fresh-token")
        );
    }

    #[test]
    fn initialized_failure_with_token_commits_and_records_discovery_error() {
        let backend = FakeBackend::new().with_entry(
            "home",
            "notes",
            json!({"url": "https://mcp.example.invalid/v1"}),
        );
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("fresh-token"));
            Err(OAuthProbeFailure {
                message: "tools/list failed".to_owned(),
                initialized: true,
                failure_class: None,
            })
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();

        assert_eq!(backend.save_count(), 1);
        assert!(flow.is_committed());
        let poll = flow.poll();
        assert_eq!(poll.status, "approved");
        assert_eq!(poll.tools, Vec::<String>::new());
        assert_eq!(poll.discovery_error, "tools/list failed");
    }

    #[test]
    fn cancel_before_commit_aborts_and_rolls_back() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_flow = flow.clone();
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("fresh-token"));
            assert!(!probe_coordinator.cancel_attempt(&probe_flow));
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(!flow.is_committed());
        assert!(flow.is_cancelled());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert_eq!(flow.snapshot().status, "error");
        assert_eq!(flow.snapshot().error.as_deref(), Some("canceled"));
    }

    #[test]
    fn cancel_after_commit_keeps_authorization() {
        let backend = FakeBackend::new().with_entry(
            "home",
            "notes",
            json!({"url": "https://mcp.example.invalid/v1"}),
        );
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("fresh-token"));
            Ok(vec![tool("search", "Search notes")])
        });

        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();
        assert!(flow.is_committed());
        assert!(coordinator.cancel_attempt(&flow));
        assert_eq!(flow.snapshot().status, "approved");
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fresh-token")
        );
        assert_eq!(backend.save_count(), 1);
    }

    #[test]
    fn committed_flow_rejects_reprobe_and_late_error() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("committed-token"));
            Ok(vec![tool("search", "Search notes")])
        });
        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap();
        assert!(flow.is_committed());
        flow.mark_error("late worker failure", true);
        assert_eq!(flow.snapshot().status, "approved");
        assert!(!flow.is_cancelled());

        let probe_called = AtomicBool::new(false);
        let second_probe = FakeProbe::new(|_, _| {
            probe_called.store(true, Ordering::SeqCst);
            Ok(Vec::new())
        });
        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &second_probe,
            )
            .unwrap_err();
        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(!probe_called.load(Ordering::SeqCst));
        assert_eq!(backend.save_count(), 1);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("committed-token")
        );
    }

    #[test]
    fn new_flow_does_not_inherit_stale_backup_from_committed_older_flow() {
        let backend = FakeBackend::new().with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let committed_flow = coordinator.start_flow("home", "notes").unwrap();
        let first_backend = &backend;
        let first_probe = FakeProbe::new(move |_, _| {
            first_backend.set_token_payload("notes", Some("committed-token"));
            Ok(vec![tool("search", "Search notes")])
        });
        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&committed_flow),
                &backend,
                &backend,
                &first_probe,
            )
            .unwrap();
        assert!(committed_flow.is_committed());

        let replacement_flow = coordinator.start_flow("home", "notes").unwrap();
        assert!(!replacement_flow.is_committed());
        let second_probe = FakeProbe::new(move |_, _| {
            Err(OAuthProbeFailure {
                message: "replacement failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&replacement_flow),
                &backend,
                &backend,
                &second_probe,
            )
            .unwrap_err();
        assert_eq!(
            error,
            McpOAuthError::Flow {
                message: "replacement failed".to_owned(),
                failure_class: None,
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("committed-token")
        );
        assert_eq!(backend.save_count(), 1);
    }

    #[test]
    fn config_rejection_rolls_back_tokens_and_server_entry() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        backend.save_accepts.store(false, Ordering::SeqCst);
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("fresh-token"));
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(
            error,
            McpOAuthError::ConfigRejected {
                server_name: "notes".to_owned()
            }
        );
        assert!(!flow.is_committed());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
    }

    #[test]
    fn superseded_attempt_inherits_backup_and_cannot_overwrite_newer_tokens() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("original-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let older_flow = coordinator.start_flow("home", "notes").unwrap();

        let newer_flow_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_slot = Arc::clone(&newer_flow_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("older-partial-token"));
            let newer = probe_coordinator.start_flow("home", "notes").unwrap();
            *probe_slot.lock().unwrap() = Some(newer);
            Ok(vec![tool("older", "Older attempt tool")])
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&older_flow),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();

        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(older_flow.is_cancelled());
        // The older attempt must not restore its backup over the newer attempt.
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("older-partial-token")
        );
        let newer_flow = newer_flow_slot
            .lock()
            .unwrap()
            .clone()
            .expect("newer flow registered during older probe");

        let newer_probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("newer-partial-token"));
            Err(OAuthProbeFailure {
                message: "newer probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let newer_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&newer_flow),
                &backend,
                &backend,
                &newer_probe,
            )
            .unwrap_err();
        assert_eq!(
            newer_error,
            McpOAuthError::Flow {
                message: "newer probe failed".to_owned(),
                failure_class: None,
            }
        );
        // The newer attempt's inherited backup is the state before either attempt.
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("original-token")
        );
    }

    #[test]
    fn rapid_superseding_chain_restores_original_pre_attempt_backup() {
        let original_token = ["original", "-pre", "-attempt", "-token"].concat();
        let original_entry = json!({"url": "https://mcp.example.invalid/v1"});
        let backend = FakeBackend::new()
            .with_entry("home", "notes", original_entry.clone())
            .with_tokens("notes", Some(original_token.as_str()));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let flow_a = coordinator.start_flow("home", "notes").unwrap();

        let flow_c_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_slot = Arc::clone(&flow_c_slot);
        let superseded_partial = ["superseded", "-chain", "-partial"].concat();
        let older_probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some(superseded_partial.as_str()));
            // Flow B supersedes A and inherits A's pre-attempt backup, then
            // flow C supersedes B before B ever enters probe_with_rollback.
            let _flow_b = probe_coordinator.start_flow("home", "notes").unwrap();
            let flow_c = probe_coordinator.start_flow("home", "notes").unwrap();
            *probe_slot.lock().unwrap() = Some(flow_c);
            Err(OAuthProbeFailure {
                message: "superseded chain probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow_a),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();
        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(flow_a.is_cancelled());

        let flow_c = flow_c_slot
            .lock()
            .unwrap()
            .clone()
            .expect("flow C registered during flow A probe");
        let newest_partial = ["newest", "-chain", "-partial"].concat();
        let newest_probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some(newest_partial.as_str()));
            Err(OAuthProbeFailure {
                message: "newest chain probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let newest_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow_c),
                &backend,
                &backend,
                &newest_probe,
            )
            .unwrap_err();
        assert_eq!(
            newest_error,
            McpOAuthError::Flow {
                message: "newest chain probe failed".to_owned(),
                failure_class: None,
            }
        );
        assert!(!flow_c.is_committed());
        // Flow C must roll all the way back to the state before flow A, not
        // to the partial state flow A left behind when it was fenced.
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some(original_token.as_str())
        );
        assert_eq!(backend.entry("home", "notes"), Some(original_entry));
    }

    #[test]
    fn fence_server_mutation_cancels_active_flow_before_mutating() {
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let flow_for_mutation = flow.clone();
        let mutated = coordinator.fence_server_mutation("notes", "home", move || {
            assert!(flow_for_mutation.is_cancelled());
            42
        });
        assert_eq!(mutated, 42);
        assert!(flow.is_cancelled());
        let snapshot = flow.snapshot();
        assert_eq!(snapshot.status, "error");
        assert_eq!(snapshot.error.as_deref(), Some("canceled"));
        assert!(!coordinator.cancel_attempt(&flow));
    }

    #[test]
    fn active_flow_capacity_is_bounded_and_finish_releases_slots() {
        let coordinator = OAuthCoordinator::new();
        let mut started_flows = Vec::with_capacity(MAX_ACTIVE_OAUTH_FLOWS);
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS {
            let flow = coordinator
                .start_flow("home", &format!("server-{index}"))
                .unwrap();
            started_flows.push(flow);
        }
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let error = coordinator.start_flow("home", "overflow").unwrap_err();
        assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));

        let first_id = started_flows[0].id();
        coordinator.finish_flow(first_id);
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS - 1);
        assert!(started_flows[0].is_worker_done());
        assert!(coordinator.start_flow("home", "replacement").is_ok());
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
    }

    #[test]
    fn probe_with_rollback_returns_canceled_before_removing_or_probing() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        assert!(!coordinator.cancel_attempt(&flow));
        let probe_called = AtomicBool::new(false);
        let probe = FakeProbe::new(|_, _| {
            probe_called.store(true, Ordering::SeqCst);
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert_eq!(backend.remove_count(), 0);
        assert!(!probe_called.load(Ordering::SeqCst));
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        assert!(flow.is_cancelled());
        assert!(!flow.is_committed());
    }

    #[test]
    fn stale_undo_after_fence_does_not_overwrite_fenced_mutation() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_backend = &backend;
        let probe_coordinator = &coordinator;
        let probe = FakeProbe::new(move |_, _| {
            probe_coordinator.fence_server_mutation("notes", "home", || {
                probe_backend.entries.lock().unwrap().insert(
                    ("home".to_owned(), "notes".to_owned()),
                    json!({"url": "https://mcp.example.invalid/fenced"}),
                );
                probe_backend.set_token_payload("notes", Some("fenced-token"));
            });
            Ok(vec![tool("fenced", "Fenced tool")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(flow.is_cancelled());
        assert_eq!(backend.save_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fenced-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/fenced"}))
        );
    }

    #[test]
    fn stale_undo_after_superseding_flow_finishes_does_not_overwrite_new_state() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let older_flow = coordinator.start_flow("home", "notes").unwrap();
        let newer_flow_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = &coordinator;
        let probe_slot = Arc::clone(&newer_flow_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            let newer = probe_coordinator.start_flow("home", "notes").unwrap();
            probe_backend.set_token_payload("notes", Some("newer-token"));
            probe_backend.entries.lock().unwrap().insert(
                ("home".to_owned(), "notes".to_owned()),
                json!({"url": "https://mcp.example.invalid/newer"}),
            );
            probe_coordinator
                .commit("notes", &test_cfg(), Some(&newer), probe_backend)
                .unwrap();
            newer
                .mark_approved(vec![tool("newer", "Newer tool")], String::new())
                .unwrap();
            probe_coordinator.finish_flow(newer.id());
            *probe_slot.lock().unwrap() = Some(newer);
            Ok(vec![tool("older", "Older tool")])
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&older_flow),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();

        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(older_flow.is_cancelled());
        assert!(coordinator.active_owner("home", "notes").is_none());
        let newer_flow = newer_flow_slot
            .lock()
            .unwrap()
            .clone()
            .expect("newer flow registered during older probe");
        assert!(newer_flow.is_committed());
        assert_eq!(newer_flow.poll().status, "approved");
        assert_eq!(backend.save_count(), 1);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("newer-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/newer"}))
        );
    }

    #[test]
    fn fence_after_commit_preserves_flow_and_allows_approval() {
        let backend = FakeBackend::new();
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        coordinator
            .commit("notes", &test_cfg(), Some(&flow), &backend)
            .unwrap();
        assert!(flow.is_committed());

        let flow_for_mutation = flow.clone();
        coordinator.fence_server_mutation("notes", "home", move || {
            assert!(!flow_for_mutation.is_cancelled());
        });

        assert!(!flow.is_cancelled());
        assert_eq!(flow.snapshot().status, "starting");
        flow.mark_approved(vec![tool("search", "Search notes")], String::new())
            .unwrap();
        assert_eq!(flow.poll().status, "approved");
    }

    #[test]
    fn mark_approved_rejects_canceled_flow() {
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        coordinator.fence_server_mutation("notes", "home", || {});
        assert!(flow.is_cancelled());
        let error = flow
            .mark_approved(vec![tool("search", "Search notes")], String::new())
            .unwrap_err();
        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert_eq!(flow.snapshot().status, "error");
    }

    #[test]
    fn server_locks_prune_unreferenced_entries_and_fall_back_to_overflow() {
        let coordinator = OAuthCoordinator::new();
        let pinned = coordinator.server_lock("pinned", "home");
        for index in 0..MAX_SERVER_LOCKS - 1 {
            let lock = coordinator.server_lock(&format!("server-{index}"), "home");
            drop(lock);
        }
        assert_eq!(coordinator.lock_server_locks().len(), MAX_SERVER_LOCKS);

        let replacement = coordinator.server_lock("replacement", "home");
        {
            let locks = coordinator.lock_server_locks();
            assert_eq!(locks.len(), 2);
            assert!(Arc::ptr_eq(
                &pinned,
                locks
                    .get(&("home".to_owned(), "pinned".to_owned()))
                    .expect("pinned lock retained")
            ));
            assert!(locks.contains_key(&("home".to_owned(), "replacement".to_owned())));
        }
        assert!(!Arc::ptr_eq(&pinned, &replacement));
        drop(pinned);
        drop(replacement);

        let saturated = OAuthCoordinator::new();
        let held: Vec<_> = (0..MAX_SERVER_LOCKS)
            .map(|index| saturated.server_lock(&format!("held-{index}"), "home"))
            .collect();
        for lock in &held {
            assert_eq!(Arc::strong_count(lock), 2);
        }
        assert_eq!(saturated.lock_server_locks().len(), MAX_SERVER_LOCKS);
        let overflow = saturated.server_lock("overflow", "home");
        assert!(Arc::ptr_eq(&overflow, &saturated.overflow_server_lock));
        assert_eq!(saturated.lock_server_locks().len(), MAX_SERVER_LOCKS);
        drop(held);

        let after_release = saturated.server_lock("after-release", "home");
        assert!(!Arc::ptr_eq(
            &after_release,
            &saturated.overflow_server_lock
        ));
        assert_eq!(saturated.lock_server_locks().len(), 1);
    }

    #[test]
    fn server_locks_route_oversized_identities_to_overflow() {
        let coordinator = OAuthCoordinator::new();
        let oversized_server = "s".repeat(MAX_FLOW_SERVER_NAME_BYTES + 1);
        let server_overflow = coordinator.server_lock(&oversized_server, "home");
        assert!(Arc::ptr_eq(
            &server_overflow,
            &coordinator.overflow_server_lock
        ));
        assert_eq!(coordinator.lock_server_locks().len(), 0);

        let oversized_home = "h".repeat(MAX_FLOW_HOME_BYTES + 1);
        let home_overflow = coordinator.server_lock("notes", &oversized_home);
        assert!(Arc::ptr_eq(
            &home_overflow,
            &coordinator.overflow_server_lock
        ));
        assert_eq!(coordinator.lock_server_locks().len(), 0);
    }

    #[test]
    fn start_flow_evicts_superseded_and_finished_inactive_flows() {
        let superseding = OAuthCoordinator::new();
        let mut previous = superseding.start_flow("home", "notes").unwrap();
        for _ in 1..MAX_ACTIVE_OAUTH_FLOWS {
            let newer = superseding.start_flow("home", "notes").unwrap();
            // Simulate the superseded worker finishing its rollback without
            // calling `finish_flow`, which would itself remove the registry entry.
            previous.lock().worker_done = true;
            previous = newer;
        }
        assert_eq!(superseding.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let latest = superseding.start_flow("home", "notes").unwrap();
        assert_eq!(superseding.active_owner("home", "notes"), Some(latest.id()));
        assert_eq!(superseding.active_flow_count(), 2);

        let capped = OAuthCoordinator::new();
        let mut capped_flows = Vec::with_capacity(MAX_ACTIVE_OAUTH_FLOWS);
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS {
            capped_flows.push(
                capped
                    .start_flow("home", &format!("server-{index}"))
                    .unwrap(),
            );
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        for (index, flow) in capped_flows
            .iter()
            .take(MAX_ACTIVE_OAUTH_FLOWS / 2)
            .enumerate()
        {
            capped.fence_server_mutation(&format!("server-{index}"), "home", || {});
            flow.lock().worker_done = true;
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        capped.start_flow("home", "replacement").unwrap();
        assert_eq!(
            capped.active_flow_count(),
            MAX_ACTIVE_OAUTH_FLOWS - MAX_ACTIVE_OAUTH_FLOWS / 2 + 1
        );
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS - MAX_ACTIVE_OAUTH_FLOWS / 2 - 1 {
            capped
                .start_flow("home", &format!("extra-{index}"))
                .unwrap();
        }
        assert_eq!(capped.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        let error = capped.start_flow("home", "over-capacity").unwrap_err();
        assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));
    }

    #[test]
    fn preflight_rejects_non_string_empty_and_ssrf_urls() {
        let rejected_url_values = [
            json!(null),
            json!(true),
            json!(1),
            json!([]),
            json!({}),
            json!(""),
            json!("http://mcp.example.invalid/v1"),
            json!("file:///etc/passwd"),
            json!("ftp://mcp.example.invalid/v1"),
            json!("https://user:pass@mcp.example.invalid/v1"),
            json!("https://127.0.0.1/v1"),
            json!("https://10.1.2.3/v1"),
            json!("https://172.16.0.1/v1"),
            json!("https://192.168.0.1/v1"),
            json!("https://169.254.169.254/latest/meta-data"),
            json!("https://[::1]/v1"),
            json!("https://[fc00::1]/v1"),
            json!("https://[fe80::1]/v1"),
            json!("https://0.0.0.0/v1"),
            json!("https://localhost/v1"),
            json!("https://metadata.google.internal/v1"),
            json!("https://mcp.example.invalid/v1\n"),
            json!("https://mcp.example.invalid/v1 "),
            json!("https://mcp.example.invalid:0/v1"),
        ];
        for value in rejected_url_values {
            let cfg = json!({"url": value});
            let result = validate_oauth_start_preflight("remote", &cfg);
            assert!(
                matches!(result, Err(McpOAuthError::Preflight(_))),
                "preflight must reject {cfg}"
            );
        }

        let accepted = validate_oauth_start_preflight(
            "remote",
            &json!({"url": "https://mcp.example.invalid/v1"}),
        );
        assert!(accepted.is_ok());
    }

    #[test]
    fn preflight_strips_credential_headers_but_keeps_custom_headers() {
        let cfg = json!({
            "url": "https://mcp.example.invalid/v1",
            "auth": "oauth",
            "headers": {
                "Authorization": "Bearer static-secret",
                "X-Api-Key": "static-key",
                "X-Custom": "1"
            }
        });
        let authorized = validate_oauth_start_preflight("remote", &cfg).unwrap();
        let headers = authorized
            .get("headers")
            .and_then(Value::as_object)
            .expect("custom header object retained");
        assert_eq!(headers.get("X-Custom"), Some(&json!("1")));
        assert_eq!(headers.get("Authorization"), None);
        assert_eq!(headers.get("X-Api-Key"), None);

        let static_only = json!({
            "url": "https://mcp.example.invalid/v1",
            "auth": "oauth",
            "headers": {"Authorization": "Bearer static-secret"}
        });
        let authorized = validate_oauth_start_preflight("remote", &static_only).unwrap();
        assert_eq!(authorized.get("headers"), None);

        let non_oauth = json!({
            "url": "https://mcp.example.invalid/v1",
            "headers": {"Authorization": "Bearer static-secret"}
        });
        assert!(matches!(
            validate_oauth_start_preflight("remote", &non_oauth),
            Err(McpOAuthError::Preflight(_))
        ));
    }

    #[test]
    fn oauth_token_snapshot_zeroizes_and_enforces_scope_binding() {
        let scope_a =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let scope_b =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v2", None)
                .unwrap();
        let mut snapshot = OAuthTokenSnapshot::from_scoped_payload(&scope_a, "secret-token");
        assert_eq!(snapshot.payload(), Some("secret-token"));
        assert_eq!(snapshot.scope(), Some(&scope_a));
        assert!(!snapshot.matches_scope(&scope_b));

        zeroize::Zeroize::zeroize(&mut snapshot);
        assert_eq!(snapshot, OAuthTokenSnapshot::empty());
        assert_eq!(snapshot.payload(), None);
    }

    #[test]
    fn empty_snapshot_bound_to_another_scope_cannot_erase_tokens() {
        let scope_a =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let scope_b =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v2", None)
                .unwrap();
        let empty_for_a = OAuthTokenSnapshot::empty().bind_scope(&scope_a);
        assert!(empty_for_a.is_empty());
        assert!(empty_for_a.matches_scope(&scope_a));
        assert!(!empty_for_a.matches_scope(&scope_b));
        // An unbound empty snapshot matches no scope at all, so it cannot be
        // restored against any endpoint's tokens.
        assert!(!OAuthTokenSnapshot::empty().matches_scope(&scope_b));
        assert!(!OAuthTokenSnapshot::empty().matches_scope(&scope_a));

        let backend = FakeBackend::new().with_scoped_tokens(scope_b.clone(), Some("scope-b-token"));
        assert!(!backend.restore_for(&scope_b, &empty_for_a));
        assert!(!backend.restore_for(&scope_b, &OAuthTokenSnapshot::empty()));
        assert_eq!(
            backend.token_payload_for(&scope_b).as_deref(),
            Some("scope-b-token")
        );
    }

    #[test]
    fn unbound_empty_snapshot_cannot_wipe_reconfigured_scope_tokens() {
        struct UnboundEmptyStore {
            backend: FakeBackend,
        }

        impl OAuthTokenStore for UnboundEmptyStore {
            fn snapshot_for(&self, scope: &OAuthTokenScope) -> OAuthTokenSnapshot {
                // Deliberately returns a scope-less snapshot when no tokens
                // are persisted, exercising stores that do not bind empty
                // snapshots to the scope they were captured for.
                self.backend
                    .token_payload_for(scope)
                    .map_or_else(OAuthTokenSnapshot::empty, |payload| {
                        OAuthTokenSnapshot::from_scoped_payload(scope, payload)
                    })
            }

            fn restore_for(&self, scope: &OAuthTokenScope, snapshot: &OAuthTokenSnapshot) -> bool {
                if !snapshot.matches_scope(scope) {
                    return false;
                }
                self.backend.set_token_for(scope, snapshot.payload());
                true
            }

            fn tokens_present_for(&self, scope: &OAuthTokenScope) -> bool {
                self.backend.tokens_present_for(scope)
            }
        }

        let _scope_a =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let scope_b =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v2", None)
                .unwrap();
        let cfg_a = json!({"url": "https://mcp.example.invalid/v1"})
            .as_object()
            .unwrap()
            .clone();
        let cfg_b = json!({"url": "https://mcp.example.invalid/v2"})
            .as_object()
            .unwrap()
            .clone();
        let reconfigured_entry = json!({"url": "https://mcp.example.invalid/v2"});
        let reconfigured_token = ["reconfigured", "-scope", "-token"].concat();
        let store = UnboundEmptyStore {
            backend: FakeBackend::new()
                .with_entry("home", "notes", reconfigured_entry.clone())
                .with_scoped_tokens(scope_b.clone(), Some(reconfigured_token.as_str())),
        };
        let coordinator = Arc::new(OAuthCoordinator::new());
        // Flow A targets scope A, which has no persisted tokens, so its
        // pre-attempt backup is the store's unbound empty snapshot.
        let flow_a = coordinator.start_flow("home", "notes").unwrap();

        let flow_b_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_slot = Arc::clone(&flow_b_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            let flow_b = probe_coordinator.start_flow("home", "notes").unwrap();
            *probe_slot.lock().unwrap() = Some(flow_b);
            Err(OAuthProbeFailure {
                message: "scope a attempt failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &cfg_a,
                "home",
                Some(&flow_a),
                &store,
                &store.backend,
                &older_probe,
            )
            .unwrap_err();
        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert!(flow_a.is_cancelled());

        // Flow B re-runs the attempt against the reconfigured scope B, whose
        // valid tokens must survive B's failed rollback untouched.
        let flow_b = flow_b_slot
            .lock()
            .unwrap()
            .clone()
            .expect("flow B registered during flow A probe");
        let newer_probe = FakeProbe::new(|_, _| {
            Err(OAuthProbeFailure {
                message: "scope b attempt failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let newer_error = coordinator
            .probe_with_rollback(
                "notes",
                &cfg_b,
                "home",
                Some(&flow_b),
                &store,
                &store.backend,
                &newer_probe,
            )
            .unwrap_err();
        assert_eq!(
            newer_error,
            McpOAuthError::Flow {
                message: "scope b attempt failed".to_owned(),
                failure_class: None,
            }
        );
        assert!(!flow_b.is_committed());
        assert_eq!(store.backend.save_count(), 0);
        assert_eq!(
            store.backend.token_payload_for(&scope_b).as_deref(),
            Some(reconfigured_token.as_str()),
            "a failed reconfigured attempt must preserve scope B tokens"
        );
        assert_eq!(
            store.backend.entry("home", "notes"),
            Some(reconfigured_entry)
        );
    }

    #[test]
    fn token_store_isolates_profiles_and_endpoints() {
        let scope_a =
            OAuthTokenScope::from_url("home-a", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let scope_b =
            OAuthTokenScope::from_url("home-a", "notes", "https://mcp.example.invalid/v2", None)
                .unwrap();
        let other_profile =
            OAuthTokenScope::from_url("home-b", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let backend = FakeBackend::new().with_scoped_tokens(scope_a.clone(), Some("token-a"));
        let snapshot_a = backend.snapshot_for(&scope_a);

        assert_eq!(snapshot_a.payload(), Some("token-a"));
        assert_eq!(backend.snapshot_for(&scope_b).payload(), None);
        assert_eq!(backend.snapshot_for(&other_profile).payload(), None);
        assert!(!backend.restore_for(&scope_b, &snapshot_a));
        assert_eq!(
            backend.token_payload_for(&scope_a).as_deref(),
            Some("token-a")
        );
        assert_eq!(backend.token_payload_for(&scope_b), None);
        assert!(backend.tokens_present_for(&scope_a));
        assert!(!backend.tokens_present_for(&scope_b));

        let cfg_b = json!({"url": "https://mcp.example.invalid/v2"})
            .as_object()
            .unwrap()
            .clone();
        assert!(!backend.save_server_for(&scope_a, &cfg_b));
        assert_eq!(backend.save_count(), 0);
    }

    #[test]
    fn coordinator_probe_does_not_reuse_tokens_across_profiles_or_endpoints() {
        let scope_a =
            OAuthTokenScope::from_url("home", "notes", "https://mcp.example.invalid/v1", None)
                .unwrap();
        let backend = FakeBackend::new().with_scoped_tokens(scope_a.clone(), Some("stale-token"));
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let cfg_b = json!({"url": "https://mcp.example.invalid/v2"})
            .as_object()
            .unwrap()
            .clone();
        let probe = FakeProbe::new(|_, _| Ok(vec![tool("search", "Search notes")]));

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &cfg_b,
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();
        assert_eq!(error, auth_required_error());
        assert_eq!(
            backend.token_payload_for(&scope_a).as_deref(),
            Some("stale-token")
        );
        assert_eq!(backend.save_count(), 0);

        let other_profile_flow = coordinator.start_flow("other-home", "notes").unwrap();
        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "other-home",
                Some(&other_profile_flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();
        assert_eq!(error, auth_required_error());
        assert_eq!(
            backend.token_payload_for(&scope_a).as_deref(),
            Some("stale-token")
        );
        assert_eq!(backend.save_count(), 0);
    }

    #[test]
    fn flow_none_probe_is_rejected_while_flow_is_active() {
        let backend = FakeBackend::new().with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = OAuthCoordinator::new();
        let _flow = coordinator.start_flow("home", "notes").unwrap();
        let probe_called = AtomicBool::new(false);
        let probe = FakeProbe::new(|_, _| {
            probe_called.store(true, Ordering::SeqCst);
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                None,
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(!probe_called.load(Ordering::SeqCst));
        assert_eq!(backend.remove_count(), 0);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
    }

    #[test]
    fn flow_none_probe_epoch_fences_late_rollback_after_fence() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("original-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("none-partial-token"));
            probe_coordinator.fence_server_mutation("notes", "home", || {
                probe_backend.set_token_payload("notes", Some("fenced-token"));
                probe_backend.entries.lock().unwrap().insert(
                    ("home".to_owned(), "notes".to_owned()),
                    json!({"url": "https://mcp.example.invalid/fenced"}),
                );
            });
            Err(OAuthProbeFailure {
                message: "late none probe failure".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                None,
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();

        assert!(matches!(error, McpOAuthError::AttemptCanceled));
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("fenced-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/fenced"}))
        );
    }

    #[test]
    fn flow_none_probe_epoch_survives_max_server_lock_churn() {
        let original_token = ["churned", "-probe", "-original"].concat();
        let original_entry = json!({"url": "https://mcp.example.invalid/v1"});
        let backend = FakeBackend::new()
            .with_entry("home", "notes", original_entry.clone())
            .with_tokens("notes", Some(original_token.as_str()));
        let coordinator = Arc::new(OAuthCoordinator::new());

        // Rollback: a failed flow-less probe must restore its pre-attempt
        // state even after MAX_SERVER_LOCKS unrelated server mutations churn
        // the bounded epoch table at capacity.
        let rollback_backend = &backend;
        let rollback_coordinator = Arc::clone(&coordinator);
        let rollback_partial = ["churned", "-rollback", "-partial"].concat();
        let rollback_probe = FakeProbe::new(move |_, _| {
            rollback_backend.set_token_payload("notes", Some(rollback_partial.as_str()));
            for index in 0..MAX_SERVER_LOCKS {
                rollback_coordinator.fence_server_mutation(
                    &format!("churn-{index}"),
                    "home",
                    || {},
                );
            }
            Err(OAuthProbeFailure {
                message: "churned rollback probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let rollback_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                None,
                &backend,
                &backend,
                &rollback_probe,
            )
            .unwrap_err();
        assert_eq!(
            rollback_error,
            McpOAuthError::Flow {
                message: "churned rollback probe failed".to_owned(),
                failure_class: None,
            }
        );
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some(original_token.as_str())
        );
        assert_eq!(backend.entry("home", "notes"), Some(original_entry));

        // Commit: a successful flow-less probe must still hold its epoch
        // after the same churn, so the authorization commits instead of
        // being fenced as superseded.
        let commit_backend = &backend;
        let commit_coordinator = Arc::clone(&coordinator);
        let committed_token = ["churned", "-probe", "-committed"].concat();
        let probe_committed_token = committed_token.clone();
        let commit_probe = FakeProbe::new(move |_, _| {
            commit_backend.set_token_payload("notes", Some(probe_committed_token.as_str()));
            for index in 0..MAX_SERVER_LOCKS {
                commit_coordinator.fence_server_mutation(&format!("commit-{index}"), "home", || {});
            }
            Ok(vec![tool("search", "Search notes")])
        });
        coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                None,
                &backend,
                &backend,
                &commit_probe,
            )
            .unwrap();
        assert_eq!(backend.save_count(), 1);
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some(committed_token.as_str())
        );
    }

    #[test]
    fn callback_state_paths_and_pkce_are_strict() {
        let expected_state = "expected-state";
        for path in ["", "/", "/callback", "/callback/"] {
            let result = classify_callback_request_with_state(
                path,
                None,
                Some("code123"),
                expected_state,
                Some(expected_state),
                false,
            );
            assert_eq!(result.http_status, 200);
            assert_eq!(result.page_status, Some(CallbackPageStatus::Success));
        }
        for path in ["///", "//", "/callback//", "/callback/extra", "/CALLBACK"] {
            let result = classify_callback_request(path, None, Some("code123"), false);
            assert_eq!(result.http_status, 404);
            assert_eq!(result.page_status, None);
        }

        let mismatch = classify_callback_request_with_state(
            "/callback",
            None,
            Some("code123"),
            expected_state,
            Some("wrong-state"),
            false,
        );
        assert_eq!(mismatch.http_status, 400);
        assert_eq!(mismatch.page_status, Some(CallbackPageStatus::Error));
        let missing = classify_callback_request_with_state(
            "/callback",
            None,
            Some("code123"),
            expected_state,
            None,
            false,
        );
        assert_eq!(missing.http_status, 400);
        let forged_cancel = classify_callback_request_with_state(
            "/callback",
            Some("access_denied"),
            None,
            expected_state,
            Some("wrong-state"),
            false,
        );
        assert_eq!(forged_cancel.http_status, 400);
        assert_eq!(forged_cancel.page_status, Some(CallbackPageStatus::Error));
        let valid_cancel = classify_callback_request_with_state(
            "/callback",
            Some("access_denied"),
            None,
            expected_state,
            Some(expected_state),
            false,
        );
        assert_eq!(valid_cancel.http_status, 200);
        assert_eq!(valid_cancel.page_status, Some(CallbackPageStatus::Canceled));
        assert!(verify_oauth_state(expected_state, Some(expected_state)));
        assert!(!verify_oauth_state(expected_state, Some("wrong-state")));
        assert!(!verify_oauth_state(expected_state, None));
        assert!(!verify_oauth_state("", Some("")));

        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(pkce_s256_challenge(verifier).unwrap(), challenge);
        assert!(verify_pkce_s256(verifier, challenge));
        assert!(!verify_pkce_s256(verifier, &"A".repeat(43)));
        assert!(!verify_pkce_s256("short", challenge));
        assert!(matches!(
            pkce_s256_challenge("short"),
            Err(McpOAuthError::Flow {
                failure_class: Some(class),
                ..
            }) if class == "pkce_invalid_verifier"
        ));
    }

    #[test]
    fn flow_errors_and_tools_are_bounded_and_redacted() {
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let token = "Bearer abcdef1234567890abcd";
        let huge_error = format!("{token} {}", "x".repeat(MAX_FLOW_ERROR_BYTES * 2));
        flow.mark_error(&huge_error, false);
        let error = flow.snapshot().error.unwrap_or_default();
        assert!(error.len() <= MAX_FLOW_ERROR_BYTES);
        assert!(!error.contains("abcdef1234567890abcd"));
        assert!(error.contains("[REDACTED]"));

        let approved = coordinator.start_flow("home", "tools").unwrap();
        let tools = (0..MAX_OAUTH_DISCOVERED_TOOLS + 10)
            .map(|index| tool(&format!("tool-{index}"), "description"))
            .collect();
        let huge_discovery = format!("{token} {}", "y".repeat(MAX_FLOW_ERROR_BYTES * 2));
        approved
            .mark_approved(tools, huge_discovery)
            .expect("approval stores bounded results");
        let poll = approved.poll();
        assert_eq!(poll.tools.len(), MAX_OAUTH_DISCOVERED_TOOLS);
        assert!(poll.discovery_error.len() <= MAX_FLOW_ERROR_BYTES);
        assert!(!poll.discovery_error.contains("abcdef1234567890abcd"));
        assert!(poll.discovery_error.contains("[REDACTED]"));
    }

    #[test]
    fn probe_failure_flow_error_is_bounded_and_redacted() {
        let backend = FakeBackend::new();
        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let message = format!(
            "password: supersecretvalue {}",
            "z".repeat(MAX_FLOW_ERROR_BYTES * 2)
        );
        let failure_class = format!("token={}", "a".repeat(MAX_FLOW_ERROR_BYTES * 2));
        let probe = FakeProbe::new(move |_, _| {
            Err(OAuthProbeFailure {
                message: message.clone(),
                initialized: false,
                failure_class: Some(failure_class.clone()),
            })
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();
        match error {
            McpOAuthError::Flow {
                message,
                failure_class,
            } => {
                assert!(message.len() <= MAX_FLOW_ERROR_BYTES);
                assert!(!message.contains("supersecretvalue"));
                assert!(message.contains("[REDACTED]"));
                let class = failure_class.unwrap_or_default();
                let repeated = "a".repeat(64);
                assert!(class.len() <= MAX_FLOW_ERROR_BYTES);
                assert!(!class.contains(repeated.as_str()));
                assert!(class.contains("[REDACTED]"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn capacity_eviction_does_not_reclaim_canceled_in_flight_flows() {
        let coordinator = OAuthCoordinator::new();
        let canceled_flows: Vec<_> = (0..MAX_ACTIVE_OAUTH_FLOWS)
            .map(|index| {
                let flow = coordinator
                    .start_flow("home", &format!("canceled-{index}"))
                    .unwrap();
                assert!(!coordinator.cancel_attempt(&flow));
                flow
            })
            .collect();
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);

        let error = coordinator.start_flow("home", "replacement").unwrap_err();
        assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        for (index, flow) in canceled_flows.iter().enumerate() {
            assert!(flow.is_cancelled());
            assert!(!flow.is_worker_done());
            assert_eq!(
                coordinator.active_owner("home", &format!("canceled-{index}")),
                Some(flow.id())
            );
        }
    }

    #[test]
    fn in_flight_canceled_probe_survives_capacity_eviction_and_rolls_back() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("pre-attempt-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let flow = coordinator.start_flow("home", "notes").unwrap();
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS - 1 {
            coordinator
                .start_flow("home", &format!("filler-{index}"))
                .unwrap();
        }
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);

        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_flow = flow.clone();
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("in-flight-token"));
            assert!(!probe_coordinator.cancel_attempt(&probe_flow));
            assert!(!probe_flow.is_worker_done());

            let error = probe_coordinator
                .start_flow("home", "replacement")
                .unwrap_err();
            assert!(matches!(error, McpOAuthError::CapacityExceeded(_)));
            assert_eq!(
                probe_coordinator.active_owner("home", "notes"),
                Some(probe_flow.id())
            );
            assert_eq!(
                probe_coordinator.active_flow_count(),
                MAX_ACTIVE_OAUTH_FLOWS
            );
            Ok(vec![tool("search", "Search notes")])
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&flow),
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();
        assert_eq!(error, McpOAuthError::AttemptCanceled);
        assert!(flow.is_cancelled());
        assert!(!flow.is_committed());
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("pre-attempt-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
        coordinator.finish_flow(flow.id());
        assert!(flow.is_worker_done());
    }

    #[test]
    fn start_flow_evicts_expired_abandoned_flows() {
        let coordinator = OAuthCoordinator::new();
        let stale_now = Instant::now()
            .checked_sub(flow_ttl() + Duration::from_secs(1))
            .expect("test clock supports an expired timestamp");
        let mut expired_flows = Vec::with_capacity(MAX_ACTIVE_OAUTH_FLOWS);
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS {
            expired_flows.push(
                coordinator
                    .start_flow_at("home", &format!("expired-{index}"), stale_now)
                    .unwrap(),
            );
        }
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);

        let fresh = coordinator.start_flow("home", "fresh").unwrap();
        assert_eq!(coordinator.active_flow_count(), 1);
        assert_eq!(coordinator.active_owner("home", "expired-0"), None);
        assert_eq!(coordinator.active_owner("home", "fresh"), Some(fresh.id()));
        assert!(expired_flows[0].is_cancelled());
        assert_eq!(expired_flows[0].snapshot().status, "error");
        assert_eq!(
            expired_flows[0].snapshot().error.as_deref(),
            Some(FLOW_EXPIRED_MESSAGE)
        );
    }

    #[test]
    fn fence_server_mutation_releases_global_commit_guard_before_mutate() {
        let coordinator = Arc::new(OAuthCoordinator::new());
        let worker = Arc::clone(&coordinator);
        let (sender, receiver) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            let mutation_worker = Arc::clone(&worker);
            let result = worker.fence_server_mutation("locked-server", "home", || {
                mutation_worker
                    .start_flow("home", "other-server")
                    .map(|_| ())
            });
            let _ = sender.send(result.is_ok());
        });

        match receiver.recv_timeout(Duration::from_secs(5)) {
            Ok(succeeded) => assert!(succeeded),
            Err(error) => panic!("fence mutation blocked on the global commit guard: {error}"),
        }
        handle.join().expect("fence worker joins");
    }

    struct BlockingCommitManager {
        entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release: Arc<(Mutex<bool>, std::sync::Condvar)>,
    }

    impl BlockingCommitManager {
        fn new(entered: std::sync::mpsc::Sender<()>) -> Self {
            Self {
                entered: Mutex::new(Some(entered)),
                release: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            }
        }

        fn release(&self) {
            let (released, condition) = &*self.release;
            let mut released = released.lock().unwrap();
            *released = true;
            condition.notify_all();
        }
    }

    impl OAuthServerManager for BlockingCommitManager {
        fn remove_for(&self, _scope: &OAuthTokenScope) -> Option<Value> {
            None
        }

        fn restore_entry(&self, _server_name: &str, _entry: Option<&Value>, _hermes_home: &str) {}

        fn save_server_for(&self, _scope: &OAuthTokenScope, _cfg: &Map<String, Value>) -> bool {
            let sender = self.entered.lock().unwrap().take();
            if let Some(sender) = sender {
                let _ = sender.send(());
            }
            let (released, condition) = &*self.release;
            let mut released = released.lock().unwrap();
            while !*released {
                released = condition.wait(released).unwrap();
            }
            true
        }
    }

    #[test]
    fn superseding_flow_restores_entry_removed_by_superseded_probe() {
        let original = json!({
            "url": "https://mcp.example.invalid/v1",
            "headers": {"X-Custom": "1"}
        });
        let backend = FakeBackend::new().with_entry("home", "notes", original.clone());
        let coordinator = Arc::new(OAuthCoordinator::new());
        let older = coordinator.start_flow("home", "notes").unwrap();
        let newer_slot: Arc<Mutex<Option<OAuthFlow>>> = Arc::new(Mutex::new(None));
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe_slot = Arc::clone(&newer_slot);
        let older_probe = FakeProbe::new(move |_, _| {
            let newer = probe_coordinator
                .start_flow("home", "notes")
                .expect("newer flow supersedes the older probe");
            *probe_slot.lock().unwrap() = Some(newer);
            Err(OAuthProbeFailure {
                message: "older probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });

        let older_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&older),
                &backend,
                &backend,
                &older_probe,
            )
            .unwrap_err();
        assert_eq!(older_error, McpOAuthError::AttemptCanceled);
        assert_eq!(
            probe_backend.entry("home", "notes"),
            None,
            "the superseded flow must not restore over the newer attempt"
        );

        let newer_flow = newer_slot
            .lock()
            .unwrap()
            .clone()
            .expect("newer flow registered during older probe");
        let newer_probe = FakeProbe::new(|_, _| {
            Err(OAuthProbeFailure {
                message: "newer probe failed".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });
        let newer_error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                Some(&newer_flow),
                &backend,
                &backend,
                &newer_probe,
            )
            .unwrap_err();
        assert!(matches!(newer_error, McpOAuthError::Flow { .. }));
        assert_eq!(
            backend.entry("home", "notes"),
            Some(original),
            "the newer flow must restore the entry removed by its predecessor"
        );
    }

    #[test]
    fn expired_non_owned_eviction_does_not_bump_live_owner_epoch() {
        let coordinator = OAuthCoordinator::new();
        let stale_now = Instant::now()
            .checked_sub(flow_ttl() + Duration::from_secs(1))
            .expect("test clock supports an expired timestamp");
        let expired = coordinator
            .start_flow_at("home", "notes", stale_now)
            .unwrap();
        let live = coordinator.start_flow("home", "notes").unwrap();
        let key = ("home".to_owned(), "notes".to_owned());
        let epoch_before = coordinator
            .current_server_epoch_locked(&key)
            .expect("live owner records an epoch");
        for index in 0..MAX_ACTIVE_OAUTH_FLOWS - 2 {
            coordinator
                .start_flow("home", &format!("fill-{index}"))
                .unwrap();
        }
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);

        let replacement = coordinator.start_flow("home", "replacement").unwrap();
        assert_eq!(
            coordinator.current_server_epoch_locked(&key),
            Some(epoch_before),
            "evicting an expired non-owner must not fence the live owner"
        );
        assert_eq!(coordinator.active_owner("home", "notes"), Some(live.id()));
        assert_eq!(coordinator.active_flow_count(), MAX_ACTIVE_OAUTH_FLOWS);
        {
            let registry = coordinator.lock_flows();
            assert!(!registry.contains_key(&expired.id()));
            assert!(registry.contains_key(&live.id()));
            assert!(registry.contains_key(&replacement.id()));
        }
    }

    #[test]
    fn commit_and_terminal_approval_are_serialized_against_errors() {
        let coordinator = Arc::new(OAuthCoordinator::new());
        let flow = coordinator.start_flow("home", "notes").unwrap();
        let (entered_sender, entered_receiver) = std::sync::mpsc::channel();
        let manager = Arc::new(BlockingCommitManager::new(entered_sender));
        let cfg = test_cfg();
        let commit_coordinator = Arc::clone(&coordinator);
        let commit_flow = flow.clone();
        let commit_manager = Arc::clone(&manager);
        let commit_cfg = cfg.clone();
        let commit_handle = std::thread::spawn(move || {
            commit_coordinator.commit(
                "notes",
                &commit_cfg,
                Some(&commit_flow),
                commit_manager.as_ref(),
            )
        });
        entered_receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("commit reaches storage");

        let (started_sender, started_receiver) = std::sync::mpsc::channel();
        let (finished_sender, finished_receiver) = std::sync::mpsc::channel();
        let error_flow = flow.clone();
        let error_handle = std::thread::spawn(move || {
            let _ = started_sender.send(());
            error_flow.mark_error("late failure", false);
            let _ = finished_sender.send(());
        });
        started_receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("terminal error worker starts");
        assert!(
            matches!(
                finished_receiver.recv_timeout(Duration::from_millis(250)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ),
            "mark_error must wait for the per-flow commit gate"
        );

        manager.release();
        commit_handle
            .join()
            .expect("commit worker joins")
            .expect("commit succeeds");
        error_handle.join().expect("terminal error worker joins");
        assert!(flow.is_committed());
        assert!(!flow.is_cancelled());
        assert_eq!(flow.snapshot().status, "starting");

        flow.mark_approved(vec![tool("search", "Search notes")], String::new())
            .expect("approval follows commit");
        let duplicate = flow
            .mark_approved(vec![tool("other", "Other tool")], String::new())
            .unwrap_err();
        assert!(matches!(duplicate, McpOAuthError::Flow { .. }));
        flow.mark_error("late error after approval", false);
        assert_eq!(flow.snapshot().status, "approved");

        let approved_flow = coordinator.start_flow("home", "approved").unwrap();
        approved_flow
            .mark_approved(Vec::new(), String::new())
            .expect("approval is stored");
        let approved_commit = coordinator
            .commit("approved", &cfg, Some(&approved_flow), &FakeBackend::new())
            .unwrap_err();
        assert!(
            matches!(approved_commit, McpOAuthError::Flow { .. }),
            "commit must reject an already-approved flow"
        );
    }

    #[test]
    fn flow_none_probe_reservation_blocks_concurrent_probe_and_start_flow() {
        let backend = FakeBackend::new();
        let coordinator = OAuthCoordinator::new();
        let cfg = test_cfg();
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let probe_entered = Arc::clone(&entered);
        let probe_release = Arc::clone(&release);
        let first_probe = FakeProbe::new(move |_, _| {
            probe_entered.wait();
            probe_release.wait();
            Ok(Vec::new())
        });
        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                coordinator.probe_with_rollback(
                    "notes",
                    &cfg,
                    "home",
                    None,
                    &backend,
                    &backend,
                    &first_probe,
                )
            });
            entered.wait();
            let competing_probe = FakeProbe::new(|_, _| Ok(Vec::new()));
            let competing = coordinator
                .probe_with_rollback(
                    "notes",
                    &cfg,
                    "home",
                    None,
                    &backend,
                    &backend,
                    &competing_probe,
                )
                .unwrap_err();
            assert_eq!(competing, McpOAuthError::AttemptCanceled);
            let start = coordinator.start_flow("home", "notes").unwrap_err();
            assert_eq!(start, McpOAuthError::AttemptCanceled);

            release.wait();
            assert!(first.join().expect("first probe joins").is_err());
        });
    }

    #[test]
    fn issuer_must_be_a_public_https_url_without_credentials_query_or_fragment() {
        for issuer in [
            "issuer-without-scheme",
            "https://user:secret@issuer.example.invalid",
            "https://issuer.example.invalid?tenant=1",
            "https://issuer.example.invalid#fragment",
            "http://issuer.example.invalid",
            "https://127.0.0.1",
            "https://localhost",
        ] {
            let result = OAuthTokenScope::from_url(
                "home",
                "notes",
                "https://mcp.example.invalid/v1",
                Some(issuer),
            );
            assert!(
                matches!(&result, Err(McpOAuthError::Preflight(_))),
                "{issuer} should be rejected: {result:?}"
            );
        }

        let scope = OAuthTokenScope::from_url(
            "home",
            "notes",
            "https://mcp.example.invalid/v1",
            Some("https://issuer.example.invalid/tenant"),
        )
        .expect("public HTTPS issuer is accepted");
        assert_eq!(
            scope.issuer(),
            Some("https://issuer.example.invalid/tenant")
        );
    }

    #[test]
    fn oversized_redaction_inputs_and_tool_metadata_are_hard_capped() {
        let oversized = "x".repeat(MAX_REDACTION_INPUT_BYTES + 1);
        assert_eq!(
            bounded_redacted_text(&oversized),
            OVERSIZED_REDACTION_INPUT_MESSAGE
        );
        let secret_bearing = format!(
            "password=supersecretvalue {}",
            "z".repeat(MAX_REDACTION_INPUT_BYTES)
        );
        let bounded = bounded_redacted_text(&secret_bearing);
        assert_eq!(bounded, OVERSIZED_REDACTION_INPUT_MESSAGE);
        assert!(!bounded.contains("supersecretvalue"));
        assert!(
            bounded_redacted_text(&"a".repeat(MAX_REDACTION_INPUT_BYTES)).len()
                <= MAX_FLOW_ERROR_BYTES
        );

        let coordinator = OAuthCoordinator::new();
        let flow = coordinator.start_flow("home", "tools").unwrap();
        let long_name = "n".repeat(MAX_OAUTH_TOOL_NAME_BYTES * 4);
        let long_description = "d".repeat(MAX_OAUTH_TOOL_DESCRIPTION_BYTES * 4);
        let tools = (0..MAX_OAUTH_DISCOVERED_TOOLS)
            .map(|_| tool(&long_name, &long_description))
            .collect();
        let huge_discovery = format!(
            "password=supersecretvalue {}",
            "y".repeat(MAX_REDACTION_INPUT_BYTES)
        );
        flow.mark_approved(tools, huge_discovery)
            .expect("oversized tool metadata is capped");
        let attempt = flow.attempt();
        assert!(attempt.tools.len() < MAX_OAUTH_DISCOVERED_TOOLS);
        let mut retained_bytes = 0usize;
        for summary in &attempt.tools {
            assert!(summary.name.len() <= MAX_OAUTH_TOOL_NAME_BYTES);
            assert!(summary.description.len() <= MAX_OAUTH_TOOL_DESCRIPTION_BYTES);
            retained_bytes += summary.name.len() + summary.description.len();
        }
        assert!(retained_bytes <= MAX_OAUTH_TOOL_METADATA_BYTES);
        let poll = flow.poll();
        assert_ne!(poll.tools, [] as [String; 0]);
        assert_eq!(poll.discovery_error, OVERSIZED_REDACTION_INPUT_MESSAGE);
        assert!(
            poll.tools
                .iter()
                .all(|name| name.len() <= MAX_OAUTH_TOOL_NAME_BYTES)
        );

        let error_flow = coordinator.start_flow("home", "error-text").unwrap();
        let huge_error = format!(
            "password=supersecretvalue {}",
            "w".repeat(MAX_REDACTION_INPUT_BYTES)
        );
        error_flow.mark_error(&huge_error, false);
        assert_eq!(
            error_flow.snapshot().error.as_deref(),
            Some(OVERSIZED_REDACTION_INPUT_MESSAGE)
        );

        let external = OAuthAttempt {
            flow: OAuthFlowSnapshot {
                status: "approved".to_owned(),
                ..OAuthFlowSnapshot::default()
            },
            tools: vec![tool(&long_name, &long_description)],
            ..OAuthAttempt::default()
        };
        let external_poll = external.poll();
        assert_eq!(external_poll.tools.len(), 1);
        assert!(
            external_poll
                .tools
                .first()
                .is_some_and(|name| name.len() <= MAX_OAUTH_TOOL_NAME_BYTES)
        );
    }

    #[test]
    fn flow_none_probe_rejects_start_flow_and_restores_after_failure() {
        let backend = FakeBackend::new()
            .with_entry(
                "home",
                "notes",
                json!({"url": "https://mcp.example.invalid/v1"}),
            )
            .with_tokens("notes", Some("original-token"));
        let coordinator = Arc::new(OAuthCoordinator::new());
        let probe_backend = &backend;
        let probe_coordinator = Arc::clone(&coordinator);
        let probe = FakeProbe::new(move |_, _| {
            probe_backend.set_token_payload("notes", Some("partial-token"));
            let start_error = probe_coordinator.start_flow("home", "notes").unwrap_err();
            assert_eq!(start_error, McpOAuthError::AttemptCanceled);
            Err(OAuthProbeFailure {
                message: "late none probe failure".to_owned(),
                initialized: false,
                failure_class: None,
            })
        });

        let error = coordinator
            .probe_with_rollback(
                "notes",
                &test_cfg(),
                "home",
                None,
                &backend,
                &backend,
                &probe,
            )
            .unwrap_err();
        assert!(matches!(error, McpOAuthError::Flow { .. }));
        assert_eq!(
            backend.token_payload("notes").as_deref(),
            Some("original-token")
        );
        assert_eq!(
            backend.entry("home", "notes"),
            Some(json!({"url": "https://mcp.example.invalid/v1"}))
        );
    }
}
