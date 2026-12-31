#![forbid(unsafe_code)]
#![warn(missing_docs)]

//! MCP OAuth connector worker, loopback redirect, rollback, and coordination contract.
//!
//! Ports the deterministic behavior of upstream `tools/connectors/mcp_oauth.py`
//! and `tools/mcp/auth/{coordinator,flows,storage}.py`: RFC 8252 plain-HTTP
//! loopback redirect validation, pinned loopback resolution, start preflight
//! checks, OAuth attempt polling normalization, callback receiver
//! classification, provider-store grant admission, and the thread-safe in-memory
//! authorization coordinator with rollback, cancellation, and server-mutation
//! fence semantics. Also ports the authorization-server metadata contract:
//! named-issuer own-endpoint verification for device login, metadata origin
//! tracking for issuer spelling aliases, deferred refresh-time discovery, and
//! lock-protected replaced-sign-in settlement with ordered persistence.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::io;
use std::io::Write;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use hermes_core::HermesError;
use hermes_providers::ProviderFailureClass;
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;
use tokio::net::{TcpListener, TcpSocket};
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
/// Longest one phase (connect, read, write, waiting for a connection) of a sign-in
/// or metadata request may take: the MCP SDK's own default for a request.
///
/// A sign-in or metadata server that accepts the connection and then says nothing
/// must not hold the flow, and every call behind its lock, without limit.
pub const OAUTH_REQUEST_TIMEOUT_SECONDS: f64 = 30.0;
/// Maximum bytes of one OAuth metadata document read from the network.
///
/// A server that answers with more than this is refused before the document is
/// parsed, so a chatty or hostile server can never make a sign-in read without
/// bound.
pub const MAX_OAUTH_METADATA_BYTES: usize = 256 * 1024;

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
    /// A sign-in server answered without metadata Hermes can use.
    ///
    /// The saved sign-in is kept and not refreshed until its own server publishes
    /// a document Hermes can use; a new sign-in waits for the same answer.
    #[error("{message}")]
    ServerPublishesNothing {
        /// Human-readable failure message.
        message: String,
        /// The servers that were asked and answered without usable metadata.
        servers: Vec<String>,
    },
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

/// Maximum number of parked callback sockets retained at once.
const MAX_RESERVED_CALLBACK_SOCKETS: usize = 8;

/// Backlog for the loopback callback listener.
const CALLBACK_LISTEN_BACKLOG: u32 = 128;

/// Loopback ports declared in the CIMD client metadata document.
///
/// Exact matches only, so no ephemeral port is ever treated as pinned: losing
/// a pinned CIMD port mid-flow would reopen the race the reservation closes.
const CIMD_CALLBACK_PORTS: &[u16] = &[27890, 27891, 27892, 27893, 27894];

/// A callback socket parked before its waiter adopts it.
enum ReservedCallbackState {
    /// Bound but not yet accepting; the waiter or [`listen_before_redirect`]
    /// listens.
    Parked(TcpSocket),
    /// Already accepting; early redirects queue until the waiter adopts it.
    Listening(TcpListener),
}

/// Parked callback sockets keyed by loopback port.
static RESERVED_CALLBACK_SOCKETS: LazyLock<Mutex<HashMap<u16, ReservedCallbackState>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Bind `127.0.0.1:port` (0 = ephemeral) and park it until the waiter adopts it.
///
/// Returns the bound port, or `None` when the port is taken. The cap evicts
/// stale parks only: losing a pinned CIMD port (the only ones the published
/// document declares) mid-flow would reopen the race. `reuse` is for a port
/// that listens at once: a parked one must refuse a sibling, but a repeat
/// sign-in must get past the last one's `TIME_WAIT`.
pub fn bind_reserved_callback_port(port: u16, reuse: bool) -> Option<u16> {
    let mut reserved = RESERVED_CALLBACK_SOCKETS.lock().ok()?;
    bind_reserved_callback_port_locked(port, reuse, &mut reserved)
}

fn bind_reserved_callback_port_locked(
    port: u16,
    reuse: bool,
    reserved: &mut HashMap<u16, ReservedCallbackState>,
) -> Option<u16> {
    let socket = bind_callback_socket(port, reuse).ok()?;
    let bound_port = socket.local_addr().ok()?.port();
    evict_stale_callback_parks(reserved);
    reserved.insert(bound_port, ReservedCallbackState::Parked(socket));
    Some(bound_port)
}

/// Bind `127.0.0.1:port` without parking it, setting `SO_REUSEADDR` first when
/// `reuse` asks for it.
fn bind_callback_socket(port: u16, reuse: bool) -> io::Result<TcpSocket> {
    let socket = TcpSocket::new_v4()?;
    if reuse {
        socket.set_reuseaddr(true)?;
    }
    socket.bind(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))?;
    Ok(socket)
}

/// Reserve an ephemeral loopback callback port and keep its socket parked.
///
/// # Errors
///
/// Returns an error when no ephemeral port can be bound.
pub fn reserve_callback_port() -> io::Result<u16> {
    bind_reserved_callback_port(0, false)
        .ok_or_else(|| io::Error::other("failed to bind an ephemeral OAuth callback port"))
}

/// Accept connections on the callback port before the user sees the authorization URL.
///
/// A provider that needs no click redirects at once, and the waiter only starts
/// listening after the browser call returned. Early callbacks queue on the
/// socket the waiter adopts. A port already taken is reported by the waiter.
///
/// Returns `false` when no callback socket is parked for `port` and a new one
/// cannot be bound. Listening requires a tokio runtime context.
pub fn listen_before_redirect(port: u16) -> bool {
    if port == 0 {
        return false;
    }
    let Ok(mut reserved) = RESERVED_CALLBACK_SOCKETS.lock() else {
        return false;
    };
    if !reserved.contains_key(&port)
        && bind_reserved_callback_port_locked(port, true, &mut reserved).is_none()
    {
        return false;
    }
    listen_reserved_callback_port(&mut reserved, port)
}

/// Adopt the parked callback listener for the waiter.
///
/// Returns the listening socket, or `None` when no callback socket is parked
/// for `port`. A parked socket that has not been listened yet is listened here,
/// so a waiter that skips [`listen_before_redirect`] still accepts the early
/// redirects that queued on the backlog. Listening requires a tokio runtime
/// context.
pub fn adopt_callback_listener(port: u16) -> Option<TcpListener> {
    let mut reserved = RESERVED_CALLBACK_SOCKETS.lock().ok()?;
    match reserved.remove(&port)? {
        ReservedCallbackState::Parked(socket) => socket.listen(CALLBACK_LISTEN_BACKLOG).ok(),
        ReservedCallbackState::Listening(listener) => Some(listener),
    }
}

fn listen_reserved_callback_port(
    reserved: &mut HashMap<u16, ReservedCallbackState>,
    port: u16,
) -> bool {
    let Some(state) = reserved.remove(&port) else {
        return false;
    };
    let listener = match state {
        ReservedCallbackState::Parked(socket) => match socket.listen(CALLBACK_LISTEN_BACKLOG) {
            Ok(listener) => listener,
            Err(_) => return false,
        },
        ReservedCallbackState::Listening(listener) => listener,
    };
    reserved.insert(port, ReservedCallbackState::Listening(listener));
    true
}

fn evict_stale_callback_parks(reserved: &mut HashMap<u16, ReservedCallbackState>) {
    while reserved.len() >= MAX_RESERVED_CALLBACK_SOCKETS {
        let stale_port = reserved
            .keys()
            .find(|port| !CIMD_CALLBACK_PORTS.contains(port))
            .copied();
        let Some(port) = stale_port else {
            break;
        };
        reserved.remove(&port);
    }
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

/// Stable jitter seed derived from a refresh-token digest.
///
/// The leading digest bytes give every fleet process holding the same grant
/// the same seed, while different grants spread their retries apart.
fn refresh_token_jitter_seed(digest: &[u8; 32]) -> u64 {
    u64::from_be_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

/// Longest lead before expiry at which an idle sign-in is renewed early.
pub const EARLY_RENEWAL_LEAD_SECONDS: u64 = 300;
/// Longest pause after one early-renewal attempt before another is allowed.
pub const EARLY_RENEWAL_RETRY_SECONDS: u64 = 60;

/// How long before expiry an idle sign-in should be renewed.
///
/// The lead is half a short token's lifetime, capped at
/// [`EARLY_RENEWAL_LEAD_SECONDS`]. With no recorded lifetime the cap itself
/// applies, matching the upstream fixed window.
#[must_use]
pub fn early_renewal_lead(issued_lifetime: Option<Duration>) -> Duration {
    let cap = Duration::from_secs(EARLY_RENEWAL_LEAD_SECONDS);
    issued_lifetime.map_or(cap, |lifetime| lifetime.div_f64(2.0).min(cap))
}

/// Whether a token with `remaining` lifetime is inside its early-renewal lead.
#[must_use]
pub fn early_renewal_due(remaining: Duration, issued_lifetime: Option<Duration>) -> bool {
    !remaining.is_zero() && remaining <= early_renewal_lead(issued_lifetime)
}

/// The bounded pause after a failed early-renewal attempt.
///
/// The pause is half the remaining lifetime, capped at
/// [`EARLY_RENEWAL_RETRY_SECONDS`], so an attempt close to expiry is retried
/// sooner rather than after the token is already gone.
#[must_use]
pub fn early_renewal_retry_delay(remaining: Duration) -> Duration {
    remaining
        .div_f64(2.0)
        .min(Duration::from_secs(EARLY_RENEWAL_RETRY_SECONDS))
}

/// A deterministic jitter no larger than one tenth of `base`.
///
/// Fleet processes computing the same lead would otherwise wake together.
/// The caller supplies a stable seed (the refresh-token digest) so the jitter
/// is reproducible in tests and bounded: zero through `base / 10`.
#[must_use]
pub fn bounded_early_renewal_jitter(seed: u64, base: Duration) -> Duration {
    let ceiling = base
        .as_millis()
        .saturating_div(10)
        .min(u128::from(u64::MAX));
    if ceiling == 0 {
        return Duration::ZERO;
    }
    let offset = u128::from(seed) % ceiling.saturating_add(1);
    Duration::from_millis(u64::try_from(offset).unwrap_or(0))
}

/// Whether the configured OAuth client identity changed.
///
/// Only the `client_id` counts. A refresh token belongs to the client it was
/// issued to (RFC 6749 section 6), so rotating that client's secret must not
/// discard the stored sign-in.
#[must_use]
pub fn client_identity_changed(
    existing_client_id: Option<&str>,
    configured_client_id: &str,
) -> bool {
    existing_client_id
        .filter(|client_id| !client_id.is_empty())
        .is_some_and(|existing| existing != configured_client_id)
}

/// Whether `host` is a Microsoft Entra sign-in host.
///
/// The public cloud, US Government, and China hosts count, and so does every
/// External ID tenant under `*.ciamlogin.com`.
#[must_use]
pub fn is_entra_login_host(host: &str) -> bool {
    let host = host.trim().trim_end_matches('.').to_ascii_lowercase();
    matches!(
        host.as_str(),
        "login.microsoftonline.com"
            | "login.microsoftonline.us"
            | "login.partner.microsoftonline.cn"
    ) || host.ends_with(".ciamlogin.com")
}

/// The stored scope to retry an Entra refresh with after `AADSTS90009`.
///
/// Entra answers that code when the OAuth client is also the resource and the
/// refresh named no scope. Retrying with the scope the sign-in was granted
/// keeps an hourly renewal working. Returns `None` for every other answer and
/// when the stored sign-in records no scope: asking for the configured scope
/// instead could name permissions the user never approved.
#[must_use]
pub fn entra_refresh_scope<'a>(
    host: &str,
    status: u16,
    grant_type: &str,
    form_has_scope: bool,
    response_body: &str,
    stored_scope: Option<&'a str>,
) -> Option<&'a str> {
    if status != 400
        || grant_type != "refresh_token"
        || form_has_scope
        || !is_entra_login_host(host)
        || !response_body.contains("AADSTS90009")
    {
        return None;
    }
    stored_scope.filter(|scope| !scope.trim().is_empty())
}

/// The scope a device sign-in should request and any advice to print.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceScopeRequest {
    /// Scope to send, exactly as the user wrote it when they set one.
    pub scope: Option<String>,
    /// Whether the requested scope was the user's own setting.
    pub user_listed: bool,
    /// Advice for a user whose explicit scope omits `offline_access`.
    pub warning: Option<String>,
}

/// Build the device grant's scope without widening a user's explicit setting.
///
/// A user-listed scope is returned exactly as written. Without one,
/// `offline_access` is added only when the authorization server advertises it
/// and does not exclude the `refresh_token` grant. The base scopes are the
/// challenge's, else the resource's own; when neither names one the request
/// stays unscoped, because the server's list covers every permission it knows.
#[must_use]
pub fn device_request_scope(
    metadata: &AuthorizationServerMetadata,
    user_scope: Option<&str>,
    challenge_scope: Option<&str>,
    resource_scopes: &[String],
) -> DeviceScopeRequest {
    let user = user_scope.filter(|scope| !scope.trim().is_empty());
    let scopes_supported = metadata
        .extra
        .get("scopes_supported")
        .and_then(Value::as_array)
        .map_or_default(|scopes| {
            scopes
                .iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
        });
    let offers_offline = scopes_supported
        .iter()
        .any(|scope| scope == "offline_access");
    let supports_refresh = metadata
        .grant_types_supported
        .as_ref()
        .is_none_or(|grants| grants.iter().any(|grant| grant == "refresh_token"));
    if !offers_offline || !supports_refresh {
        return DeviceScopeRequest {
            scope: user.map(str::to_owned),
            user_listed: user.is_some(),
            warning: None,
        };
    }
    if let Some(scope) = user {
        let warning = (!scope.split_whitespace().any(|item| item == "offline_access")).then(|| {
            "This server renews sign-ins only with the offline_access scope. Add it to oauth.scope to stay signed in after the first access token expires."
                .to_owned()
        });
        return DeviceScopeRequest {
            scope: Some(scope.to_owned()),
            user_listed: true,
            warning,
        };
    }
    let mut scopes = challenge_scope
        .unwrap_or_default()
        .split_whitespace()
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    if scopes.is_empty() {
        scopes.extend(resource_scopes.iter().cloned());
    }
    if scopes.is_empty() {
        return DeviceScopeRequest {
            scope: None,
            user_listed: false,
            warning: None,
        };
    }
    let mut seen = BTreeSet::new();
    scopes.push("offline_access".to_owned());
    let joined = scopes
        .into_iter()
        .filter(|scope| !scope.trim().is_empty())
        .filter(|scope| seen.insert(scope.clone()))
        .collect::<Vec<_>>()
        .join(" ");
    DeviceScopeRequest {
        scope: Some(joined),
        user_listed: false,
        warning: None,
    }
}

/// Whether a 400 response means the added scope should be dropped and retried.
///
/// The retry is allowed only for an unset user scope, so a scope Hermes added
/// can never break a sign-in that works without it. `retryable_errors` names
/// the authorization server's error codes for the request phase: device
/// authorization accepts `invalid_scope`, while RFC 7591 registration may also
/// report `invalid_client_metadata`.
#[must_use]
pub fn drop_added_scope(
    user_scope: Option<&str>,
    chosen_scope: Option<&str>,
    status: u16,
    error: Option<&str>,
    retryable_errors: &[&str],
) -> bool {
    if status != 400 || user_scope.is_some_and(|scope| Some(scope) == chosen_scope) {
        return false;
    }
    error.is_some_and(|error| retryable_errors.contains(&error))
}

/// The scope a device sign-in saves after its request phase.
///
/// When the retry dropped the added scope, the saved value is `None`: that is
/// the scope actually sent, and a token response that omits `scope` then keeps
/// it that way instead of claiming `offline_access` was granted.
#[must_use]
pub fn saved_device_scope(sent_scope: Option<&str>, dropped_added_scope: bool) -> Option<String> {
    if dropped_added_scope {
        None
    } else {
        sent_scope.map(str::to_owned)
    }
}

/// Whether a registration response refuses the client because it asks for the
/// `refresh_token` grant.
///
/// `invalid_client_metadata` from a server whose `grant_types_supported` leaves
/// that grant out (Penpot). Both checks are needed: some servers forget to list
/// a grant they do support, and there it must stay.
#[must_use]
pub fn refresh_grant_refused(
    metadata: &AuthorizationServerMetadata,
    status: u16,
    body: &str,
) -> bool {
    let supported = metadata.grant_types_supported.as_ref();
    if status != 400 {
        return false;
    }
    let Some(supported) = supported else {
        return false;
    };
    if supported.iter().any(|grant| grant == "refresh_token") {
        return false;
    }
    body.contains("invalid_client_metadata")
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
    /// Wall-clock-free expiry instant for early renewal.
    expires_at: Option<Instant>,
    /// Lifetime the current access token was issued for.
    issued_lifetime: Option<Duration>,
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
        /// Lifetime the replacement access token was issued for, when the
        /// token endpoint reported one.
        expires_in: Option<Duration>,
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
    /// The paused early-renewal attempt's next allowed instant.
    early_renewal_retry_at: Mutex<Option<Instant>>,
}

impl Default for OAuthRefreshState {
    fn default() -> Self {
        Self {
            grant: Mutex::new(None),
            cooldown: OAuthRefreshCooldown::new(),
            early_renewal_retry_at: Mutex::new(None),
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
        self.install_grant_with_lifetime(access_token, refresh_token, None, None);
    }

    /// Install a grant together with the lifetime its access token was issued for.
    ///
    /// `expires_in` starts the early-renewal clock; `issued_lifetime` is the
    /// token's full lifetime, which caps the lead at half of a short token.
    /// The previous token's cooldown is discarded in the same step.
    pub fn install_grant_with_lifetime(
        &self,
        access_token: impl Into<String>,
        refresh_token: impl Into<String>,
        expires_in: Option<Duration>,
        issued_lifetime: Option<Duration>,
    ) {
        let refresh_token = Zeroizing::new(refresh_token.into());
        let refresh_token_digest = refresh_token_digest(refresh_token.as_str());
        let expires_at = expires_in.and_then(|lifetime| Instant::now().checked_add(lifetime));
        {
            let mut grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
            *grant = Some(OAuthRefreshGrant {
                access_token: Zeroizing::new(access_token.into()),
                refresh_token,
                refresh_token_digest,
                expires_at,
                issued_lifetime,
            });
        }
        self.cooldown.clear();
        *self
            .early_renewal_retry_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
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

    /// Access-token lifetime remaining at `now`, when expiry is known.
    #[must_use]
    pub fn remaining_access_lifetime(&self, now: Instant) -> Option<Duration> {
        let grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
        let expires_at = grant.as_ref()?.expires_at?;
        expires_at.checked_duration_since(now)
    }

    /// Whether an idle sign-in is inside its early-renewal window.
    ///
    /// A stored retry pause defers every attempt until it elapses. A grant with
    /// unknown expiry (a new sign-in that recorded no lifetime) is never
    /// renewed early.
    #[must_use]
    pub fn early_renewal_due(&self, now: Instant) -> bool {
        if self
            .early_renewal_retry_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|retry_at| retry_at > now)
        {
            return false;
        }
        let grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(grant) = grant.as_ref() else {
            return false;
        };
        let Some(remaining) = grant
            .expires_at
            .and_then(|expires_at| expires_at.checked_duration_since(now))
        else {
            return false;
        };
        early_renewal_due(remaining, grant.issued_lifetime)
    }

    /// Pause early renewal after one failed proactive attempt.
    ///
    /// The pause is half the remaining lifetime, capped at
    /// [`EARLY_RENEWAL_RETRY_SECONDS`], plus a bounded jitter derived from the
    /// refresh-token digest, so fleet processes holding the same grant do not
    /// all retry on the same tick while different grants spread out. A failure
    /// never blocks the normal expiry refresh: it only spaces proactive
    /// attempts, and the still-valid access token stays in place.
    pub fn record_early_renewal_failure(&self, now: Instant) {
        let (digest, base) = {
            let grant = self.grant.lock().unwrap_or_else(PoisonError::into_inner);
            let Some(grant) = grant.as_ref() else {
                return;
            };
            let remaining = grant
                .expires_at
                .and_then(|expires_at| expires_at.checked_duration_since(now));
            (
                grant.refresh_token_digest,
                remaining.map_or(
                    Duration::from_secs(EARLY_RENEWAL_RETRY_SECONDS),
                    early_renewal_retry_delay,
                ),
            )
        };
        let jitter = bounded_early_renewal_jitter(refresh_token_jitter_seed(&digest), base);
        let retry_at = now
            .checked_add(base)
            .and_then(|retry_at| retry_at.checked_add(jitter));
        *self
            .early_renewal_retry_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = retry_at;
    }

    /// Clear any early-renewal pause, for a new sign-in or a rotated grant.
    pub fn clear_early_renewal_pause(&self) {
        *self
            .early_renewal_retry_at
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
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
    ///
    /// `expires_in` is the lifetime the replacement access token was issued
    /// for: it is stored as the new expiry, so early renewal stays scheduled
    /// after every successful refresh instead of being erased until the next
    /// sign-in.
    pub fn record_refresh_success(
        &self,
        attempt: &RefreshAttempt,
        access_token: impl Into<String>,
        refresh_token: Option<&str>,
        expires_in: Option<Duration>,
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
            grant.expires_at = expires_in.and_then(|lifetime| Instant::now().checked_add(lifetime));
            grant.issued_lifetime = expires_in;
            if let Some(refresh_token) = refresh_token {
                grant.refresh_token = Zeroizing::new(refresh_token.to_owned());
                grant.refresh_token_digest = refresh_token_digest(refresh_token);
            }
            grant.refresh_token_digest
        };
        self.cooldown.remove(&previous_digest);
        self.cooldown.remove(&current_digest);
        self.clear_early_renewal_pause();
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
            self.clear_early_renewal_pause();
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

/// The OAuth device-authorization grant type (RFC 8628).
pub const DEVICE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
/// Authorization-server metadata discovery paths (RFC 8414 / OIDC).
pub const ASM_DISCOVERY_PATHS: &[&str] = &[
    "/.well-known/oauth-authorization-server",
    "/.well-known/openid-configuration",
];
/// The Entra multi-tenant authorization servers whose documents name the tenant template.
const ENTRA_MULTI_TENANT_SERVERS: &[&str] = &[
    "https://login.microsoftonline.com/common/v2.0",
    "https://login.microsoftonline.com/organizations/v2.0",
];
/// The Entra multi-tenant issuer template.
const ENTRA_TENANT_TEMPLATE_ISSUER: &str = "https://login.microsoftonline.com/{tenantid}/v2.0";

/// The origin of an HTTP(S) URL: scheme, host, and effective port.
///
/// Origins are the trust boundary for authorization-server metadata: a document
/// read from one origin may only name endpoints on that origin, or on the
/// issuer it declares. Default ports are filled in, so `https://host` and
/// `https://host:443` are one origin.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HttpOrigin {
    scheme: String,
    host: String,
    port: u16,
}

impl HttpOrigin {
    /// Parse *raw* into its origin, filling the scheme's default port.
    ///
    /// Returns `None` for a non-HTTP(S) scheme, a missing host, or a malformed
    /// port. Userinfo is left out, so a credential embedded in the URL cannot
    /// change the origin.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let parsed = Url::parse(raw).ok()?;
        let scheme = parsed.scheme();
        if !matches!(scheme, "http" | "https") {
            return None;
        }
        let host = parsed.host_str()?.to_ascii_lowercase();
        if host.is_empty() {
            return None;
        }
        let port = parsed.port_or_known_default()?;
        Some(Self {
            scheme: scheme.to_owned(),
            host,
            port,
        })
    }

    /// The lowercased scheme.
    #[must_use]
    pub fn scheme(&self) -> &str {
        &self.scheme
    }

    /// The lowercased host.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// The effective port, with the scheme default filled in.
    #[must_use]
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Whether the origin is HTTPS.
    #[must_use]
    pub fn is_https(&self) -> bool {
        self.scheme == "https"
    }
}

impl fmt::Display for HttpOrigin {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}://{}:{}", self.scheme, self.host, self.port)
    }
}

/// The authority (userinfo, host, and port) of *raw*, as `Url` normalizes it.
fn url_authority(raw: &str) -> Option<String> {
    let parsed = Url::parse(raw).ok()?;
    let serialized = parsed.as_str();
    let scheme_end = serialized.find("://")?;
    let authority_start = scheme_end + 3;
    let authority_end = serialized[authority_start..]
        .find(['/', '?', '#'])
        .map_or(serialized.len(), |offset| authority_start + offset);
    Some(serialized[authority_start..authority_end].to_owned())
}

/// Render *raw* without any userinfo, for error messages.
#[must_use]
pub fn sanitize_metadata_url(raw: &str) -> String {
    let Ok(mut parsed) = Url::parse(raw) else {
        return raw.to_owned();
    };
    if parsed.set_username("").is_err() {
        return raw.to_owned();
    }
    let _ = parsed.set_password(None);
    parsed.to_string()
}

/// The origin of *raw* as `scheme://host:port`, without userinfo or path.
fn origin_without_userinfo(raw: &str) -> Option<String> {
    let parsed = Url::parse(raw).ok()?;
    let scheme = parsed.scheme();
    let host = parsed.host_str()?;
    let mut origin = format!("{scheme}://{host}");
    if let Some(port) = parsed.port() {
        origin.push(':');
        origin.push_str(&port.to_string());
    }
    Some(origin)
}

/// Authorization-server metadata as validated and persisted.
///
/// The known fields are typed; every other field is preserved verbatim so a
/// document round-trips through the metadata cache without losing information
/// the SDK would read on the next start.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthorizationServerMetadata {
    /// The authorization server's issuer identifier.
    #[serde(default)]
    pub issuer: String,
    /// The browser authorization endpoint, when the server publishes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_endpoint: Option<String>,
    /// The token endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint: Option<String>,
    /// The dynamic client-registration endpoint, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration_endpoint: Option<String>,
    /// The device-authorization endpoint, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_authorization_endpoint: Option<String>,
    /// The grant types the server supports, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grant_types_supported: Option<Vec<String>>,
    /// Additional metadata fields preserved verbatim.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl AuthorizationServerMetadata {
    /// Validate one authorization-server metadata document.
    ///
    /// The issuer must be a non-empty string. Endpoints, when present, must be
    /// strings, and `grant_types_supported`, when present, must be an array of
    /// strings. Unknown fields are preserved in [`Self::extra`], except the
    /// Hermes binding labels: a document is untrusted input, so it can never
    /// smuggle the server, origin, or resource a saved document is bound to.
    pub fn from_document(document: &Value) -> Result<Self, McpOAuthError> {
        let Value::Object(map) = document else {
            return Err(McpOAuthError::Preflight(
                "OAuth metadata must be a JSON object".to_owned(),
            ));
        };
        let issuer = map
            .get("issuer")
            .and_then(Value::as_str)
            .filter(|issuer| !issuer.is_empty())
            .ok_or_else(|| {
                McpOAuthError::Preflight(
                    "OAuth metadata issuer must be a non-empty string".to_owned(),
                )
            })?
            .to_owned();
        let authorization_endpoint = optional_metadata_string(map, "authorization_endpoint")?;
        let token_endpoint = optional_metadata_string(map, "token_endpoint")?;
        let registration_endpoint = optional_metadata_string(map, "registration_endpoint")?;
        let device_authorization_endpoint =
            optional_metadata_string(map, "device_authorization_endpoint")?;
        let grant_types_supported = match map.get("grant_types_supported") {
            None | Some(Value::Null) => None,
            Some(Value::Array(grants)) => {
                let mut supported = Vec::with_capacity(grants.len());
                for grant in grants {
                    supported.push(
                        grant
                            .as_str()
                            .ok_or_else(|| {
                                McpOAuthError::Preflight(
                                    "OAuth metadata grant_types_supported must be an array of strings"
                                        .to_owned(),
                                )
                            })?
                            .to_owned(),
                    );
                }
                Some(supported)
            }
            Some(_) => {
                return Err(McpOAuthError::Preflight(
                    "OAuth metadata grant_types_supported must be an array of strings".to_owned(),
                ));
            }
        };
        let mut extra = BTreeMap::new();
        for (key, value) in map {
            if !matches!(
                key.as_str(),
                "issuer"
                    | "authorization_endpoint"
                    | "token_endpoint"
                    | "registration_endpoint"
                    | "device_authorization_endpoint"
                    | "grant_types_supported"
                    | "hermes_server"
                    | "hermes_served_from"
                    | "hermes_resource"
            ) {
                extra.insert(key.clone(), value.clone());
            }
        }
        Ok(Self {
            issuer,
            authorization_endpoint,
            token_endpoint,
            registration_endpoint,
            device_authorization_endpoint,
            grant_types_supported,
            extra,
        })
    }

    /// The document as persisted JSON, omitting absent fields.
    #[must_use]
    pub fn to_document(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| Value::Object(Map::new()))
    }

    /// The issuer identifier.
    #[must_use]
    pub fn issuer(&self) -> &str {
        &self.issuer
    }

    /// The endpoints a device login or a later refresh uses.
    pub fn endpoints(&self) -> impl Iterator<Item = &str> {
        [
            self.token_endpoint.as_deref(),
            self.registration_endpoint.as_deref(),
            self.device_authorization_endpoint.as_deref(),
        ]
        .into_iter()
        .flatten()
    }

    /// Every endpoint the document publishes, including the browser one.
    pub fn all_endpoints(&self) -> impl Iterator<Item = &str> {
        [
            self.authorization_endpoint.as_deref(),
            self.token_endpoint.as_deref(),
            self.registration_endpoint.as_deref(),
            self.device_authorization_endpoint.as_deref(),
        ]
        .into_iter()
        .flatten()
    }
}

fn optional_metadata_string(
    map: &Map<String, Value>,
    field: &str,
) -> Result<Option<String>, McpOAuthError> {
    match map.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(McpOAuthError::Preflight(format!(
            "OAuth metadata {field} must be a string"
        ))),
    }
}

/// Deserialize `hermes_server`: an absent key stays absent via `default`, a
/// present key yields `Some(...)` even when its value is JSON `null`.
// The nested option is the `known` distinction itself: outer absent versus
// inner absent is exactly what upstream persists differently.
#[allow(clippy::option_option)]
fn deserialize_recorded_server<'de, D>(deserializer: D) -> Result<Option<Option<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer).map(Some)
}

/// Whether *key* is a Hermes binding label, which only Hermes may write.
fn is_binding_label(key: &str) -> bool {
    matches!(
        key,
        "hermes_server" | "hermes_served_from" | "hermes_resource"
    )
}

/// A saved authorization-server metadata document plus Hermes binding records.
///
/// Serialization is explicit: preserved extra fields are written first and the
/// binding labels last, so a document key can never shadow the label that
/// decides which server and origin the document belongs to.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct PersistedAuthorizationServerMetadata {
    /// The authorization server's issuer identifier.
    #[serde(default)]
    pub issuer: String,
    /// The browser authorization endpoint, when the server publishes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authorization_endpoint: Option<String>,
    /// The token endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_endpoint: Option<String>,
    /// The dynamic client-registration endpoint, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registration_endpoint: Option<String>,
    /// The device-authorization endpoint, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_authorization_endpoint: Option<String>,
    /// The grant types the server supports, when advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grant_types_supported: Option<Vec<String>>,
    /// Whether a protected-resource metadata server selected this document, and which.
    ///
    /// `None` means the document does not record whether a server selected it
    /// (saved with `known=false`, the key is omitted). `Some(None)` records a
    /// known sign-in whose server selected nothing (`hermes_server: null`).
    #[allow(clippy::option_option)]
    #[serde(
        default,
        rename = "hermes_server",
        deserialize_with = "deserialize_recorded_server",
        skip_serializing_if = "Option::is_none"
    )]
    pub metadata_server: Option<Option<String>>,
    /// The origin the document was read from, recorded by `save_metadata`.
    #[serde(
        default,
        rename = "hermes_served_from",
        skip_serializing_if = "Option::is_none"
    )]
    pub served_from: Option<String>,
    /// The MCP server URL the document was discovered from.
    #[serde(
        default,
        rename = "hermes_resource",
        skip_serializing_if = "Option::is_none"
    )]
    pub resource: Option<String>,
    /// Additional metadata fields preserved verbatim.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Serialize for PersistedAuthorizationServerMetadata {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        self.to_document().serialize(serializer)
    }
}

impl PersistedAuthorizationServerMetadata {
    /// The persisted document, with every preserved extra field written before
    /// the binding labels.
    ///
    /// A document key that spells a binding label is therefore overwritten by
    /// the label Hermes recorded, never the other way around.
    #[must_use]
    pub fn to_document(&self) -> Value {
        let mut document = Map::new();
        for (key, value) in &self.extra {
            if !is_binding_label(key) {
                document.insert(key.clone(), value.clone());
            }
        }
        document.insert("issuer".to_owned(), Value::String(self.issuer.clone()));
        if let Some(endpoint) = &self.authorization_endpoint {
            document.insert(
                "authorization_endpoint".to_owned(),
                Value::String(endpoint.clone()),
            );
        }
        if let Some(endpoint) = &self.token_endpoint {
            document.insert("token_endpoint".to_owned(), Value::String(endpoint.clone()));
        }
        if let Some(endpoint) = &self.registration_endpoint {
            document.insert(
                "registration_endpoint".to_owned(),
                Value::String(endpoint.clone()),
            );
        }
        if let Some(endpoint) = &self.device_authorization_endpoint {
            document.insert(
                "device_authorization_endpoint".to_owned(),
                Value::String(endpoint.clone()),
            );
        }
        if let Some(grants) = &self.grant_types_supported {
            let grants: Vec<Value> = grants.iter().cloned().map(Value::String).collect();
            document.insert("grant_types_supported".to_owned(), Value::Array(grants));
        }
        if let Some(server) = &self.metadata_server {
            let server = server
                .as_ref()
                .map_or(Value::Null, |server| Value::String(server.clone()));
            document.insert("hermes_server".to_owned(), server);
        }
        if let Some(served_from) = &self.served_from {
            document.insert(
                "hermes_served_from".to_owned(),
                Value::String(served_from.clone()),
            );
        }
        if let Some(resource) = &self.resource {
            document.insert(
                "hermes_resource".to_owned(),
                Value::String(resource.clone()),
            );
        }
        Value::Object(document)
    }

    /// Build the persisted record from a live document and its binding labels.
    #[must_use]
    pub fn from_metadata(
        metadata: &AuthorizationServerMetadata,
        server: Option<&str>,
        known: bool,
        served_from: Option<&str>,
        resource: Option<&str>,
    ) -> Self {
        Self {
            issuer: metadata.issuer.clone(),
            authorization_endpoint: metadata.authorization_endpoint.clone(),
            token_endpoint: metadata.token_endpoint.clone(),
            registration_endpoint: metadata.registration_endpoint.clone(),
            device_authorization_endpoint: metadata.device_authorization_endpoint.clone(),
            grant_types_supported: metadata.grant_types_supported.clone(),
            metadata_server: if known {
                Some(
                    server
                        .filter(|server| !server.is_empty())
                        .map(str::to_owned),
                )
            } else {
                None
            },
            served_from: served_from.and_then(origin_without_userinfo),
            resource: resource
                .filter(|resource| !resource.is_empty())
                .map(str::to_owned),
            extra: metadata
                .extra
                .iter()
                .filter(|(key, _)| !is_binding_label(key))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }
    }

    /// The live document, dropping the binding labels.
    #[must_use]
    pub fn into_metadata(self) -> AuthorizationServerMetadata {
        AuthorizationServerMetadata {
            issuer: self.issuer,
            authorization_endpoint: self.authorization_endpoint,
            token_endpoint: self.token_endpoint,
            registration_endpoint: self.registration_endpoint,
            device_authorization_endpoint: self.device_authorization_endpoint,
            grant_types_supported: self.grant_types_supported,
            extra: self.extra,
        }
    }
}

/// Whether two issuer identifiers name the same server (RFC 8414 section 3.3).
///
/// Exact string equality, except that a root issuer with and without its
/// trailing slash (`scheme://authority` and `scheme://authority/`) name the
/// same server.
#[must_use]
pub fn issuers_match(left: &str, right: &str) -> bool {
    if left == right {
        return true;
    }
    let (shorter, longer) = if left.len() <= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    let Some(rest) = longer.strip_prefix(shorter) else {
        return false;
    };
    if rest != "/" {
        return false;
    }
    let Some(scheme_end) = shorter.find("://") else {
        return false;
    };
    let scheme = &shorter[..scheme_end];
    if scheme.is_empty() || scheme.to_ascii_lowercase() != scheme {
        return false;
    }
    let authority = &shorter[scheme_end + 3..];
    !authority.is_empty()
        && !authority.contains('/')
        && !authority.contains('?')
        && !authority.contains('#')
}

/// Whether *metadata* may stand in for the exact-issuer match of RFC 8414
/// section 3.3 because it is the document of the path-scoped authorization
/// server *auth_server_url* and names that server's origin.
///
/// The response must be the document fetched directly (no redirect) from the
/// RFC 8414 section 3.1 well-known URL derived from the advertised identifier,
/// `<origin>/.well-known/oauth-authorization-server<path>`, and its issuer
/// must be exactly that origin. Whoever can publish that document already
/// controls the origin's well-known tree, so accepting it grants a
/// path-controlling attacker nothing.
#[must_use]
pub fn metadata_issued_by_origin(
    metadata: &AuthorizationServerMetadata,
    auth_server_url: Option<&str>,
    response_url: &str,
    status: u16,
) -> bool {
    let Some(auth_server_url) = auth_server_url.filter(|url| !url.is_empty()) else {
        return false;
    };
    let Ok(parsed) = Url::parse(auth_server_url) else {
        return false;
    };
    let path = parsed.path().trim_end_matches('/');
    if path.is_empty()
        || path.split('/').any(|segment| segment == "..")
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || status != 200
    {
        return false;
    }
    let Some(authority) = url_authority(auth_server_url) else {
        return false;
    };
    let origin = format!("{}://{}", parsed.scheme(), authority);
    let derived = format!("{origin}/.well-known/oauth-authorization-server{path}");
    response_url == derived && metadata.issuer.trim_end_matches('/') == origin
}

/// Whether *metadata* is the document of a known Entra multi-tenant endpoint
/// whose issuer is the documented `{tenantid}` template instead of a concrete
/// identifier.
///
/// The advertised server must be exactly one of the two Entra multi-tenant
/// endpoints, and the issuer must be exactly the template on that same host.
/// The comparison decodes one level of percent-encoding, so both the literal
/// braces and their encoded form are accepted.
#[must_use]
pub fn entra_issuer_template_matches(
    metadata: &AuthorizationServerMetadata,
    auth_server_url: Option<&str>,
) -> bool {
    let Some(auth_server_url) = auth_server_url else {
        return false;
    };
    if !ENTRA_MULTI_TENANT_SERVERS.contains(&auth_server_url.trim_end_matches('/')) {
        return false;
    }
    percent_decode(&metadata.issuer).trim_end_matches('/') == ENTRA_TENANT_TEMPLATE_ISSUER
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Percent-decode *raw* one level, leaving invalid sequences untouched.
fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && let Some(high) = bytes.get(index + 1).copied().and_then(hex_nibble)
            && let Some(low) = bytes.get(index + 2).copied().and_then(hex_nibble)
        {
            decoded.push(high * 16 + low);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Whether *metadata* is the advertised server's own document, in an issuer
/// shape the sign-in flow accepts: the advertised issuer itself, its origin, or
/// the Entra multi-tenant template.
#[must_use]
pub fn metadata_names_server(metadata: &AuthorizationServerMetadata, advertised: &str) -> bool {
    let issuer = &metadata.issuer;
    if issuers_match(issuer, advertised) {
        return true;
    }
    let Ok(parsed) = Url::parse(advertised) else {
        return false;
    };
    let origin = format!(
        "{}://{}",
        parsed.scheme(),
        url_authority(advertised).unwrap_or_default()
    );
    if issuer.trim_end_matches('/') == origin {
        return true;
    }
    entra_issuer_template_matches(metadata, Some(advertised))
}

/// Whether metadata issuer *issuer* belongs to the server the SDK knows as
/// *advertised*: a shape the sign-in flow accepts, or *advertised* is the bare
/// origin of the host *issuer* lives on.
#[must_use]
pub fn issuer_names_server(issuer: &str, advertised: &str) -> bool {
    let Ok(target) = Url::parse(advertised) else {
        return false;
    };
    if matches!(target.path(), "" | "/")
        && let Ok(parsed_issuer) = Url::parse(issuer)
        && parsed_issuer.scheme() == target.scheme()
        && url_authority(issuer) == url_authority(advertised)
    {
        return true;
    }
    metadata_names_server(
        &AuthorizationServerMetadata {
            issuer: issuer.to_owned(),
            ..AuthorizationServerMetadata::default()
        },
        advertised,
    )
}

/// Whether *response_url* is on the advertised server's origin, or is its HTTPS
/// upgrade: HTTP to HTTPS on the same host, both on their default ports.
///
/// The MCP SDK follows discovery redirects by the same rule.
#[must_use]
pub fn served_by_advertised_server(auth_server_url: Option<&str>, response_url: &str) -> bool {
    let Some(advertised) = auth_server_url.and_then(HttpOrigin::parse) else {
        return false;
    };
    let Some(served) = HttpOrigin::parse(response_url) else {
        return false;
    };
    served == advertised
        || (advertised.scheme() == "http"
            && advertised.port() == 80
            && served
                == HttpOrigin {
                    scheme: "https".to_owned(),
                    host: advertised.host().to_owned(),
                    port: 443,
                })
}

/// Whether a saved document may be used without fetching it again.
///
/// An issuer that is exactly the advertised server needs nothing more. In any
/// other spelling (root slash, origin of a path-scoped server, Entra template)
/// the document counts when that server served it, as for a live one. A document
/// without that record counts while every endpoint is the server's own, so
/// nothing can be sent elsewhere.
///
/// Without an advertised server (no protected-resource metadata, or saved before
/// the server was recorded) the issuer stands in for it, as in device login: the
/// endpoints are its own, or it served the document.
#[must_use]
pub fn saved_metadata_usable(
    metadata: &AuthorizationServerMetadata,
    known: bool,
    server: Option<&str>,
    served_from: Option<&str>,
) -> bool {
    let issuer = &metadata.issuer;
    if known && server == Some(issuer.as_str()) {
        return true;
    }
    if let Some(server) = server
        && !Url::parse(server)
            .map_or_default(|parsed| parsed.path().to_owned())
            .trim_matches('/')
            .is_empty()
        && issuer.trim_end_matches('/') == server.trim_end_matches('/')
    {
        return true;
    }
    let advertised = server.filter(|server| !server.is_empty()).unwrap_or(issuer);
    if let (Some(server), Some(served_from)) = (
        server.filter(|server| !server.is_empty()),
        served_from.filter(|served_from| !served_from.is_empty()),
    ) {
        return served_by_advertised_server(Some(server), served_from);
    }
    metadata
        .all_endpoints()
        .all(|endpoint| served_by_advertised_server(Some(advertised), endpoint))
        || served_by_advertised_server(Some(issuer), served_from.unwrap_or_default())
}

/// Why one device-login metadata document was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceMetadataError {
    /// The document is not a JSON object or has invalid fields.
    InvalidFields,
    /// The document names an issuer other than the expected one.
    IssuerMismatch(String),
    /// The document does not advertise device authorization.
    NoDeviceAuthorization,
    /// The document does not advertise the device_code grant.
    NoDeviceGrant,
    /// The document was served with a non-success HTTP status.
    HttpStatus(u16),
}

impl DeviceMetadataError {
    /// The human-readable reason, as the upstream error string.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::InvalidFields => "OAuth metadata has invalid fields".to_owned(),
            Self::IssuerMismatch(message) => message.clone(),
            Self::NoDeviceAuthorization => {
                "Server does not advertise device authorization; use --flow browser if supported"
                    .to_owned()
            }
            Self::NoDeviceGrant => "Server does not advertise the device_code grant".to_owned(),
            Self::HttpStatus(status) => format!("OAuth metadata failed (HTTP {status})"),
        }
    }

    /// Convert into the connector error the device flow reports.
    #[must_use]
    pub fn into_oauth_error(self) -> McpOAuthError {
        if let Self::InvalidFields = self {
            McpOAuthError::Preflight("Device OAuth response has invalid fields".to_owned())
        } else {
            McpOAuthError::Preflight(self.message())
        }
    }
}

/// Parse one device-login metadata document, requiring a device authorization
/// endpoint and the named issuer.
pub fn device_metadata_from_document(
    document: &Value,
    auth_server_url: Option<&str>,
    response_url: &str,
    status: u16,
) -> Result<AuthorizationServerMetadata, DeviceMetadataError> {
    if !(200..=299).contains(&status) {
        return Err(DeviceMetadataError::HttpStatus(status));
    }
    let Value::Object(map) = document else {
        return Err(DeviceMetadataError::InvalidFields);
    };
    let has_device_endpoint = map
        .get("device_authorization_endpoint")
        .and_then(Value::as_str)
        .is_some_and(|endpoint| !endpoint.is_empty());
    if !has_device_endpoint {
        return Err(DeviceMetadataError::NoDeviceAuthorization);
    }
    let metadata = AuthorizationServerMetadata::from_document(document)
        .map_err(|_| DeviceMetadataError::InvalidFields)?;
    let expected = auth_server_url
        .map(|url| url.trim_end_matches('/'))
        .filter(|expected| !expected.is_empty());
    if let Some(expected) = expected
        && !metadata_issued_by_origin(&metadata, auth_server_url, response_url, status)
        && metadata.issuer.trim_end_matches('/') != expected
        && !entra_issuer_template_matches(&metadata, auth_server_url)
    {
        return Err(DeviceMetadataError::IssuerMismatch(format!(
            "Authorization server metadata issuer mismatch: {} != {}",
            metadata.issuer, expected
        )));
    }
    Ok(metadata)
}

/// Require the document to advertise the device_code grant when it lists grants.
pub fn require_device_grant(
    metadata: &AuthorizationServerMetadata,
) -> Result<(), DeviceMetadataError> {
    if let Some(grants) = &metadata.grant_types_supported
        && !grants.iter().any(|grant| grant == DEVICE_GRANT)
    {
        return Err(DeviceMetadataError::NoDeviceGrant);
    }
    Ok(())
}

/// Whether every endpoint a device login or a later refresh uses is on the
/// origin of the document's own issuer.
#[must_use]
pub fn endpoints_on_issuer_origin(metadata: &AuthorizationServerMetadata) -> bool {
    let Some(issuer) = HttpOrigin::parse(&metadata.issuer) else {
        return false;
    };
    metadata
        .endpoints()
        .all(|endpoint| HttpOrigin::parse(endpoint) == Some(issuer.clone()))
}

/// The ordered well-known URLs for authorization-server metadata discovery.
///
/// With an advertised server, the RFC 8414 path-aware URL comes first, then
/// the path-aware OIDC URL, then the OIDC URL appended to the path. Without
/// one, the legacy root well-known URL is used.
#[must_use]
pub fn authorization_server_discovery_urls(
    auth_server_url: Option<&str>,
    server_url: &str,
) -> Vec<String> {
    let oauth_authorization_server = ASM_DISCOVERY_PATHS.first().copied().unwrap_or_default();
    let openid_configuration = ASM_DISCOVERY_PATHS.get(1).copied().unwrap_or_default();
    let Some(auth_server_url) = auth_server_url.filter(|url| !url.is_empty()) else {
        let scheme = Url::parse(server_url).map_or_default(|parsed| parsed.scheme().to_owned());
        return vec![format!(
            "{scheme}://{}{oauth_authorization_server}",
            url_authority(server_url).unwrap_or_default()
        )];
    };
    let Ok(parsed) = Url::parse(auth_server_url) else {
        return Vec::new();
    };
    let base = format!(
        "{}://{}",
        parsed.scheme(),
        url_authority(auth_server_url).unwrap_or_default()
    );
    let path = parsed.path().trim_end_matches('/');
    if !path.is_empty() {
        return vec![
            format!("{base}{oauth_authorization_server}{path}"),
            format!("{base}{openid_configuration}{path}"),
            format!("{base}{path}{openid_configuration}"),
        ];
    }
    vec![
        format!("{base}{oauth_authorization_server}"),
        format!("{base}{openid_configuration}"),
    ]
}

/// The outcome of one metadata discovery request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetadataFetch {
    /// A response with a status and parsed JSON body.
    Response {
        /// The URL the document was read from (the final URL after redirects).
        url: String,
        /// The HTTP status code.
        status: u16,
        /// The parsed JSON body.
        body: Value,
    },
    /// A transport error: the connection failed before a response arrived.
    NetworkError,
}

fn issuer_mismatch_error(document_url: &str, named: &str) -> McpOAuthError {
    McpOAuthError::Preflight(format!(
        "Authorization server metadata issuer mismatch: {} names {}",
        sanitize_metadata_url(document_url),
        named
    ))
}

/// The metadata a saved sign-in refreshes with: the document to use, the
/// server it belongs to (`None` when the document names only the origin of a
/// path-scoped server), and the URL the document was read from.
pub type SavedOwnerDiscovery = (AuthorizationServerMetadata, Option<String>, Option<String>);

/// Discover the metadata a device login needs when the MCP host served a
/// document naming an issuer on another origin.
///
/// The named issuer is the server the client gets bound to, so the endpoints
/// must be that issuer's: they are on its origin, or its own document lists
/// them. Returns the document to use, the server it belongs to (`None` when the
/// document names only the origin of a path-scoped server), and the URL the
/// document was read from.
///
/// *owner* is the issuer of a sign-in to refresh, which needs no device login,
/// nor *metadata* of the MCP host. When the issuer answered without a usable
/// document, [`McpOAuthError::ServerPublishesNothing`] names the servers asked.
pub fn named_issuer_metadata_for_owner(
    metadata: &AuthorizationServerMetadata,
    document_url: &str,
    server_url: &str,
    owner: Option<&str>,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<SavedOwnerDiscovery, McpOAuthError> {
    let named = owner
        .filter(|owner| !owner.is_empty())
        .map_or_else(|| metadata.issuer.clone(), str::to_owned);
    let issuer =
        HttpOrigin::parse(&named).ok_or_else(|| issuer_mismatch_error(document_url, &named))?;
    let served_from = HttpOrigin::parse(document_url)
        .ok_or_else(|| issuer_mismatch_error(document_url, &named))?;
    if issuer == served_from {
        return Ok((metadata.clone(), None, Some(document_url.to_owned())));
    }
    let mismatch = issuer_mismatch_error(document_url, &named);
    if served_from.is_https() && !issuer.is_https() {
        return Err(McpOAuthError::Preflight(format!(
            "{mismatch}, which does not use https"
        )));
    }
    if endpoints_on_issuer_origin(metadata) {
        let mut accepted = metadata.clone();
        if let Some(authorization_endpoint) = accepted.authorization_endpoint.as_deref()
            && HttpOrigin::parse(authorization_endpoint) != Some(issuer)
        {
            // Device login never opens it, but it would be saved, and a browser
            // sign-in can start from saved metadata.
            accepted.authorization_endpoint = None;
        }
        return Ok((accepted, None, Some(document_url.to_owned())));
    }
    let mut reason = "No OAuth authorization server metadata found".to_owned();
    let mut answered = true;
    let mut servers = vec![named.clone()];
    for url in authorization_server_discovery_urls(Some(&named), server_url) {
        match fetch(&url) {
            MetadataFetch::NetworkError => {
                "OAuth metadata network request failed; check the connection and try again"
                    .clone_into(&mut reason);
                answered = false;
            }
            MetadataFetch::Response {
                url: response_url,
                status,
                body,
            } => {
                if status == 404 {
                    continue;
                }
                answered = answered && metadata_answer_is_definite(status);
                let parsed = if owner.is_some() {
                    refresh_metadata_from_document(
                        &body,
                        Some(named.as_str()),
                        &response_url,
                        status,
                    )
                } else {
                    device_metadata_from_document(
                        &body,
                        Some(named.as_str()),
                        &response_url,
                        status,
                    )
                    .and_then(|own| require_device_grant(&own).map(|()| own))
                };
                match parsed {
                    Ok(own) => {
                        servers.clear();
                        return Ok((own, Some(named), Some(response_url)));
                    }
                    Err(error) => {
                        reason = if let DeviceMetadataError::InvalidFields = error {
                            "OAuth metadata has invalid fields".to_owned()
                        } else {
                            error.message()
                        };
                    }
                }
            }
        }
    }
    let failure = format!(
        "{mismatch} with endpoints on another host, and that issuer's own metadata could not be used: {reason}"
    );
    if answered {
        Err(McpOAuthError::ServerPublishesNothing {
            message: failure,
            servers,
        })
    } else {
        Err(McpOAuthError::Preflight(failure))
    }
}

/// Discover the metadata a device login needs when the MCP host served a
/// document naming an issuer on another origin.
pub fn named_issuer_metadata(
    metadata: &AuthorizationServerMetadata,
    document_url: &str,
    server_url: &str,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<(AuthorizationServerMetadata, Option<String>), McpOAuthError> {
    let (metadata, server, _url) =
        named_issuer_metadata_for_owner(metadata, document_url, server_url, None, fetch)?;
    Ok((metadata, server))
}

/// Discover the device-login metadata for one MCP server.
///
/// Returns the document to use, the server it belongs to (the advertised server,
/// or the named issuer whose own document was read), and the URL the document
/// was read from. *owner* is the issuer of a sign-in to refresh, which needs no
/// device login.
pub fn device_metadata_for_owner(
    server_url: &str,
    auth_server_url: Option<&str>,
    owner: Option<&str>,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<SavedOwnerDiscovery, McpOAuthError> {
    let advertised = auth_server_url.filter(|url| !url.is_empty());
    let mut reason = "No OAuth authorization server metadata found".to_owned();
    let mut answered = true;
    // Whether every named-server discovery URL answered that it authoritatively
    // holds no document (404/410). Only then may the MCP host's own copy stand
    // in: a transient network or TLS failure says nothing about the named
    // server and must stay a preflight failure.
    let mut all_discovery_absent = true;
    let mut servers = advertised
        .map(str::to_owned)
        .into_iter()
        .collect::<Vec<_>>();
    for url in authorization_server_discovery_urls(advertised, server_url) {
        let fetched = fetch(&url);
        if metadata_discovery_absent(&fetched) {
            continue;
        }
        all_discovery_absent = false;
        let MetadataFetch::Response {
            url: response_url,
            status,
            body,
        } = fetched
        else {
            "Device OAuth network request failed".clone_into(&mut reason);
            answered = false;
            continue;
        };
        let metadata = if owner.is_some() {
            refresh_metadata_from_document(&body, advertised, &response_url, status)
        } else {
            device_metadata_from_document(&body, advertised, &response_url, status)
        }
        .map_err(DeviceMetadataError::into_oauth_error)?;
        let (metadata, server) = if let Some(advertised) = advertised {
            (metadata, Some(advertised.to_owned()))
        } else {
            let (metadata, server, _url) = named_issuer_metadata_for_owner(
                &metadata,
                &response_url,
                server_url,
                owner,
                fetch,
            )?;
            (metadata, server)
        };
        if owner.is_none() {
            require_device_login(&metadata, &servers)?;
        }
        servers.clear();
        return Ok((metadata, server, Some(response_url)));
    }
    // Some servers publish their authorization-server metadata only on the MCP
    // host itself (mcp.hevy.com): every discovery URL of the named server came
    // back authoritatively empty, so its own copy is the last place the
    // document can live. A transient failure never reaches this fallback.
    if all_discovery_absent
        && let Some((metadata, url)) = fetch_mcp_host_metadata(server_url, advertised, fetch)
    {
        if owner.is_none() {
            require_device_login(&metadata, &servers)?;
        }
        return Ok((metadata, advertised.map(str::to_owned), Some(url)));
    }
    if answered {
        Err(McpOAuthError::ServerPublishesNothing {
            message: reason,
            servers,
        })
    } else {
        Err(McpOAuthError::Preflight(reason))
    }
}

/// The MCP server's own copy of the authorization-server metadata, read only
/// when the named *auth_server_url* has none.
///
/// Some servers (mcp.hevy.com) publish it only there. `None` when no server is
/// named, or that URL is already one of the named server's discovery URLs.
#[must_use]
pub fn mcp_host_metadata_url(auth_server_url: Option<&str>, server_url: &str) -> Option<String> {
    let auth_server_url = auth_server_url.filter(|url| !url.trim().is_empty())?;
    let own = authorization_server_discovery_urls(None, server_url)
        .first()?
        .clone();
    authorization_server_discovery_urls(Some(auth_server_url), server_url)
        .iter()
        .all(|url| *url != own)
        .then_some(own)
}

/// Whether a discovery response says its URL holds no document.
///
/// A network failure, a server error, a rate limit, a refusal (a firewall's
/// 403), or an unreadable page says nothing about that.
#[must_use]
pub fn metadata_discovery_absent(fetch: &MetadataFetch) -> bool {
    matches!(
        fetch,
        MetadataFetch::Response {
            status: 404 | 410,
            ..
        }
    )
}

/// Whether metadata read from the MCP host may stand in for *auth_server_url*'s
/// own document.
///
/// The MCP host does not control that server, so naming it as the issuer proves
/// nothing by itself: every endpoint must live on the issuer's origin too, or
/// an MCP server could name a real sign-in page and collect the code and client
/// secret at a token endpoint of its own.
#[must_use]
pub fn mcp_host_metadata_names_server(
    metadata: &AuthorizationServerMetadata,
    auth_server_url: &str,
) -> bool {
    issuers_match(metadata.issuer(), auth_server_url) && endpoints_on_issuer_origin(metadata)
}

/// For a device login at a server that has no document: `(metadata, URL)` of the
/// MCP host's copy, or `None` when there is none that may stand in, which
/// leaves the login where it was.
pub fn fetch_mcp_host_metadata(
    server_url: &str,
    auth_server_url: Option<&str>,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Option<(AuthorizationServerMetadata, String)> {
    let own = mcp_host_metadata_url(auth_server_url, server_url)?;
    let auth_server_url = auth_server_url?;
    let MetadataFetch::Response {
        url,
        status: 200,
        body,
    } = fetch(&own)
    else {
        tracing::debug!(
            server = %sanitize_metadata_url(auth_server_url),
            "the MCP host holds no usable authorization-server metadata"
        );
        return None;
    };
    let Ok(metadata) = AuthorizationServerMetadata::from_document(&body) else {
        tracing::debug!(
            server = %sanitize_metadata_url(auth_server_url),
            "the MCP host's authorization-server metadata has invalid fields"
        );
        return None;
    };
    if mcp_host_metadata_names_server(&metadata, auth_server_url) {
        tracing::info!(
            server = %sanitize_metadata_url(auth_server_url),
            host = %sanitize_metadata_url(&url),
            "the server publishes no metadata; using the copy on the MCP host"
        );
        return Some((metadata, url));
    }
    tracing::warn!(
        server = %sanitize_metadata_url(auth_server_url),
        host = %sanitize_metadata_url(&url),
        "ignoring authorization-server metadata from the MCP host: its issuer or endpoints are not those of the server"
    );
    None
}

/// Discover the device-login metadata for one MCP server.
pub fn device_metadata(
    server_url: &str,
    auth_server_url: Option<&str>,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<(AuthorizationServerMetadata, Option<String>), McpOAuthError> {
    let (metadata, server, _url) =
        device_metadata_for_owner(server_url, auth_server_url, None, fetch)?;
    Ok((metadata, server))
}

/// Discover the metadata a saved sign-in refreshes with, bound to the issuer
/// its token file records.
///
/// *owner* is the issuer of the saved sign-in, so the discovery needs no
/// device login and accepts the document its own server names. The issuer the
/// document names is compared in the spelling RFC 8414 normalization accepts,
/// so a trailing slash or a default port never reads as another server.
pub fn discover_metadata_for_saved_owner(
    server_url: &str,
    auth_server_url: Option<&str>,
    owner: &str,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<SavedOwnerDiscovery, McpOAuthError> {
    let named = owner.trim_end_matches('/');
    let (metadata, server, served_from) =
        device_metadata_for_owner(server_url, auth_server_url, Some(named), fetch)?;
    let discovered = metadata.issuer.trim_end_matches('/');
    if !same_issuer(discovered, named) && !metadata_names_server(&metadata, named) {
        return Err(McpOAuthError::Preflight(format!(
            "Authorization server metadata issuer mismatch: {} != {named}",
            metadata.issuer
        )));
    }
    Ok((metadata, server, served_from))
}

/// Refresh a saved sign-in's metadata from its own server, keeping the grant.
///
/// Loads the issuer the token file records, discovers the metadata that issuer
/// publishes (needing no device login), and reports the live state. A server
/// that publishes nothing usable is reported with the advice that names the
/// exact server, and the stored sign-in is kept rather than signed out.
pub fn refresh_saved_sign_in(
    store: &OAuthSignInStore,
    server_url: &str,
    auth_server_url: Option<&str>,
    fetch: &mut dyn FnMut(&str) -> MetadataFetch,
) -> Result<OAuthMetadataState, McpOAuthError> {
    let loaded = store.load_metadata().map_err(|_| {
        McpOAuthError::Preflight("the saved sign-in metadata could not be read".to_owned())
    })?;
    let mut state =
        OAuthMetadataState::from_loaded(&loaded, store.loaded_issuer().as_deref(), None);
    let Some(owner) = state
        .loaded_issuer
        .clone()
        .filter(|issuer| !issuer.is_empty())
    else {
        return Ok(state);
    };
    match discover_metadata_for_saved_owner(server_url, auth_server_url, &owner, fetch) {
        Ok((metadata, server, served_from)) => {
            state.metadata = Some(metadata);
            state.auth_server_url = server;
            state.served_from = served_from;
            state.unpublished = None;
            Ok(state)
        }
        Err(McpOAuthError::ServerPublishesNothing { servers, .. }) => {
            let own = store.sign_in_servers();
            let advice = McpOAuthError::ServerPublishesNothing {
                message: String::new(),
                servers,
            }
            .sign_in_advice(&own)
            .unwrap_or_default();
            state.unpublished = Some(advice);
            Ok(state)
        }
        Err(error) => Err(error),
    }
}

/// The token pair a discovery started from.
///
/// Both tokens are secrets: the `Debug` representation redacts them, so a
/// logged identity never carries the grant.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthGrantIdentity {
    access_token: String,
    refresh_token: Option<String>,
}

impl fmt::Debug for OAuthGrantIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OAuthGrantIdentity")
            .field("access_token", &"[redacted]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[redacted]"),
            )
            .finish()
    }
}

impl OAuthGrantIdentity {
    /// Build the identity from one access token and optional refresh token.
    #[must_use]
    pub fn new(access_token: impl Into<String>, refresh_token: Option<impl Into<String>>) -> Self {
        Self {
            access_token: access_token.into(),
            refresh_token: refresh_token.map(Into::into),
        }
    }

    /// The access token.
    #[must_use]
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The refresh token, when one is stored.
    #[must_use]
    pub fn refresh_token(&self) -> Option<&str> {
        self.refresh_token.as_deref()
    }

    /// Read the identity from a saved token document.
    #[must_use]
    pub fn from_json(value: &Value) -> Option<Self> {
        let map = value.as_object()?;
        let access_token = map.get("access_token")?.as_str()?.to_owned();
        let refresh_token = map
            .get("refresh_token")
            .and_then(Value::as_str)
            .filter(|token| !token.is_empty())
            .map(str::to_owned);
        Some(Self {
            access_token,
            refresh_token,
        })
    }
}

/// One write the sign-in settlement performs, in the order it performs them.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignInWrite {
    /// The client registration file.
    ClientInfo,
    /// The token file.
    Tokens,
    /// The metadata file, written last.
    Metadata,
}

/// The token-file writes that fail, for deterministic settlement tests.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct WriteFailures {
    client_info: bool,
    tokens: bool,
    metadata: bool,
}

/// A held cross-process sign-in lock, reporting whether the saved sign-in
/// still matches the identity discovery started from.
pub struct TokenFileGuard<'a> {
    store: &'a OAuthSignInStore,
    held: bool,
    _lock: ClientBindingLock,
}

impl TokenFileGuard<'_> {
    /// Whether the token file still holds the identity discovery started from.
    #[must_use]
    pub fn held(&self) -> bool {
        self.held
    }

    /// Re-read the token file under the lock.
    pub fn read_tokens(&self) -> io::Result<Option<Value>> {
        OAuthSignInStore::read_json(&self.store.tokens_path)
    }

    /// Write the token file under the lock.
    pub fn write_tokens(&self, value: &Value) -> io::Result<()> {
        #[cfg(test)]
        {
            if self.store.write_fails(SignInWrite::Tokens) {
                return Err(io::Error::other("injected token write failure"));
            }
            self.store.record_write(SignInWrite::Tokens);
        }
        OAuthSignInStore::write_json(&self.store.tokens_path, value)
    }

    /// Write the client registration under the lock.
    pub fn write_client_info(&self, value: &Value) -> io::Result<()> {
        #[cfg(test)]
        {
            if self.store.write_fails(SignInWrite::ClientInfo) {
                return Err(io::Error::other("injected client write failure"));
            }
            self.store.record_write(SignInWrite::ClientInfo);
        }
        OAuthSignInStore::write_json(&self.store.client_info_path, value)
    }

    /// Write the metadata document under the lock.
    pub fn write_metadata(&self, value: &PersistedAuthorizationServerMetadata) -> io::Result<()> {
        #[cfg(test)]
        {
            if self.store.write_fails(SignInWrite::Metadata) {
                return Err(io::Error::other("injected metadata write failure"));
            }
            self.store.record_write(SignInWrite::Metadata);
        }
        OAuthSignInStore::write_json(&self.store.metadata_path, value)
    }
}

/// Sanitize a server name for use as a filename (no path separators).
fn safe_storage_component(raw: &str) -> String {
    let sanitized: String = raw
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = sanitized.trim_matches('_');
    let truncated: String = trimmed.chars().take(128).collect();
    if truncated.is_empty() {
        "default".to_owned()
    } else {
        truncated
    }
}

/// Normalize an MCP server URL for binding comparisons.
///
/// Scheme and host are lowercased, default ports are omitted, and trailing path
/// slashes are removed. Query strings and fragments remain significant. Malformed
/// values and non-HTTP schemes are returned trimmed, matching the fail-closed
/// treatment of legacy records.
fn server_resource_key(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let Ok(parsed) = Url::parse(trimmed) else {
        return Some(trimmed.to_owned());
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return Some(trimmed.to_owned());
    }
    let Some(host) = parsed.host() else {
        return Some(trimmed.to_owned());
    };
    let mut authority = String::new();
    if !parsed.username().is_empty() || parsed.password().is_some() {
        authority.push_str(parsed.username());
        if let Some(password) = parsed.password() {
            authority.push(':');
            authority.push_str(password);
        }
        authority.push('@');
    }
    match host {
        Host::Ipv6(address) => {
            authority.push('[');
            authority.push_str(&address.to_string());
            authority.push(']');
        }
        Host::Ipv4(address) => authority.push_str(&address.to_string()),
        Host::Domain(domain) => authority.push_str(domain),
    }
    let default_port = if parsed.scheme() == "http" { 80 } else { 443 };
    if let Some(port) = parsed.port().filter(|port| *port != default_port) {
        authority.push(':');
        authority.push_str(&port.to_string());
    }
    let mut normalized = format!("{}://{authority}", parsed.scheme());
    normalized.push_str(parsed.path().trim_end_matches('/'));
    if let Some(query) = parsed.query() {
        normalized.push('?');
        normalized.push_str(query);
    }
    if let Some(fragment) = parsed.fragment() {
        normalized.push('#');
        normalized.push_str(fragment);
    }
    Some(normalized)
}

/// Whether a recorded MCP server URL is usable for the requested URL.
///
/// A missing record is a legacy value that adopts the first URL it is used with.
fn bound_to_server_url(stored: Option<&str>, current: Option<&str>) -> bool {
    let Some(current) = server_resource_key(current) else {
        return true;
    };
    server_resource_key(stored).is_none_or(|stored| stored == current)
}

/// Return the resource that owns a metadata document.
///
/// A document saved before metadata records existed belongs to the saved sign-in
/// beside it, so the sign-in record is the fallback.
fn metadata_resource(recorded: Option<&str>, fallback: Option<&str>) -> Option<String> {
    server_resource_key(recorded).or_else(|| server_resource_key(fallback))
}

/// The name of the cross-process sign-in lock file.
const CLIENT_BINDING_LOCK_FILE: &str = ".client-binding.lock";

/// Counter for unique temporary sign-in file names.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Create *directory* and its parents with owner-only permissions on Unix.
///
/// An existing directory is tightened to `0700` as well, so a directory
/// created with looser permissions by an earlier version is repaired.
fn create_private_dir_all(directory: &Path) -> io::Result<()> {
    if directory.as_os_str().is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(directory)?;
        let mut permissions = fs::metadata(directory)?.permissions();
        if permissions.mode() & 0o077 != 0 {
            permissions.set_mode(0o700);
            fs::set_permissions(directory, permissions)?;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(directory)
    }
}

/// Open a freshly created file with owner-only permissions on Unix.
fn open_private_new_file(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Open the cross-process sign-in lock file, creating it with owner-only
/// permissions on Unix.
fn open_client_binding_lock(path: &Path) -> io::Result<fs::File> {
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// The temporary path for one atomic write, unique within the process.
fn temporary_sign_in_path(parent: &Path, target: &Path) -> PathBuf {
    let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let name = target.file_name().map_or_else(
        || "sign-in".to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    parent.join(format!(".{name}.{}.{counter}.tmp", std::process::id()))
}

/// Write *bytes* to *path* atomically: a fresh `0600` temporary file in the
/// same directory, synced, then renamed over the target.
///
/// The temporary file is removed when any step fails, so an interrupted write
/// never leaves a partial sign-in behind.
fn write_private_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "OAuth sign-in path has no parent directory",
        )
    })?;
    for _ in 0..16 {
        let temporary = temporary_sign_in_path(parent, path);
        let file = match open_private_new_file(&temporary) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        };
        let written = write_all_and_sync(&file, bytes);
        drop(file);
        if let Err(error) = written {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
        if let Err(error) = fs::rename(&temporary, path) {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
        return Ok(());
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not create a temporary OAuth sign-in file",
    ))
}

/// Write every byte and sync the file, so a rename publishes a complete write.
fn write_all_and_sync(mut file: &fs::File, bytes: &[u8]) -> io::Result<()> {
    file.write_all(bytes)?;
    file.sync_all()
}

/// The process-wide sign-in locks, keyed by canonical lock-file path.
///
/// One mutex is leaked per distinct sign-in directory for the life of the
/// process, so a guard can be held across the whole critical section without a
/// self-referential `Arc`. The map is never pruned, so the leak is bounded by
/// the number of sign-in directories the process has seen.
fn client_binding_locks() -> &'static Mutex<HashMap<PathBuf, &'static Mutex<()>>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, &'static Mutex<()>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A held cross-process sign-in lock.
///
/// The process-wide mutex serializes handles in this process; the file lock
/// serializes concurrent processes. Both are held until the guard is dropped.
struct ClientBindingLock {
    _process: MutexGuard<'static, ()>,
    _file: fs::File,
}

impl ClientBindingLock {
    fn acquire(lock_path: &Path) -> io::Result<Self> {
        if let Some(parent) = lock_path.parent() {
            create_private_dir_all(parent)?;
        }
        if lock_path
            .symlink_metadata()
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing to lock a symlinked OAuth sign-in lock file",
            ));
        }
        let file = open_client_binding_lock(lock_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut permissions = file.metadata()?.permissions();
            if permissions.mode() & 0o077 != 0 {
                permissions.set_mode(0o600);
                file.set_permissions(permissions)?;
            }
        }
        let canonical = fs::canonicalize(lock_path).unwrap_or_else(|_| lock_path.to_path_buf());
        let process = {
            let mut locks = client_binding_locks()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *locks
                .entry(canonical)
                .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
        };
        let process_guard = process.lock().unwrap_or_else(PoisonError::into_inner);
        file.lock()?;
        Ok(Self {
            _process: process_guard,
            _file: file,
        })
    }
}

/// File-backed OAuth sign-in state for one MCP server name.
///
/// The sign-in and metadata files are keyed by server name, which survives a
/// URL edit. Both carry the normalized server URL that owns them so a name
/// moved to another URL cannot reuse the previous server's metadata. Every
/// save, removal, and adoption of tokens takes the cross-process
/// `.client-binding.lock` (a process-wide mutex plus an advisory file lock);
/// the settlement re-reads the token file under it so a peer that replaced the
/// sign-in during discovery is detected.
#[derive(Debug)]
pub struct OAuthSignInStore {
    tokens_path: PathBuf,
    client_info_path: PathBuf,
    metadata_path: PathBuf,
    client_binding_path: PathBuf,
    lock_path: PathBuf,
    resource: Option<String>,
    #[cfg(test)]
    writes: Mutex<Vec<SignInWrite>>,
    #[cfg(test)]
    failures: Mutex<WriteFailures>,
}

impl OAuthSignInStore {
    /// Build storage under `home/mcp-tokens` for a server name and optional URL.
    #[must_use]
    pub fn new(home: &Path, server_name: &str, server_url: Option<&str>) -> Self {
        let directory = home.join("mcp-tokens");
        let component = safe_storage_component(server_name);
        Self {
            tokens_path: directory.join(format!("{component}.json")),
            client_info_path: directory.join(format!("{component}.client.json")),
            metadata_path: directory.join(format!("{component}.meta.json")),
            client_binding_path: directory.join(format!("{component}.client-binding.json")),
            lock_path: directory.join(CLIENT_BINDING_LOCK_FILE),
            resource: server_resource_key(server_url),
            #[cfg(test)]
            writes: Mutex::new(Vec::new()),
            #[cfg(test)]
            failures: Mutex::new(WriteFailures::default()),
        }
    }

    /// Path of the saved sign-in record.
    #[must_use]
    pub fn tokens_path(&self) -> &Path {
        &self.tokens_path
    }

    /// Path of the saved client registration.
    #[must_use]
    pub fn client_info_path(&self) -> &Path {
        &self.client_info_path
    }

    /// Path of the cached authorization-server metadata.
    #[must_use]
    pub fn metadata_path(&self) -> &Path {
        &self.metadata_path
    }

    /// Path of the configured-client binding record.
    #[must_use]
    pub fn client_binding_path(&self) -> &Path {
        &self.client_binding_path
    }

    /// Normalized MCP server URL requested for this storage handle.
    #[must_use]
    pub fn requested_resource(&self) -> Option<&str> {
        self.resource.as_deref()
    }

    fn read_json(path: &Path) -> io::Result<Option<Value>> {
        if path
            .symlink_metadata()
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing to read a symlinked OAuth sign-in file",
            ));
        }
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(io::Error::other)
    }

    fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            create_private_dir_all(parent)?;
        }
        if path
            .symlink_metadata()
            .is_ok_and(|metadata| metadata.file_type().is_symlink())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "refusing to overwrite a symlinked OAuth sign-in file",
            ));
        }
        let bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
        write_private_atomic(path, &bytes)
    }

    #[cfg(test)]
    fn record_write(&self, write: SignInWrite) {
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(write);
    }

    #[cfg(test)]
    fn writes(&self) -> Vec<SignInWrite> {
        self.writes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    #[cfg(test)]
    fn fail_writes(&self, failures: WriteFailures) {
        *self.failures.lock().unwrap_or_else(PoisonError::into_inner) = failures;
    }

    #[cfg(test)]
    fn write_fails(&self, write: SignInWrite) -> bool {
        let failures = self.failures.lock().unwrap_or_else(PoisonError::into_inner);
        match write {
            SignInWrite::ClientInfo => failures.client_info,
            SignInWrite::Tokens => failures.tokens,
            SignInWrite::Metadata => failures.metadata,
        }
    }

    /// Take the cross-process sign-in lock and report whether the saved sign-in
    /// still matches *identity*.
    ///
    /// When another sign-in, refresh, or removal replaced the token file,
    /// nothing decided for *identity* applies to these files.
    pub fn holding(&self, identity: &OAuthGrantIdentity) -> io::Result<TokenFileGuard<'_>> {
        let lock = ClientBindingLock::acquire(&self.lock_path)?;
        let held = Self::read_json(&self.tokens_path)
            .ok()
            .flatten()
            .and_then(|value| OAuthGrantIdentity::from_json(&value))
            .is_some_and(|stored| stored == *identity);
        Ok(TokenFileGuard {
            store: self,
            held,
            _lock: lock,
        })
    }

    /// Backfill the issuer onto a pre-binding token file, only while the file
    /// still holds *identity*.
    ///
    /// A token file predating the issuer record adopts the currently
    /// discovered issuer once instead of forcing a re-login, so the next read
    /// is protected.
    pub fn stamp_issuer(&self, issuer: &str, identity: &OAuthGrantIdentity) -> io::Result<()> {
        self.stamp_issuer_renamed(issuer, identity, None)
    }

    /// Backfill the issuer onto a pre-binding token file, only while the file
    /// still holds *identity*.
    ///
    /// A stamp that is *renamed_from*, a server whose own document spells its
    /// issuer as *issuer*, is replaced too. A file that already says it is left
    /// alone: a write makes every process read the sign-in again.
    pub fn stamp_issuer_renamed(
        &self,
        issuer: &str,
        identity: &OAuthGrantIdentity,
        renamed_from: Option<&str>,
    ) -> io::Result<()> {
        let guard = self.holding(identity)?;
        if !guard.held() {
            return Ok(());
        }
        Self::stamp_issuer_renamed_locked(&guard, issuer, renamed_from)
    }

    fn stamp_issuer_locked(guard: &TokenFileGuard<'_>, issuer: &str) -> io::Result<()> {
        Self::stamp_issuer_renamed_locked(guard, issuer, None)
    }

    fn stamp_issuer_renamed_locked(
        guard: &TokenFileGuard<'_>,
        issuer: &str,
        renamed_from: Option<&str>,
    ) -> io::Result<()> {
        let Some(mut data) = guard.read_tokens()? else {
            return Ok(());
        };
        let Value::Object(map) = &mut data else {
            return Ok(());
        };
        let stamped = map
            .get("hermes_issuer")
            .and_then(Value::as_str)
            .map(|stamped| stamped.trim_end_matches('/'))
            .filter(|stamped| !stamped.is_empty())
            .map(str::to_owned);
        let wanted = issuer.trim_end_matches('/');
        if let Some(stamped) = stamped.as_deref()
            && stamped != wanted
            && renamed_from.is_none_or(|renamed| stamped != renamed.trim_end_matches('/'))
        {
            return Ok(());
        }
        if stamped.as_deref() == Some(wanted) {
            return Ok(());
        }
        map.insert("hermes_issuer".to_owned(), Value::String(issuer.to_owned()));
        guard.write_tokens(&data)
    }

    /// Drop the refresh token and its issuer record from disk, keeping the
    /// access token, only while the file still holds *identity*.
    ///
    /// The unexpired access token may still be used, but a refresh token must
    /// never go to a different issuer than the one that granted it.
    pub fn strip_refresh_token(&self, identity: &OAuthGrantIdentity) -> io::Result<()> {
        let guard = self.holding(identity)?;
        if !guard.held() {
            return Ok(());
        }
        Self::strip_refresh_token_locked(&guard)
    }

    fn strip_refresh_token_locked(guard: &TokenFileGuard<'_>) -> io::Result<()> {
        let Some(mut data) = guard.read_tokens()? else {
            return Ok(());
        };
        let Value::Object(map) = &mut data else {
            return Ok(());
        };
        if !map.get("refresh_token").is_some_and(value_is_truthy) {
            return Ok(());
        }
        map.remove("refresh_token");
        map.remove("hermes_issuer");
        guard.write_tokens(&data)
    }

    /// Persist a metadata document, stamping its owning server URL and the
    /// origin it was read from.
    ///
    /// `known=false` keeps a document whose server is unknown unrecorded.
    pub fn save_metadata(
        &self,
        metadata: &AuthorizationServerMetadata,
        server: Option<&str>,
        known: bool,
        served_from: Option<&str>,
    ) -> io::Result<()> {
        let _lock = ClientBindingLock::acquire(&self.lock_path)?;
        let saved = PersistedAuthorizationServerMetadata::from_metadata(
            metadata,
            server,
            known,
            served_from,
            self.resource.as_deref(),
        );
        Self::write_json(&self.metadata_path, &saved)
    }

    /// Load cached metadata, or `None` when it is absent, unreadable, belongs
    /// to another server URL, or does not show that its server served it.
    ///
    /// A declined document is kept in [`LoadedOAuthMetadata::declined`] so a
    /// refresh can re-discover it without losing the issuer it names.
    pub fn load_metadata(&self) -> io::Result<LoadedOAuthMetadata> {
        let Some(saved) = Self::read_json(&self.metadata_path)? else {
            return Ok(LoadedOAuthMetadata::default());
        };
        let Ok(saved) = serde_json::from_value::<PersistedAuthorizationServerMetadata>(saved)
        else {
            return Ok(LoadedOAuthMetadata::default());
        };
        let known = saved.metadata_server.is_some();
        let server = saved.metadata_server.clone().flatten();
        let served_from = saved.served_from.clone();
        let metadata = saved.clone().into_metadata();
        let token_doc = Self::read_json(&self.tokens_path)?;
        let token_resource = token_doc
            .as_ref()
            .and_then(|tokens| tokens.get("hermes_resource").and_then(Value::as_str));
        let effective = metadata_resource(saved.resource.as_deref(), token_resource);
        if !bound_to_server_url(effective.as_deref(), self.resource.as_deref()) {
            return Ok(LoadedOAuthMetadata::default());
        }
        if !saved_metadata_usable(&metadata, known, server.as_deref(), served_from.as_deref()) {
            return Ok(LoadedOAuthMetadata {
                metadata: None,
                known,
                server: server.clone(),
                served_from,
                declined: Some((metadata, server)),
            });
        }
        Ok(LoadedOAuthMetadata {
            metadata: Some(metadata),
            known,
            server,
            served_from,
            declined: None,
        })
    }

    /// Remove a declined metadata document, if one is saved.
    ///
    /// A successful refresh proves the sign-in still works, so a document the
    /// discovery declined is stale: the next start re-discovers instead of
    /// waiting out an outage that has already ended. Takes the cross-process
    /// sign-in lock so a concurrent discovery settlement is not raced.
    pub fn clear_declined_metadata(&self) -> io::Result<()> {
        let _lock = ClientBindingLock::acquire(&self.lock_path)?;
        let loaded = self.load_metadata()?;
        if loaded.declined.is_none() {
            return Ok(());
        }
        fs::remove_file(&self.metadata_path).or_else(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                Ok(())
            } else {
                Err(error)
            }
        })
    }

    /// The authorization server a configured `oauth.client_id` first signed in
    /// with, or `None`.
    ///
    /// Kept by `remove()`: a re-login must not hand the configured secret to a
    /// server it moved to.
    pub fn configured_client_issuer(&self, client_id: &str) -> io::Result<Option<String>> {
        self.configured_client_field(client_id, "issuer")
    }

    /// For an unbound configured client signed in before bindings existed: the
    /// issuer its tokens recorded, kept until the next discovery settles the
    /// binding from it.
    pub fn configured_client_evidence(&self, client_id: &str) -> io::Result<Option<String>> {
        if self.configured_client_issuer(client_id)?.is_some() {
            return Ok(None);
        }
        self.configured_client_field(client_id, "evidence")
    }

    fn configured_client_field(&self, client_id: &str, key: &str) -> io::Result<Option<String>> {
        let Some(data) = Self::read_json(&self.client_binding_path)? else {
            return Ok(None);
        };
        let Value::Object(map) = data else {
            return Ok(None);
        };
        if map.get("client_id").and_then(Value::as_str) != Some(client_id) {
            return Ok(None);
        }
        Ok(map
            .get(key)
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned))
    }

    /// Record *issuer* for the configured client unless one is already
    /// recorded for it.
    pub fn bind_configured_client(&self, client_id: &str, issuer: &str) -> io::Result<()> {
        let _lock = ClientBindingLock::acquire(&self.lock_path)?;
        if self.configured_client_issuer(client_id)?.is_some() {
            return Ok(());
        }
        let value = serde_json::json!({"client_id": client_id, "issuer": issuer});
        Self::write_json(&self.client_binding_path, &value)
    }

    /// Record the authorization server a configured client signed in with
    /// before bindings existed, so a wipe or rewrite does not lose it.
    ///
    /// The saved issuer is preferred. A device sign-in from before issuer
    /// stamping leaves metadata as the fallback, and that metadata is read
    /// without a URL filter because it is evidence of the old binding, not a
    /// document usable for a new sign-in.
    pub fn record_configured_client_evidence(&self) -> io::Result<()> {
        let _lock = ClientBindingLock::acquire(&self.lock_path)?;
        self.record_configured_client_evidence_locked()
    }

    fn record_configured_client_evidence_locked(&self) -> io::Result<()> {
        if self.client_binding_path.exists() || !self.tokens_path.exists() {
            return Ok(());
        }
        let Some(Value::Object(client)) = Self::read_json(&self.client_info_path)? else {
            return Ok(());
        };
        let Some(Value::Object(tokens)) = Self::read_json(&self.tokens_path)? else {
            return Ok(());
        };
        let Some(client_id) = client
            .get("client_id")
            .and_then(Value::as_str)
            .filter(|client_id| !client_id.is_empty())
        else {
            return Ok(());
        };
        let recorded = tokens
            .get("hermes_issuer")
            .and_then(Value::as_str)
            .filter(|issuer| !issuer.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                let metadata = Self::read_json(&self.metadata_path).ok().flatten()?;
                let saved =
                    serde_json::from_value::<PersistedAuthorizationServerMetadata>(metadata)
                        .ok()?;
                (!saved.issuer.is_empty()).then_some(saved.issuer)
            });
        if let Some(recorded) = recorded {
            let value = serde_json::json!({"client_id": client_id, "evidence": recorded});
            Self::write_json(&self.client_binding_path, &value)?;
        }
        Ok(())
    }

    /// Forget the configured-client binding (the server entry itself was
    /// removed).
    pub fn forget_configured_client(&self) -> io::Result<()> {
        if !self.client_binding_path.exists() {
            return Ok(());
        }
        let _lock = ClientBindingLock::acquire(&self.lock_path)?;
        fs::remove_file(&self.client_binding_path).or_else(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                Ok(())
            } else {
                Err(error)
            }
        })
    }

    /// Where a configured client signed in before bindings existed belongs,
    /// from the issuer its tokens recorded: *advertised* when the recorded
    /// issuer names it in a shape the sign-in flow accepts, else the recorded
    /// issuer itself. `None` without evidence.
    pub fn settle_configured_client_evidence(
        &self,
        client_id: &str,
        advertised: Option<&str>,
    ) -> io::Result<Option<String>> {
        let Some(recorded) = self.configured_client_evidence(client_id)? else {
            return Ok(None);
        };
        let advertised = advertised.filter(|advertised| issuer_names_server(&recorded, advertised));
        Ok(advertised.map_or_else(|| Some(recorded), |advertised| Some(advertised.to_owned())))
    }

    /// The authorization server the configured client belongs to when that is
    /// not *issuer*: its binding, else its pre-binding evidence settled against
    /// *issuer*. `None` when it may be used at *issuer*, or when nothing ties
    /// it to a server yet.
    pub fn configured_client_owner_elsewhere(
        &self,
        client_id: &str,
        issuer: &str,
    ) -> io::Result<Option<String>> {
        let owner = self.configured_client_issuer(client_id)?.map_or_else(
            || self.settle_configured_client_evidence(client_id, Some(issuer)),
            |owner| Ok(Some(owner)),
        )?;
        Ok(owner.filter(|owner| !issuers_match(owner, issuer)))
    }

    /// The server the grant belongs to when the metadata just discovered, for
    /// server *now*, is not that server's.
    ///
    /// `None` when it is, or when nothing says whose it is. The token file says
    /// it, else the declined document saved with the grant: the server recorded
    /// for it, else its issuer, in any spelling a sign-in accepts.
    #[must_use]
    pub fn owner_elsewhere(&self, state: &OAuthMetadataState, now: Option<&str>) -> Option<String> {
        let issuer = state.metadata.as_ref().and_then(|metadata| {
            let trimmed = metadata.issuer.trim_end_matches('/');
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        });
        let recorded = state
            .loaded_issuer
            .as_deref()
            .map(|issuer| issuer.trim_end_matches('/'))
            .filter(|issuer| !issuer.is_empty())
            .map(str::to_owned);
        if let Some(recorded) = recorded {
            let same = recorded == issuer.as_deref().unwrap_or_default()
                || recorded == now.unwrap_or_default().trim_end_matches('/');
            return (!same).then_some(recorded);
        }
        let (declined, server) = state.declined.clone()?;
        let same = if let Some(server) = server.as_deref() {
            now.is_some_and(|now| now.trim_end_matches('/') == server.trim_end_matches('/'))
        } else if let Some(now) = now {
            same_issuer(&declined.issuer, now) || metadata_names_server(&declined, now)
        } else {
            issuer.is_some_and(|issuer| declined.issuer.trim_end_matches('/') == issuer)
        };
        if same {
            None
        } else {
            server.or(Some(declined.issuer))
        }
    }

    /// Apply discovered metadata and issuer binding under the token-file lock.
    ///
    /// The token file is re-read under the lock: when another sign-in, refresh,
    /// or removal replaced the saved sign-in during discovery, nothing is
    /// applied and [`SettlementOutcome::ReplacedByPeer`] is returned. The
    /// client registration and tokens are written before the metadata file, so
    /// an interrupted save leaves files the next start judges consistently.
    pub fn settle_discovery(
        &self,
        identity: &OAuthGrantIdentity,
        found: Option<&DiscoveredMetadata>,
        state: &mut OAuthMetadataState,
    ) -> Result<SettlementOutcome, SettlementError> {
        let guard = self
            .holding(identity)
            .map_err(|_| SettlementError::LockFailed)?;
        if !guard.held() {
            return Ok(SettlementOutcome::ReplacedByPeer);
        }
        let Some(found) = found else {
            return Ok(SettlementOutcome::NothingFound);
        };
        let result = self.settle_discovery_locked(&guard, identity, found, state);
        if result.is_err() {
            state.metadata = None;
            state.auth_server_url = None;
            state.served_from = None;
        }
        result
    }

    fn settle_discovery_locked(
        &self,
        guard: &TokenFileGuard<'_>,
        identity: &OAuthGrantIdentity,
        found: &DiscoveredMetadata,
        state: &mut OAuthMetadataState,
    ) -> Result<SettlementOutcome, SettlementError> {
        state.metadata = Some(found.metadata.clone());
        state.auth_server_url.clone_from(&found.auth_server_url);
        state.served_from.clone_from(&found.served_from);
        let (known, server) = metadata_label(state);
        let owner = self.owner_elsewhere(state, server.as_deref());
        // A client registered here as well gets the issuer stamped so a new
        // sign-in elsewhere registers its own client.
        let client_info = Self::read_json(&self.client_info_path)
            .map_err(|_| SettlementError::ClientWriteFailed)?;
        if let Some(owner) = owner.as_deref()
            && let Some(Value::Object(mut info)) = client_info
            && info.get("issuer").is_none()
            && info.get("client_id").and_then(Value::as_str)
                != state.configured_client_id.as_deref()
        {
            info.insert("issuer".to_owned(), Value::String(owner.to_owned()));
            guard
                .write_client_info(&Value::Object(info))
                .map_err(|_| SettlementError::ClientWriteFailed)?;
        }
        let mut current_refresh = identity.refresh_token().map(str::to_owned);
        // Its own document may name the advertised server in another tolerated
        // spelling: a stamp carrying that spelling is replaced too.
        if let (Some(server), None) = (server.as_deref(), owner.as_deref())
            && let Some(current) = state
                .metadata
                .as_ref()
                .map(|metadata| metadata.issuer.trim_end_matches('/').to_owned())
                .filter(|issuer| !issuer.is_empty())
        {
            Self::stamp_issuer_renamed_locked(guard, &current, Some(server))
                .map_err(|_| SettlementError::TokenWriteFailed)?;
        }
        Self::enforce_refresh_token_issuer_locked(
            guard,
            state,
            owner.as_deref(),
            &mut current_refresh,
        )?;
        self.drop_refresh_elsewhere_locked(guard, state, &mut current_refresh)?;
        // A token write that fails is only logged; re-check the file still matches
        // the grant as it stands in memory after any issuer enforcement.
        let settled = guard
            .read_tokens()
            .ok()
            .flatten()
            .and_then(|value| OAuthGrantIdentity::from_json(&value))
            .is_some_and(|stored| {
                stored.access_token == identity.access_token()
                    && stored.refresh_token == current_refresh
            });
        if !settled {
            return Err(SettlementError::ReplacedByPeer);
        }
        let metadata = state
            .metadata
            .as_ref()
            .ok_or(SettlementError::ReplacedByPeer)?;
        let saved = PersistedAuthorizationServerMetadata::from_metadata(
            metadata,
            server.as_deref(),
            known,
            state.served_from.as_deref(),
            self.resource.as_deref(),
        );
        // The grant is settled: a metadata write that fails is only logged, and
        // only the next start has to look again.
        match guard.write_metadata(&saved) {
            Ok(()) => Ok(SettlementOutcome::Settled),
            Err(_) => Ok(SettlementOutcome::SettledMetadataUnsaved),
        }
    }

    fn enforce_refresh_token_issuer_locked(
        guard: &TokenFileGuard<'_>,
        state: &mut OAuthMetadataState,
        owner_elsewhere: Option<&str>,
        current_refresh: &mut Option<String>,
    ) -> Result<(), SettlementError> {
        let Some(current) = state
            .metadata
            .as_ref()
            .map(|metadata| metadata.issuer.trim_end_matches('/').to_owned())
            .filter(|issuer| !issuer.is_empty())
        else {
            return Ok(());
        };
        let stored = state
            .loaded_issuer
            .as_deref()
            .map(|issuer| issuer.trim_end_matches('/'))
            .filter(|issuer| !issuer.is_empty())
            .map(str::to_owned)
            .or_else(|| owner_elsewhere.map(str::to_owned));
        let Some(stored) = stored else {
            // A pre-binding token file adopts the currently discovered issuer once.
            Self::stamp_issuer_locked(guard, &current)
                .map_err(|_| SettlementError::TokenWriteFailed)?;
            state.loaded_issuer = Some(current);
            return Ok(());
        };
        if owner_elsewhere.is_some() || stored != current {
            // The refresh token must never go to a different issuer than the one that granted it.
            Self::strip_refresh_token_locked(guard)
                .map_err(|_| SettlementError::TokenWriteFailed)?;
            state.loaded_issuer = None;
            *current_refresh = None;
        }
        Ok(())
    }

    fn drop_refresh_elsewhere_locked(
        &self,
        guard: &TokenFileGuard<'_>,
        state: &mut OAuthMetadataState,
        current_refresh: &mut Option<String>,
    ) -> Result<(), SettlementError> {
        let Some(client_id) = state.configured_client_id.as_deref() else {
            return Ok(());
        };
        let Some(target) = state
            .metadata
            .as_ref()
            .map(|metadata| metadata.issuer.clone())
        else {
            return Ok(());
        };
        let (known, server) = metadata_label(state);
        if !configured_secret_belongs_at(self, client_id, &target, known, server.as_deref()) {
            // The tokens and the client record on disk come from separate writes, so a
            // build between a registration elsewhere and that server's token write pairs
            // the configured record with tokens it never minted. The provider signs in
            // again instead, where the sign-in checks hold.
            Self::strip_refresh_token_locked(guard)
                .map_err(|_| SettlementError::TokenWriteFailed)?;
            state.loaded_issuer = None;
            *current_refresh = None;
        }
        Ok(())
    }
}

/// The metadata a storage handle last read, with its binding labels and the
/// document it declined.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LoadedOAuthMetadata {
    /// The usable document, when one was saved and usable.
    pub metadata: Option<AuthorizationServerMetadata>,
    /// Whether the document records whether a server selected it.
    pub known: bool,
    /// The protected-resource metadata server recorded with the document.
    pub server: Option<String>,
    /// The origin the document was read from.
    pub served_from: Option<String>,
    /// The document declined at load time, with the server recorded for it.
    #[allow(clippy::type_complexity)]
    pub declined: Option<(AuthorizationServerMetadata, Option<String>)>,
}

/// Metadata discovered for a refresh: the document, the advertised server, and
/// the URL it was read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredMetadata {
    /// The discovered document.
    pub metadata: AuthorizationServerMetadata,
    /// The advertised authorization server, when known.
    pub auth_server_url: Option<String>,
    /// The URL the document was read from.
    pub served_from: Option<String>,
}

/// The live authorization-server metadata state of one MCP OAuth provider.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OAuthMetadataState {
    /// The live metadata document, when installed.
    pub metadata: Option<AuthorizationServerMetadata>,
    /// The advertised authorization server, when known.
    pub auth_server_url: Option<String>,
    /// The URL the live document was read from.
    pub served_from: Option<String>,
    /// The saved document declined at load time, with the server recorded for it.
    #[allow(clippy::type_complexity)]
    pub declined: Option<(AuthorizationServerMetadata, Option<String>)>,
    /// The issuer stamped on the saved sign-in, when the token file records one.
    pub loaded_issuer: Option<String>,
    /// The configured client id, when one is configured.
    pub configured_client_id: Option<String>,
    /// Why owed metadata cannot be had, when its server did answer.
    pub unpublished: Option<String>,
}

impl OAuthMetadataState {
    /// Build the live state from a loaded metadata document, the token file's
    /// issuer record, and the configured client id.
    #[must_use]
    pub fn from_loaded(
        loaded: &LoadedOAuthMetadata,
        loaded_issuer: Option<&str>,
        configured_client_id: Option<&str>,
    ) -> Self {
        Self {
            metadata: loaded.metadata.clone(),
            declined: loaded.declined.clone(),
            loaded_issuer: loaded_issuer.map(str::to_owned),
            configured_client_id: configured_client_id.map(str::to_owned),
            ..Self::default()
        }
    }

    /// Whether the saved metadata was declined and nothing has replaced it yet.
    ///
    /// The grant then stays as it is, in memory and on disk, and a refresh
    /// discovers the metadata before it builds a request.
    #[must_use]
    pub fn metadata_owed(&self) -> bool {
        self.declined.is_some() && self.metadata.is_none()
    }

    /// The error for a refresh that waits for metadata nobody serves; `None` when none waits.
    ///
    /// A temporary outage keeps the stored sign-in: a new sign-in would not
    /// help, so the caller reports a retryable failure instead of a sign-out.
    /// When the owed metadata's own server answered without a usable document,
    /// the advice names the exact server the saved sign-in belongs to.
    #[must_use]
    pub fn metadata_outage(
        &self,
        server_name: &str,
        profile_selector: &str,
        can_refresh: bool,
    ) -> Option<McpOAuthError> {
        if !self.metadata_owed() || !can_refresh {
            return None;
        }
        let mut message = format!(
            "MCP OAuth '{server_name}': the authorization server's metadata is temporarily unavailable; the stored sign-in is kept and tried again. If this persists, run: hermes {profile_selector}mcp login {server_name}"
        );
        if let Some(advice) = &self.unpublished
            && !advice.is_empty()
        {
            message.push_str(": ");
            message.push_str(advice);
        }
        if let Some(declined) = &self.declined {
            let flow = declined_login_flow_for(&declined.0);
            if !flow.is_empty() {
                message.push_str(&flow);
            }
        }
        Some(McpOAuthError::Preflight(message))
    }
}

/// The outcome of one discovery settlement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SettlementOutcome {
    /// Another process replaced the sign-in during discovery; nothing was applied.
    ReplacedByPeer,
    /// Discovery found nothing; nothing was applied.
    NothingFound,
    /// The grant was settled and the metadata saved.
    Settled,
    /// The grant was settled but the metadata could not be saved.
    SettledMetadataUnsaved,
}

/// Why a discovery settlement could not be applied.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SettlementError {
    /// Another process replaced the sign-in during discovery; use what is on disk.
    #[error("the sign-in was replaced during discovery")]
    ReplacedByPeer,
    /// The client registration could not be written.
    #[error("the client registration could not be written")]
    ClientWriteFailed,
    /// The token file could not be written.
    #[error("the token file could not be updated")]
    TokenWriteFailed,
    /// The cross-process sign-in lock could not be acquired.
    #[error("the sign-in lock could not be acquired")]
    LockFailed,
}

/// The label of the live metadata document: (recorded at all, the PRM-advertised
/// server or `None` without PRM).
fn metadata_label(state: &OAuthMetadataState) -> (bool, Option<String>) {
    match &state.metadata {
        None => (false, None),
        Some(_) => (true, state.auth_server_url.clone()),
    }
}

/// Whether the configured client may authenticate at the authorization server
/// whose metadata names *issuer*: the server it is bound to, else the one its
/// pre-binding evidence names, else any (nothing ties it to a server yet).
///
/// *known* and *server* say which server the metadata was fetched for: (True,
/// the PRM-advertised server), (True, None) without PRM, (False, None) when
/// that is unknown. A labelled document must come from the bound server itself:
/// path-scoped servers on one host may all name that host as their issuer, so
/// the issuer alone cannot tell them apart. An unknown one must name the bound
/// server exactly; the shapes that need the server to resolve (origin-issued,
/// the Entra template, a path issuer without PRM) fail closed.
fn configured_secret_belongs_at(
    store: &OAuthSignInStore,
    client_id: &str,
    issuer: &str,
    known: bool,
    server: Option<&str>,
) -> bool {
    let bound = store.configured_client_issuer(client_id).ok().flatten();
    if let (Some(bound), Some(server)) = (bound.as_deref(), server) {
        return same_issuer(server, bound);
    }
    if let Some(bound) = bound.as_deref() {
        return same_issuer(issuer, bound) || (known && issuer_names_server(issuer, bound));
    }
    let evidence = store.configured_client_evidence(client_id).ok().flatten();
    evidence.as_deref().is_none_or(|evidence| {
        same_issuer(evidence, issuer) || issuer_names_server(evidence, issuer)
    })
}

/// The bounded per-phase timeout for one sign-in or metadata request.
///
/// A sign-in or metadata server that accepts the connection and then says
/// nothing must not hold the flow, and every call behind its lock, without
/// limit. This is the MCP SDK's own default for one request phase.
#[must_use]
pub fn oauth_request_timeout() -> Duration {
    Duration::from_secs_f64(OAUTH_REQUEST_TIMEOUT_SECONDS)
}

/// Build the HTTP client every live OAuth metadata discovery and token refresh
/// request uses, bounded by [`oauth_request_timeout`].
///
/// A sign-in server that accepts the connection and then says nothing is
/// dropped after the bound, so it can never hold the MCP flow forever.
/// Redirects are refused, so a metadata URL is never followed to another
/// origin.
#[must_use]
pub fn oauth_http_client() -> Option<reqwest::Client> {
    hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(oauth_request_timeout())
        .no_proxy()
        .build()
        .ok()
}

/// Fetch one OAuth metadata document over HTTP, bounded by
/// [`oauth_request_timeout`], without a server's configured headers.
///
/// The URL is validated and its host resolved off the async runtime by the
/// SSRF policy, and the request is pinned to those addresses with redirects
/// refused, so a metadata URL can never reach another origin or a private
/// address. The body is read up to [`MAX_OAUTH_METADATA_BYTES`] and refused
/// beyond it, never parsed unbounded.
///
/// A transport failure is reported as [`MetadataFetch::NetworkError`], which
/// the discovery keeps a preflight rather than a sign-out.
#[must_use]
pub async fn fetch_metadata_document(url: &str) -> MetadataFetch {
    fetch_metadata_document_with_headers(url, None, None).await
}

/// Fetch one OAuth metadata document, with an MCP server's configured headers.
///
/// `configured` are the server's resolved `headers` and `server_url` its own
/// URL: they join the request only when it is bound for that server's own
/// origin, and [`stamp_default_user_agent`] fills a `User-Agent` in otherwise.
/// The URL validation, SSRF pinning, and response bounds are this function's
/// own. A transport failure is reported as [`MetadataFetch::NetworkError`],
/// which the discovery keeps a preflight rather than a sign-out.
#[must_use]
pub async fn fetch_metadata_document_with_headers(
    url: &str,
    configured: Option<&BTreeMap<String, String>>,
    server_url: Option<&str>,
) -> MetadataFetch {
    let Ok(parsed) = Url::parse(url) else {
        return MetadataFetch::NetworkError;
    };
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
        return MetadataFetch::NetworkError;
    }
    let url = parsed.as_str().to_owned();
    let resolution = tokio::task::spawn_blocking(move || {
        SsrfPolicy::resolve_and_validate_url_with_timeout(&url, false, oauth_request_timeout())
    })
    .await;
    let Ok(Ok((resolved, addrs))) = resolution else {
        return MetadataFetch::NetworkError;
    };
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .timeout(oauth_request_timeout());
    if let Some(domain) = resolved.domain() {
        builder = builder.resolve_to_addrs(domain, &addrs);
    }
    let Ok(client) = builder.build() else {
        return MetadataFetch::NetworkError;
    };
    let mut request_headers = reqwest::header::HeaderMap::new();
    stamp_default_user_agent(&mut request_headers);
    if let (Some(configured), Some(server_url)) = (configured, server_url) {
        stamp_configured_headers(
            &mut request_headers,
            configured,
            server_url,
            resolved.as_str(),
        );
    }
    let Ok(response) = client
        .get(resolved.as_str())
        .headers(request_headers)
        .send()
        .await
    else {
        return MetadataFetch::NetworkError;
    };
    let status = response.status().as_u16();
    let final_url = response.url().as_str().to_owned();
    let mut response = response;
    let mut body = Vec::new();
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if body.len().saturating_add(chunk.len()) > MAX_OAUTH_METADATA_BYTES {
                    return MetadataFetch::NetworkError;
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => return MetadataFetch::NetworkError,
        }
    }
    let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
    MetadataFetch::Response {
        url: final_url,
        status,
        body,
    }
}

/// Headers the SDK owns on an OAuth request, or that belong to the MCP session:
/// a configured value never replaces them.
const OAUTH_RESERVED_FORWARD_HEADERS: &[&str] = &[
    "accept",
    "authorization",
    "content-type",
    "content-length",
    "host",
    "mcp-session-id",
    "mcp-protocol-version",
];

/// `Hermes-Agent/<version>` for SDK-built OAuth requests that would otherwise
/// carry no `User-Agent` at all; versioned so an operator debugging a WAF block
/// can tell which client they are looking at.
#[must_use]
pub fn default_auth_request_user_agent() -> String {
    format!("Hermes-Agent/{}", env!("CARGO_PKG_VERSION"))
}

/// Give an SDK-built OAuth request (discovery, registration, token) a
/// `User-Agent` when it has none.
///
/// SDK-built requests leave without any `User-Agent`, and WAF-fronted
/// authorization servers answer 403 to header-less requests while curl gets
/// 200: the metadata document then reads as missing and the sign-in dies on a
/// guessed registration endpoint. Only an absent header is filled, so a
/// configured `oauth.user_agent` still wins.
pub fn stamp_default_user_agent(headers: &mut reqwest::header::HeaderMap) {
    if headers.contains_key(reqwest::header::USER_AGENT) {
        return;
    }
    if let Ok(value) = reqwest::header::HeaderValue::from_str(&default_auth_request_user_agent()) {
        headers.insert(reqwest::header::USER_AGENT, value);
    }
}

/// Add a server's configured `headers` to an OAuth request bound for the MCP
/// server's own origin.
///
/// An auth proxy in front of the MCP host (a Cloudflare Access service token,
/// an API-gateway key) turns away every request without its headers, and the
/// SDK-built discovery, registration, and token requests never carry the
/// client's default headers, so login dies on the proxy's 302. Same origin
/// only, compared strictly by scheme, host, and effective port
/// ([`HttpOrigin`]): the headers already go there on every MCP request, while
/// an authorization server elsewhere must never receive them. A header the
/// request lacks is inserted, and a header the request already has wins,
/// unless it is just [`default_auth_request_user_agent`]: a configured
/// `User-Agent` replaces the default, and a reserved header
/// (`OAUTH_RESERVED_FORWARD_HEADERS`) is never forwarded at all.
pub fn stamp_configured_headers(
    headers: &mut reqwest::header::HeaderMap,
    configured: &BTreeMap<String, String>,
    server_url: &str,
    request_url: &str,
) {
    if configured.is_empty() {
        return;
    }
    let (Some(server_origin), Some(request_origin)) = (
        HttpOrigin::parse(server_url),
        HttpOrigin::parse(request_url),
    ) else {
        return;
    };
    if server_origin != request_origin {
        return;
    }
    let default_agent = default_auth_request_user_agent();
    for (name, value) in configured {
        if OAUTH_RESERVED_FORWARD_HEADERS.contains(&name.to_ascii_lowercase().as_str()) {
            continue;
        }
        let Ok(header_name) = reqwest::header::HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        let Ok(header_value) = reqwest::header::HeaderValue::from_str(value) else {
            continue;
        };
        // A header the request lacks is inserted, so an auth proxy's
        // `X-Proxy-Token` reaches the request that would otherwise be turned
        // away. Only the SDK's own default `User-Agent` is replaced, and any
        // other header the request already carries belongs to whoever built
        // it.
        let absent = headers.get(&header_name).is_none();
        let replaceable_default_agent = header_name == reqwest::header::USER_AGENT
            && headers
                .get(&header_name)
                .is_some_and(|present| present.as_bytes() == default_agent.as_bytes());
        if absent || replaceable_default_agent {
            headers.insert(header_name, header_value);
        }
    }
}

/// Whether two names of a server, as the SDK's models spell them, name the
/// same server.
///
/// Scheme and host are compared case-insensitively, default ports are
/// omitted, and trailing slashes are ignored, so `https://auth.example.com:443`
/// and `https://auth.example.com/` name the same server. The SDK's
/// [`issuers_match`] allows that for a root only; device login and a saved
/// sign-in accept it after a path too.
#[must_use]
pub fn same_issuer(left: &str, right: &str) -> bool {
    issuer_comparison_key(left) == issuer_comparison_key(right)
}

/// The spelling two issuer names compare by.
///
/// Scheme and host are lowercased, default ports are omitted, and trailing
/// slashes are removed. A name that is not an HTTP URL compares as written,
/// minus a trailing slash, so a malformed record still matches its own
/// spelling.
fn issuer_comparison_key(raw: &str) -> String {
    let trimmed = raw.trim_end_matches('/');
    let Ok(parsed) = Url::parse(trimmed) else {
        return trimmed.to_owned();
    };
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host().is_none() {
        return trimmed.to_owned();
    }
    let mut key = String::new();
    key.push_str(parsed.scheme());
    key.push_str("://");
    if !parsed.username().is_empty() || parsed.password().is_some() {
        key.push_str(parsed.username());
        if let Some(password) = parsed.password() {
            key.push(':');
            key.push_str(password);
        }
        key.push('@');
    }
    match parsed.host() {
        Some(Host::Ipv6(address)) => {
            key.push('[');
            key.push_str(&address.to_string());
            key.push(']');
        }
        Some(Host::Ipv4(address)) => key.push_str(&address.to_string()),
        Some(Host::Domain(domain)) => key.push_str(domain),
        None => return trimmed.to_owned(),
    }
    let default_port = if parsed.scheme() == "http" { 80 } else { 443 };
    if let Some(port) = parsed.port().filter(|port| *port != default_port) {
        key.push(':');
        key.push_str(&port.to_string());
    }
    key.push_str(parsed.path().trim_end_matches('/'));
    if let Some(query) = parsed.query() {
        key.push('?');
        key.push_str(query);
    }
    if let Some(fragment) = parsed.fragment() {
        key.push('#');
        key.push_str(fragment);
    }
    key
}

/// The issuer that a metadata document names, also when nothing else in it is
/// usable, spelled as the SDK's model does (host in lower case, no default
/// port), so it compares with a saved one.
///
/// A document that is not a JSON object, names no issuer, or was not served
/// with status 200 names no server. A value that is not an HTTP URL is returned
/// as written: no URL, so no server's name either.
#[must_use]
pub fn issuer_named_in(document: &Value, status: u16) -> String {
    if status != 200 {
        return String::new();
    }
    let named = document
        .as_object()
        .and_then(|map| map.get("issuer"))
        .and_then(Value::as_str)
        .filter(|named| !named.is_empty())
        .map_or_default(str::to_owned);
    if named.is_empty() {
        return String::new();
    }
    match Url::parse(&named) {
        Ok(parsed) if matches!(parsed.scheme(), "http" | "https") => {
            parsed.as_str().trim_end_matches('/').to_owned()
        }
        _ => named,
    }
}

/// The document when a refresh can use it: a non-empty token endpoint, which a
/// refresh needs, while the endpoints only a new sign-in opens may be missing,
/// unlike in the SDK's model. `None` for anything else.
pub fn refresh_metadata(document: &Value) -> Option<AuthorizationServerMetadata> {
    let metadata = AuthorizationServerMetadata::from_document(document).ok()?;
    let token_endpoint = metadata.token_endpoint.as_deref()?;
    if token_endpoint.is_empty() {
        return None;
    }
    Some(metadata)
}

/// Parse one metadata document a refresh can use, requiring a non-empty token
/// endpoint and the named issuer when *auth_server_url* is given, but not a
/// device authorization endpoint.
pub fn refresh_metadata_from_document(
    document: &Value,
    auth_server_url: Option<&str>,
    response_url: &str,
    status: u16,
) -> Result<AuthorizationServerMetadata, DeviceMetadataError> {
    if !(200..=299).contains(&status) {
        return Err(DeviceMetadataError::HttpStatus(status));
    }
    let Value::Object(_map) = document else {
        return Err(DeviceMetadataError::InvalidFields);
    };
    let metadata = AuthorizationServerMetadata::from_document(document)
        .map_err(|_| DeviceMetadataError::InvalidFields)?;
    if metadata.token_endpoint.as_deref().is_none_or(str::is_empty) {
        return Err(DeviceMetadataError::InvalidFields);
    }
    let expected = auth_server_url
        .map(|url| url.trim_end_matches('/'))
        .filter(|expected| !expected.is_empty());
    if let Some(expected) = expected
        && !metadata_issued_by_origin(&metadata, auth_server_url, response_url, status)
        && metadata.issuer.trim_end_matches('/') != expected
        && !entra_issuer_template_matches(&metadata, auth_server_url)
    {
        return Err(DeviceMetadataError::IssuerMismatch(format!(
            "Authorization server metadata issuer mismatch: {} != {expected}",
            metadata.issuer
        )));
    }
    Ok(metadata)
}

/// Require the document to advertise the device login a new sign-in opens.
///
/// A server that answered without one publishes nothing a new sign-in can use,
/// so the error names the servers that were asked and keeps the stored
/// sign-in.
pub fn require_device_login(
    metadata: &AuthorizationServerMetadata,
    asked: &[String],
) -> Result<(), McpOAuthError> {
    if metadata
        .device_authorization_endpoint
        .as_deref()
        .is_none_or(str::is_empty)
    {
        return Err(McpOAuthError::ServerPublishesNothing {
            message:
                "Server does not advertise device authorization; use --flow browser if supported"
                    .to_owned(),
            servers: asked.to_vec(),
        });
    }
    if let Some(grants) = &metadata.grant_types_supported
        && !grants.iter().any(|grant| grant == DEVICE_GRANT)
    {
        return Err(McpOAuthError::ServerPublishesNothing {
            message: "Server does not advertise the device_code grant".to_owned(),
            servers: asked.to_vec(),
        });
    }
    Ok(())
}

/// Whether a metadata response shows what the server publishes, rather than a
/// redirect, a refusal, an overload, or a "try later" status.
///
/// A server that answered without a definite status did not publish metadata
/// Hermes can use, so a saved sign-in is kept rather than judged.
#[must_use]
pub fn metadata_answer_is_definite(status: u16) -> bool {
    !(300..400).contains(&status) && !matches!(status, 403 | 408 | 429) && status < 500
}

/// The option for `hermes mcp login` that can replace a declined document: only
/// device login saves a device endpoint, and the browser flow may not accept
/// such a server.
fn declined_login_flow_for(metadata: &AuthorizationServerMetadata) -> String {
    if metadata
        .device_authorization_endpoint
        .as_deref()
        .is_some_and(|endpoint| !endpoint.is_empty())
    {
        " --flow device".to_owned()
    } else {
        String::new()
    }
}

impl McpOAuthError {
    /// What this means for a stored sign-in at *own*, the names of its server.
    ///
    /// `None` for every error that is not a sign-in server publishing nothing,
    /// and when *own* names no server to give advice about.
    pub fn sign_in_advice(&self, own: &[String]) -> Option<String> {
        let McpOAuthError::ServerPublishesNothing { servers, .. } = self else {
            return None;
        };
        let own_names: BTreeSet<&str> = own.iter().map(|url| url.trim_end_matches('/')).collect();
        let first = own_names.first().copied()?;
        let asked: BTreeSet<&str> = servers
            .iter()
            .map(|url| url.trim_end_matches('/'))
            .collect();
        if !asked.is_empty() && own_names.intersection(&asked).next().is_some() {
            return Some(format!(
                "The sign-in server {first} does not publish its details in a form Hermes can use. The stored sign-in is kept and not refreshed; the server's operator has to publish them."
            ));
        }
        if servers.is_empty() {
            return Some(format!(
                "The stored sign-in is kept, and the next use tries to refresh it with the details that {first} publishes."
            ));
        }
        let joined = servers.join(" or ");
        Some(format!(
            "The stored sign-in is kept; Hermes refreshes it once the details of {first} are confirmed. A new sign-in has to wait until {joined} publishes its details."
        ))
    }
}

impl OAuthSignInStore {
    /// The issuer the saved token file records, when it records one.
    fn loaded_issuer(&self) -> Option<String> {
        Self::read_json(&self.tokens_path)
            .ok()
            .flatten()
            .and_then(|tokens| {
                tokens
                    .get("hermes_issuer")
                    .and_then(Value::as_str)
                    .filter(|issuer| !issuer.is_empty())
                    .map(str::to_owned)
            })
    }

    /// The names of the server that the sign-in with the declined document
    /// belongs to: the document's, unless the token file names another one.
    #[must_use]
    pub fn sign_in_servers(&self) -> Vec<String> {
        let Ok(loaded) = self.load_metadata() else {
            return Vec::new();
        };
        let Some((declined, server)) = loaded.declined else {
            return Vec::new();
        };
        let names: Vec<String> = [server, Some(declined.issuer)]
            .into_iter()
            .flatten()
            .filter(|url| !url.is_empty())
            .collect();
        let Some(recorded) = self.loaded_issuer() else {
            return names;
        };
        if names.iter().any(|url| same_issuer(url, &recorded)) {
            return names;
        }
        vec![recorded]
    }

    /// The option for `hermes mcp login` that can replace the declined
    /// document: only device login saves a device endpoint, and the browser
    /// flow may not accept such a server.
    #[must_use]
    pub fn declined_login_flow(&self) -> String {
        let Ok(loaded) = self.load_metadata() else {
            return String::new();
        };
        let Some((declined, _server)) = loaded.declined else {
            return String::new();
        };
        declined_login_flow_for(&declined)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::*;

    #[test]
    fn configured_headers_reach_only_the_servers_own_origin() {
        let mut headers = reqwest::header::HeaderMap::new();
        stamp_default_user_agent(&mut headers);
        assert_eq!(
            headers
                .get(reqwest::header::USER_AGENT)
                .and_then(|value| value.to_str().ok()),
            Some(default_auth_request_user_agent().as_str())
        );
        // Stamping twice never stacks a second default.
        stamp_default_user_agent(&mut headers);
        assert_eq!(headers.len(), 1);

        let configured = BTreeMap::from([
            ("X-Proxy-Token".to_owned(), "proxy-value".to_owned()),
            ("User-Agent".to_owned(), "team-agent/2".to_owned()),
            ("Authorization".to_owned(), "Bearer leaked".to_owned()),
            ("Mcp-Session-Id".to_owned(), "stolen".to_owned()),
        ]);
        let server = "https://mcp.example.invalid";
        // Own origin: configured headers join, the default User-Agent is replaced,
        // and reserved headers are never forwarded.
        stamp_configured_headers(
            &mut headers,
            &configured,
            server,
            "https://mcp.example.invalid/mcp",
        );
        assert_eq!(
            headers
                .get("x-proxy-token")
                .and_then(|value| value.to_str().ok()),
            Some("proxy-value")
        );
        assert_eq!(
            headers
                .get(reqwest::header::USER_AGENT)
                .and_then(|value| value.to_str().ok()),
            Some("team-agent/2")
        );
        assert!(!headers.contains_key(reqwest::header::AUTHORIZATION));
        assert!(!headers.contains_key("mcp-session-id"));

        // A third-party IdP origin never receives the server's headers.
        let mut idp_headers = reqwest::header::HeaderMap::new();
        stamp_default_user_agent(&mut idp_headers);
        stamp_configured_headers(
            &mut idp_headers,
            &configured,
            server,
            "https://login.example.invalid/oauth/token",
        );
        assert!(idp_headers.get("x-proxy-token").is_none());
        assert_eq!(
            idp_headers
                .get(reqwest::header::USER_AGENT)
                .and_then(|value| value.to_str().ok()),
            Some(default_auth_request_user_agent().as_str())
        );
        // A different port or scheme is another origin, strictly compared.
        let mut port_headers = reqwest::header::HeaderMap::new();
        stamp_configured_headers(
            &mut port_headers,
            &configured,
            server,
            "https://mcp.example.invalid:8443/mcp",
        );
        assert!(port_headers.get("x-proxy-token").is_none());
        let mut scheme_headers = reqwest::header::HeaderMap::new();
        stamp_configured_headers(
            &mut scheme_headers,
            &configured,
            server,
            "http://mcp.example.invalid/mcp",
        );
        assert!(scheme_headers.get("x-proxy-token").is_none());
        // An existing non-default header wins over the configured one, and so
        // does an existing header that merely repeats the default agent's
        // value: only the `User-Agent` itself is replaced by configuration.
        let mut kept = reqwest::header::HeaderMap::new();
        kept.insert(
            "x-proxy-token",
            reqwest::header::HeaderValue::from_static("mine"),
        );
        stamp_configured_headers(&mut kept, &configured, server, server);
        assert_eq!(
            kept.get("x-proxy-token")
                .and_then(|value| value.to_str().ok()),
            Some("mine")
        );
        let mut echoed = reqwest::header::HeaderMap::new();
        echoed.insert(
            "x-proxy-token",
            reqwest::header::HeaderValue::from_str(&default_auth_request_user_agent()).unwrap(),
        );
        stamp_configured_headers(&mut echoed, &configured, server, server);
        assert_eq!(
            echoed
                .get("x-proxy-token")
                .and_then(|value| value.to_str().ok()),
            Some(default_auth_request_user_agent().as_str())
        );
        // Empty configured headers change nothing.
        let mut untouched = reqwest::header::HeaderMap::new();
        stamp_configured_headers(&mut untouched, &BTreeMap::new(), server, server);
        assert!(untouched.is_empty());
    }

    #[test]
    fn the_mcp_hosts_metadata_stands_in_only_when_it_names_the_server() {
        // The host's own well-known URL, distinct from a named server's URLs.
        let own = mcp_host_metadata_url(
            Some("https://auth.example.invalid"),
            "https://mcp.example.invalid/mcp",
        );
        assert_eq!(
            own.as_deref(),
            Some("https://mcp.example.invalid/.well-known/oauth-authorization-server")
        );
        // A root server's own URL is already the host's: no separate copy exists.
        assert_eq!(
            mcp_host_metadata_url(
                Some("https://mcp.example.invalid"),
                "https://mcp.example.invalid/mcp"
            ),
            None
        );
        assert_eq!(
            mcp_host_metadata_url(None, "https://mcp.example.invalid/mcp"),
            None
        );

        let document = json!({
            "issuer": "https://auth.example.invalid",
            "token_endpoint": "https://auth.example.invalid/token",
            "device_authorization_endpoint": "https://auth.example.invalid/device",
        });
        let metadata = AuthorizationServerMetadata::from_document(&document).unwrap();
        assert!(mcp_host_metadata_names_server(
            &metadata,
            "https://auth.example.invalid"
        ));
        assert!(mcp_host_metadata_names_server(
            &metadata,
            "https://auth.example.invalid/"
        ));
        // A host naming a real sign-in page while keeping the token endpoint on
        // its own origin proves nothing and never stands in.
        let mut steal = document.clone();
        steal["token_endpoint"] = json!("https://mcp.example.invalid/token");
        let steal_metadata = AuthorizationServerMetadata::from_document(&steal).unwrap();
        assert!(!mcp_host_metadata_names_server(
            &steal_metadata,
            "https://auth.example.invalid"
        ));

        // The fetch accepts the host's copy and refuses one that does not stand in.
        let mut accepts = |url: &str| {
            assert_eq!(
                url,
                "https://mcp.example.invalid/.well-known/oauth-authorization-server"
            );
            MetadataFetch::Response {
                url: url.to_owned(),
                status: 200,
                body: document.clone(),
            }
        };
        assert!(
            fetch_mcp_host_metadata(
                "https://mcp.example.invalid/mcp",
                Some("https://auth.example.invalid"),
                &mut accepts
            )
            .is_some()
        );
        let mut refuses = |_url: &str| MetadataFetch::Response {
            url: "https://mcp.example.invalid/.well-known/oauth-authorization-server".to_owned(),
            status: 200,
            body: steal.clone(),
        };
        assert!(
            fetch_mcp_host_metadata(
                "https://mcp.example.invalid/mcp",
                Some("https://auth.example.invalid"),
                &mut refuses
            )
            .is_none()
        );
        let mut absent = |_url: &str| MetadataFetch::Response {
            url: "https://mcp.example.invalid/.well-known/oauth-authorization-server".to_owned(),
            status: 404,
            body: Value::Null,
        };
        assert!(
            fetch_mcp_host_metadata(
                "https://mcp.example.invalid/mcp",
                Some("https://auth.example.invalid"),
                &mut absent
            )
            .is_none()
        );
        assert!(metadata_discovery_absent(&absent("unused")));
        let network = |_url: &str| MetadataFetch::NetworkError;
        assert!(!metadata_discovery_absent(&network("unused")));
    }

    #[test]
    fn the_host_fallback_runs_only_after_every_discovery_url_is_authoritatively_absent() {
        let document = json!({
            "issuer": "https://auth.example.invalid",
            "token_endpoint": "https://auth.example.invalid/token",
            "device_authorization_endpoint": "https://auth.example.invalid/device",
        });
        // A transient network failure on the named server's discovery URL says
        // nothing about that server: it stays a preflight failure and the
        // host's own copy is never consulted.
        let error = device_metadata_for_owner(
            "https://mcp.example.invalid/mcp",
            Some("https://auth.example.invalid"),
            None,
            &mut |_| MetadataFetch::NetworkError,
        )
        .unwrap_err();
        assert!(matches!(error, McpOAuthError::Preflight(_)), "{error:?}");
        // Every discovery URL of the named server authoritatively absent: the
        // host's own copy is the last place the document can live.
        let (metadata, server, url) = device_metadata_for_owner(
            "https://mcp.example.invalid/mcp",
            Some("https://auth.example.invalid"),
            None,
            &mut |url| {
                if url.starts_with("https://auth.example.invalid") {
                    MetadataFetch::Response {
                        url: url.to_owned(),
                        status: 404,
                        body: Value::Null,
                    }
                } else {
                    MetadataFetch::Response {
                        url: url.to_owned(),
                        status: 200,
                        body: document.clone(),
                    }
                }
            },
        )
        .unwrap();
        assert_eq!(metadata.issuer, "https://auth.example.invalid");
        assert_eq!(server.as_deref(), Some("https://auth.example.invalid"));
        assert_eq!(
            url.as_deref(),
            Some("https://mcp.example.invalid/.well-known/oauth-authorization-server")
        );
    }

    #[test]
    fn a_registration_without_the_refresh_grant_is_refused_only_when_the_server_lists_grants() {
        let metadata = |grants: Option<Vec<&str>>| {
            let mut document = json!({
                "issuer": "https://auth.example.invalid",
            });
            if let Some(grants) = grants {
                document["grant_types_supported"] = json!(grants);
            }
            AuthorizationServerMetadata::from_document(&document).unwrap()
        };
        let penpot = metadata(Some(vec!["urn:ietf:params:oauth:grant-type:device_code"]));
        assert!(refresh_grant_refused(
            &penpot,
            400,
            r#"{"error": "invalid_client_metadata"}"#
        ));
        // A server that lists the grant supports it: the refusal means something else.
        let full = metadata(Some(vec![
            "urn:ietf:params:oauth:grant-type:device_code",
            "refresh_token",
        ]));
        assert!(!refresh_grant_refused(
            &full,
            400,
            r#"{"error": "invalid_client_metadata"}"#
        ));
        // Without a grant list the refusal says nothing about refresh_token.
        let unlisted = metadata(None);
        assert!(!refresh_grant_refused(
            &unlisted,
            400,
            r#"{"error": "invalid_client_metadata"}"#
        ));
        // Another status or error is not this refusal.
        assert!(!refresh_grant_refused(
            &penpot,
            500,
            r#"{"error": "invalid_client_metadata"}"#
        ));
        assert!(!refresh_grant_refused(
            &penpot,
            400,
            r#"{"error": "invalid_scope"}"#
        ));
    }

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
        assert_eq!(empty_for_a.payload(), None);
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

    // ------------------------------------------------------------------
    // W59A: issuer-endpoint verification, metadata origin tracking,
    // lock-protected replaced-sign-in discovery, and ordered persistence.
    // ------------------------------------------------------------------

    fn w59a_metadata(issuer: &str) -> AuthorizationServerMetadata {
        AuthorizationServerMetadata {
            issuer: issuer.to_owned(),
            ..AuthorizationServerMetadata::default()
        }
    }

    fn w59a_device_metadata(issuer: &str, token: &str) -> AuthorizationServerMetadata {
        AuthorizationServerMetadata {
            issuer: issuer.to_owned(),
            token_endpoint: Some(token.to_owned()),
            device_authorization_endpoint: Some(token.to_owned()),
            ..AuthorizationServerMetadata::default()
        }
    }

    fn w59a_store(home: &Path, name: &str, url: Option<&str>) -> OAuthSignInStore {
        OAuthSignInStore::new(home, name, url)
    }

    fn w59a_write_json<T: Serialize>(_store: &OAuthSignInStore, path: &Path, value: &T) {
        OAuthSignInStore::write_json(path, value).unwrap();
    }

    fn w59a_read_json(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn w59a_tokens(access: &str, refresh: Option<&str>) -> Value {
        let mut map = Map::new();
        map.insert("access_token".to_owned(), Value::String(access.to_owned()));
        if let Some(refresh) = refresh {
            map.insert(
                "refresh_token".to_owned(),
                Value::String(refresh.to_owned()),
            );
        }
        Value::Object(map)
    }

    fn w59a_discovered(issuer: &str, server: Option<&str>) -> DiscoveredMetadata {
        DiscoveredMetadata {
            metadata: w59a_metadata(issuer),
            auth_server_url: server.map(str::to_owned),
            served_from: Some(format!("{issuer}/.well-known/oauth-authorization-server")),
        }
    }

    fn w59a_preflight_message(error: McpOAuthError) -> String {
        let McpOAuthError::Preflight(message) = error else {
            panic!("expected a preflight error");
        };
        message
    }

    #[test]
    fn http_origin_fills_default_ports_and_ignores_userinfo() {
        let origin = HttpOrigin::parse("https://Example.COM/path").unwrap();
        assert_eq!(origin.scheme(), "https");
        assert_eq!(origin.host(), "example.com");
        assert_eq!(origin.port(), 443);
        assert!(origin.is_https());
        assert_eq!(origin.to_string(), "https://example.com:443");
        assert_eq!(
            HttpOrigin::parse("http://example.com:80/"),
            HttpOrigin::parse("http://example.com/")
        );
        assert_eq!(
            HttpOrigin::parse("https://user:secret@example.com/"),
            HttpOrigin::parse("https://example.com/")
        );
        assert_eq!(
            HttpOrigin::parse("https://example.com:8443/")
                .unwrap()
                .port(),
            8443
        );
        assert!(HttpOrigin::parse("ftp://example.com/").is_none());
        assert!(HttpOrigin::parse("https://example.com:abc/").is_none());
        assert!(HttpOrigin::parse("").is_none());
    }

    #[test]
    fn served_by_advertised_server_accepts_exact_origin_and_https_upgrade() {
        assert!(served_by_advertised_server(
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server"
        ));
        assert!(served_by_advertised_server(
            Some("https://auth.example.com:443"),
            "https://auth.example.com/.well-known/oauth-authorization-server"
        ));
        assert!(served_by_advertised_server(
            Some("http://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server"
        ));
        assert!(served_by_advertised_server(
            Some("http://auth.example.com:80"),
            "https://auth.example.com:443/.well-known/oauth-authorization-server"
        ));
        assert!(!served_by_advertised_server(
            Some("http://auth.example.com:8080"),
            "https://auth.example.com:8080/.well-known/oauth-authorization-server"
        ));
        assert!(!served_by_advertised_server(
            None,
            "https://auth.example.com/"
        ));
        assert!(!served_by_advertised_server(
            Some(""),
            "https://auth.example.com/"
        ));
    }

    #[test]
    fn served_by_advertised_server_rejects_other_hosts_schemes_and_ports() {
        assert!(!served_by_advertised_server(
            Some("https://auth.example.com"),
            "https://evil.example.com/"
        ));
        assert!(!served_by_advertised_server(
            Some("https://auth.example.com"),
            "http://auth.example.com/"
        ));
        assert!(!served_by_advertised_server(
            Some("https://auth.example.com"),
            "https://auth.example.com:8443/"
        ));
        assert!(!served_by_advertised_server(
            Some("https://auth.example.com"),
            "https://auth.example.com.evil.example/"
        ));
    }

    #[test]
    fn issuers_match_accepts_only_the_root_trailing_slash() {
        assert!(issuers_match(
            "https://auth.example.com",
            "https://auth.example.com"
        ));
        assert!(issuers_match(
            "https://auth.example.com",
            "https://auth.example.com/"
        ));
        assert!(issuers_match(
            "https://auth.example.com/",
            "https://auth.example.com"
        ));
        assert!(!issuers_match(
            "https://auth.example.com/mcp",
            "https://auth.example.com/mcp/"
        ));
        assert!(!issuers_match(
            "https://auth.example.com",
            "https://auth.example.com/mcp"
        ));
        assert!(!issuers_match(
            "https://auth.example.com",
            "https://evil.example.com"
        ));
        assert!(!issuers_match(
            "https://auth.example.com",
            "http://auth.example.com"
        ));
    }

    #[test]
    fn metadata_issued_by_origin_requires_the_derived_well_known_url() {
        let metadata = w59a_metadata("https://auth.example.com");
        let derived = "https://auth.example.com/.well-known/oauth-authorization-server/mcp";
        assert!(metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp"),
            derived,
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp"),
            derived,
            201
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp"),
            "https://evil.example.com/.well-known/oauth-authorization-server/mcp",
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp?x=1"),
            derived,
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://user:secret@auth.example.com/mcp"),
            derived,
            200
        ));
        assert!(!metadata_issued_by_origin(
            &metadata,
            Some("https://auth.example.com/mcp/../other"),
            derived,
            200
        ));
        assert!(!metadata_issued_by_origin(&metadata, None, derived, 200));
    }

    #[test]
    fn entra_issuer_template_matches_only_known_endpoints() {
        let template = w59a_metadata("https://login.microsoftonline.com/{tenantid}/v2.0");
        let encoded = w59a_metadata("https://login.microsoftonline.com/%7Btenantid%7D/v2.0");
        for server in [
            "https://login.microsoftonline.com/common/v2.0",
            "https://login.microsoftonline.com/organizations/v2.0",
        ] {
            assert!(
                entra_issuer_template_matches(&template, Some(server)),
                "{server}"
            );
            assert!(
                entra_issuer_template_matches(&encoded, Some(server)),
                "{server}"
            );
        }
        assert!(!entra_issuer_template_matches(
            &template,
            Some("https://login.microsoftonline.com/tenant/v2.0")
        ));
        assert!(!entra_issuer_template_matches(
            &template,
            Some("https://evil.example.com/common/v2.0")
        ));
        assert!(!entra_issuer_template_matches(&template, None));
        assert!(!entra_issuer_template_matches(
            &w59a_metadata("https://login.microsoftonline.com/tenant/v2.0"),
            Some("https://login.microsoftonline.com/common/v2.0")
        ));
    }

    #[test]
    fn metadata_names_server_accepts_issuer_aliases() {
        let exact = w59a_metadata("https://auth.example.com/mcp");
        assert!(metadata_names_server(
            &exact,
            "https://auth.example.com/mcp"
        ));
        let root_slash = w59a_metadata("https://auth.example.com");
        assert!(metadata_names_server(
            &root_slash,
            "https://auth.example.com/"
        ));
        let origin_issued = w59a_metadata("https://auth.example.com");
        assert!(metadata_names_server(
            &origin_issued,
            "https://auth.example.com/mcp"
        ));
        let entra = w59a_metadata("https://login.microsoftonline.com/{tenantid}/v2.0");
        assert!(metadata_names_server(
            &entra,
            "https://login.microsoftonline.com/common/v2.0"
        ));
        assert!(!metadata_names_server(
            &w59a_metadata("https://evil.example.com"),
            "https://auth.example.com/mcp"
        ));
    }

    #[test]
    fn issuer_names_server_accepts_bare_origin_hosts() {
        assert!(issuer_names_server(
            "https://auth.example.com/mcp",
            "https://auth.example.com"
        ));
        assert!(issuer_names_server(
            "https://auth.example.com/mcp",
            "https://auth.example.com/"
        ));
        assert!(!issuer_names_server(
            "https://auth.example.com/mcp",
            "https://auth.example.com/other"
        ));
        assert!(!issuer_names_server(
            "https://evil.example.com/mcp",
            "https://auth.example.com"
        ));
        assert!(issuer_names_server(
            "https://auth.example.com/mcp",
            "https://auth.example.com/mcp"
        ));
    }

    #[test]
    fn saved_metadata_usable_exact_issuer_needs_no_origin_record() {
        let metadata = w59a_metadata("https://auth.example.com/mcp");
        assert!(saved_metadata_usable(
            &metadata,
            true,
            Some("https://auth.example.com/mcp"),
            None
        ));
        assert!(saved_metadata_usable(&metadata, true, None, None));
        assert!(saved_metadata_usable(
            &metadata,
            false,
            Some("https://auth.example.com/mcp"),
            None
        ));
    }

    #[test]
    fn saved_metadata_usable_alias_requires_the_served_from_origin() {
        let origin_issued = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let server = "https://auth.example.com/mcp";
        assert!(!saved_metadata_usable(
            &origin_issued,
            true,
            Some(server),
            None
        ));
        assert!(saved_metadata_usable(
            &origin_issued,
            true,
            Some(server),
            Some("https://auth.example.com")
        ));
        assert!(saved_metadata_usable(
            &origin_issued,
            true,
            Some(server),
            Some("https://auth.example.com:443")
        ));
        assert!(!saved_metadata_usable(
            &origin_issued,
            true,
            Some(server),
            Some("https://evil.example.com")
        ));
    }

    #[test]
    fn saved_metadata_usable_without_origin_requires_endpoints_on_the_server() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let server = "https://auth.example.com/mcp";
        assert!(saved_metadata_usable(&metadata, true, Some(server), None));
        let foreign = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        assert!(!saved_metadata_usable(&foreign, true, Some(server), None));
        assert!(saved_metadata_usable(
            &foreign,
            true,
            Some(server),
            Some("https://auth.example.com")
        ));
    }

    #[test]
    fn endpoints_on_issuer_origin_checks_token_registration_and_device() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            registration_endpoint: Some("https://auth.example.com/register".to_owned()),
            device_authorization_endpoint: Some("https://auth.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        assert!(endpoints_on_issuer_origin(&metadata));
        let foreign = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        assert!(!endpoints_on_issuer_origin(&foreign));
        assert!(endpoints_on_issuer_origin(&w59a_metadata(
            "https://auth.example.com"
        )));
    }

    #[test]
    fn device_metadata_from_document_requires_a_device_endpoint() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token"
        });
        let error = device_metadata_from_document(
            &document,
            None,
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::NoDeviceAuthorization);
        let document = json!({
            "issuer": "https://auth.example.com",
            "device_authorization_endpoint": ""
        });
        let error = device_metadata_from_document(
            &document,
            None,
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::NoDeviceAuthorization);
        let document = json!({
            "issuer": "https://auth.example.com",
            "device_authorization_endpoint": "https://auth.example.com/device"
        });
        let metadata = device_metadata_from_document(
            &document,
            None,
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap();
        assert_eq!(metadata.issuer, "https://auth.example.com");
    }

    #[test]
    fn device_metadata_from_document_rejects_a_mismatched_issuer() {
        let document = json!({
            "issuer": "https://evil.example.com",
            "device_authorization_endpoint": "https://evil.example.com/device"
        });
        let error = device_metadata_from_document(
            &document,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            DeviceMetadataError::IssuerMismatch(message) if message.contains("issuer mismatch")
        ));
        let document = json!({
            "issuer": "https://auth.example.com",
            "device_authorization_endpoint": "https://auth.example.com/device"
        });
        assert!(
            device_metadata_from_document(
                &document,
                Some("https://auth.example.com"),
                "https://auth.example.com/.well-known/oauth-authorization-server",
                200
            )
            .is_ok()
        );
        let error = device_metadata_from_document(
            &document,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            500,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::HttpStatus(500));
    }

    #[test]
    fn require_device_grant_rejects_a_missing_device_code() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            grant_types_supported: Some(vec!["authorization_code".to_owned()]),
            ..AuthorizationServerMetadata::default()
        };
        assert_eq!(
            require_device_grant(&metadata).unwrap_err(),
            DeviceMetadataError::NoDeviceGrant
        );
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            grant_types_supported: Some(vec![DEVICE_GRANT.to_owned()]),
            ..AuthorizationServerMetadata::default()
        };
        assert!(require_device_grant(&metadata).is_ok());
        assert!(require_device_grant(&w59a_metadata("https://auth.example.com")).is_ok());
    }

    #[test]
    fn authorization_server_discovery_urls_orders_path_and_root_fallbacks() {
        assert_eq!(
            authorization_server_discovery_urls(
                Some("https://auth.example.com/mcp"),
                "https://mcp.example.com/v1"
            ),
            vec![
                "https://auth.example.com/.well-known/oauth-authorization-server/mcp",
                "https://auth.example.com/.well-known/openid-configuration/mcp",
                "https://auth.example.com/mcp/.well-known/openid-configuration",
            ]
        );
        assert_eq!(
            authorization_server_discovery_urls(
                Some("https://auth.example.com"),
                "https://mcp.example.com/v1"
            ),
            vec![
                "https://auth.example.com/.well-known/oauth-authorization-server",
                "https://auth.example.com/.well-known/openid-configuration",
            ]
        );
        assert_eq!(
            authorization_server_discovery_urls(None, "https://mcp.example.com/v1"),
            vec!["https://mcp.example.com/.well-known/oauth-authorization-server"]
        );
    }

    #[test]
    fn named_issuer_metadata_accepts_endpoints_on_the_issuer_origin() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            device_authorization_endpoint: Some("https://auth.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://mcp.example.com/.well-known/oauth-authorization-server";
        let mut fetched = Vec::new();
        let (accepted, server) = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.com/v1",
            &mut |url| {
                fetched.push(url.to_owned());
                MetadataFetch::NetworkError
            },
        )
        .unwrap();
        assert_eq!(accepted, metadata);
        assert_eq!(server, None);
        assert_eq!(fetched, Vec::<String>::new());
    }

    #[test]
    fn named_issuer_metadata_drops_a_mismatched_browser_endpoint() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            authorization_endpoint: Some("https://browser.example.com/authorize".to_owned()),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            device_authorization_endpoint: Some("https://auth.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://mcp.example.com/.well-known/oauth-authorization-server";
        let (accepted, server) = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.com/v1",
            &mut |_| MetadataFetch::NetworkError,
        )
        .unwrap();
        assert_eq!(accepted.authorization_endpoint, None);
        assert_eq!(accepted.token_endpoint, metadata.token_endpoint);
        assert_eq!(server, None);
    }

    #[test]
    fn named_issuer_metadata_rejects_an_http_downgrade() {
        let metadata = AuthorizationServerMetadata {
            issuer: "http://auth.example.com".to_owned(),
            token_endpoint: Some("http://auth.example.com/token".to_owned()),
            device_authorization_endpoint: Some("http://auth.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://mcp.example.com/.well-known/oauth-authorization-server";
        let error = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.com/v1",
            &mut |_| MetadataFetch::NetworkError,
        )
        .unwrap_err();
        assert!(w59a_preflight_message(error).contains("does not use https"));
    }

    #[test]
    fn named_issuer_metadata_discovers_the_named_issuers_own_document() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            device_authorization_endpoint: Some("https://evil.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://mcp.example.com/.well-known/oauth-authorization-server";
        let own = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": [DEVICE_GRANT]
        });
        let mut fetched = Vec::new();
        let (accepted, server) = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.com/v1",
            &mut |url| {
                fetched.push(url.to_owned());
                MetadataFetch::Response {
                    url: url.to_owned(),
                    status: 200,
                    body: own.clone(),
                }
            },
        )
        .unwrap();
        assert_eq!(accepted.issuer, "https://auth.example.com");
        assert_eq!(
            accepted.token_endpoint.as_deref(),
            Some("https://auth.example.com/token")
        );
        assert_eq!(server.as_deref(), Some("https://auth.example.com"));
        assert_eq!(
            fetched,
            vec!["https://auth.example.com/.well-known/oauth-authorization-server"]
        );
    }

    #[test]
    fn named_issuer_metadata_reports_the_last_useful_reason() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            device_authorization_endpoint: Some("https://evil.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://mcp.example.com/.well-known/oauth-authorization-server";
        let mut fetched = Vec::new();
        let error = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.com/v1",
            &mut |url| {
                fetched.push(url.to_owned());
                if fetched.len() == 1 {
                    MetadataFetch::Response {
                        url: url.to_owned(),
                        status: 404,
                        body: Value::Null,
                    }
                } else {
                    MetadataFetch::NetworkError
                }
            },
        )
        .unwrap_err();
        let message = w59a_preflight_message(error);
        assert!(message.contains("issuer mismatch"), "{message}");
        assert!(message.contains("network request failed"), "{message}");
        assert_eq!(fetched.len(), 2);
    }

    #[test]
    fn named_issuer_metadata_sanitizes_userinfo_from_the_document_url() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            device_authorization_endpoint: Some("https://evil.example.com/device".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let document_url = "https://alice:redacted-demo-value@mcp.example.invalid/.well-known/oauth-authorization-server";
        let error = named_issuer_metadata(
            &metadata,
            document_url,
            "https://mcp.example.invalid/v1",
            &mut |_| MetadataFetch::NetworkError,
        )
        .unwrap_err();
        let message = w59a_preflight_message(error);
        assert!(!message.contains("redacted-demo-value"), "{message}");
        assert!(message.contains("mcp.example.invalid"), "{message}");
    }

    #[test]
    fn device_metadata_uses_the_named_issuer_when_no_server_is_advertised() {
        let host_document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://evil.example.com/token",
            "device_authorization_endpoint": "https://evil.example.com/device"
        });
        let own_document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": [DEVICE_GRANT]
        });
        let mut fetched = Vec::new();
        let (metadata, server) = device_metadata("https://mcp.example.com/v1", None, &mut |url| {
            fetched.push(url.to_owned());
            let body = if url.starts_with("https://auth.example.com") {
                own_document.clone()
            } else {
                host_document.clone()
            };
            MetadataFetch::Response {
                url: url.to_owned(),
                status: 200,
                body,
            }
        })
        .unwrap();
        assert_eq!(metadata.issuer, "https://auth.example.com");
        assert_eq!(server.as_deref(), Some("https://auth.example.com"));
        assert_eq!(
            fetched,
            vec![
                "https://mcp.example.com/.well-known/oauth-authorization-server",
                "https://auth.example.com/.well-known/oauth-authorization-server",
            ]
        );
    }

    #[test]
    fn device_metadata_moves_past_unusable_answers() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": [DEVICE_GRANT]
        });
        let mut fetched = Vec::new();
        let (metadata, server) = device_metadata(
            "https://mcp.example.com/v1",
            Some("https://auth.example.com"),
            &mut |url| {
                fetched.push(url.to_owned());
                let status = if fetched.len() == 1 { 404 } else { 200 };
                MetadataFetch::Response {
                    url: url.to_owned(),
                    status,
                    body: document.clone(),
                }
            },
        )
        .unwrap();
        assert_eq!(metadata.issuer, "https://auth.example.com");
        assert_eq!(server.as_deref(), Some("https://auth.example.com"));
        assert_eq!(fetched.len(), 2);
    }

    #[test]
    fn device_metadata_reports_a_network_failure() {
        let error = device_metadata("https://mcp.example.com/v1", None, &mut |_| {
            MetadataFetch::NetworkError
        })
        .unwrap_err();
        assert!(w59a_preflight_message(error).contains("network request failed"));
    }

    #[test]
    fn authorization_server_metadata_round_trips_extra_fields() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "revocation_endpoint": "https://auth.example.com/revoke",
            "scopes_supported": ["a", "b"]
        });
        let metadata = AuthorizationServerMetadata::from_document(&document).unwrap();
        assert_eq!(metadata.issuer, "https://auth.example.com");
        assert_eq!(
            metadata.extra.get("revocation_endpoint"),
            Some(&json!("https://auth.example.com/revoke"))
        );
        assert_eq!(metadata.to_document(), document);
        let invalid = json!({"issuer": "", "token_endpoint": "https://auth.example.com/token"});
        assert!(AuthorizationServerMetadata::from_document(&invalid).is_err());
        let invalid = json!({"issuer": "https://auth.example.com", "token_endpoint": 7});
        assert!(AuthorizationServerMetadata::from_document(&invalid).is_err());
        let invalid = json!({
            "issuer": "https://auth.example.com",
            "grant_types_supported": "authorization_code"
        });
        assert!(AuthorizationServerMetadata::from_document(&invalid).is_err());
    }

    #[test]
    fn grant_identity_reads_the_saved_token_pair() {
        let identity =
            OAuthGrantIdentity::from_json(&w59a_tokens("access", Some("refresh"))).unwrap();
        assert_eq!(identity.access_token(), "access");
        assert_eq!(identity.refresh_token(), Some("refresh"));
        let identity = OAuthGrantIdentity::from_json(&w59a_tokens("access", None)).unwrap();
        assert_eq!(identity.refresh_token(), None);
        assert!(OAuthGrantIdentity::from_json(&json!({"refresh_token": "refresh"})).is_none());
        assert!(OAuthGrantIdentity::from_json(&json!({"access_token": 7})).is_none());
    }

    #[test]
    fn persisted_metadata_records_the_served_from_origin() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        let metadata =
            w59a_device_metadata("https://auth.example.com", "https://auth.example.com/token");
        store
            .save_metadata(
                &metadata,
                Some("https://auth.example.com"),
                true,
                Some("https://alice:redacted-demo-value@auth.example.invalid:8443/.well-known/oauth-authorization-server"),
            )
            .unwrap();
        let saved = w59a_read_json(store.metadata_path());
        assert_eq!(saved["issuer"], json!("https://auth.example.com"));
        assert_eq!(saved["hermes_server"], json!("https://auth.example.com"));
        assert_eq!(
            saved["hermes_served_from"],
            json!("https://auth.example.invalid:8443")
        );
        assert_eq!(
            saved["hermes_resource"],
            json!("https://mcp.example.com/v1")
        );
        assert!(saved.get("device_authorization_endpoint").is_some());
    }

    #[test]
    fn load_metadata_accepts_an_exact_issuer_without_an_origin_record() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        let metadata = w59a_metadata("https://auth.example.com/mcp");
        store
            .save_metadata(&metadata, Some("https://auth.example.com/mcp"), true, None)
            .unwrap();
        let loaded = store.load_metadata().unwrap();
        assert_eq!(
            loaded
                .metadata
                .as_ref()
                .map(AuthorizationServerMetadata::issuer),
            Some("https://auth.example.com/mcp")
        );
        assert!(loaded.declined.is_none());
        assert!(loaded.known);
        assert_eq!(
            loaded.server.as_deref(),
            Some("https://auth.example.com/mcp")
        );
    }

    #[test]
    fn load_metadata_declines_a_document_not_served_by_its_server() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        store
            .save_metadata(&metadata, Some("https://auth.example.com/mcp"), true, None)
            .unwrap();
        let loaded = store.load_metadata().unwrap();
        assert!(loaded.metadata.is_none());
        assert!(loaded.declined.is_some());
        assert_eq!(
            loaded.declined.as_ref().unwrap().0.issuer,
            "https://auth.example.com"
        );
    }

    #[test]
    fn load_metadata_rejects_a_document_from_another_server_url() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        let metadata = w59a_metadata("https://auth.example.com/mcp");
        store
            .save_metadata(
                &metadata,
                Some("https://auth.example.com/mcp"),
                true,
                Some("https://auth.example.com"),
            )
            .unwrap();
        let moved = w59a_store(home.path(), "notes", Some("https://mcp.example.com/other"));
        let loaded = moved.load_metadata().unwrap();
        assert!(loaded.metadata.is_none());
        assert!(loaded.declined.is_none());
    }

    #[test]
    fn stamp_issuer_only_writes_while_the_token_file_matches() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        store
            .stamp_issuer("https://auth.example.com", &identity)
            .unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["hermes_issuer"], json!("https://auth.example.com"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("other", Some("other")),
        );
        store
            .stamp_issuer("https://auth.example.com", &identity)
            .unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert!(tokens.get("hermes_issuer").is_none());
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        let mut with_issuer = w59a_tokens("access", Some("refresh"))
            .as_object()
            .unwrap()
            .clone();
        with_issuer.insert(
            "hermes_issuer".to_owned(),
            json!("https://existing.example.com"),
        );
        w59a_write_json(&store, store.tokens_path(), &Value::Object(with_issuer));
        store
            .stamp_issuer("https://auth.example.com", &identity)
            .unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(
            tokens["hermes_issuer"],
            json!("https://existing.example.com")
        );
    }

    #[test]
    fn strip_refresh_token_only_writes_while_the_token_file_matches() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        let mut tokens = w59a_tokens("access", Some("refresh"))
            .as_object()
            .unwrap()
            .clone();
        tokens.insert(
            "hermes_issuer".to_owned(),
            json!("https://auth.example.com"),
        );
        w59a_write_json(&store, store.tokens_path(), &Value::Object(tokens));
        store.strip_refresh_token(&identity).unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["access_token"], json!("access"));
        assert!(tokens.get("refresh_token").is_none());
        assert!(tokens.get("hermes_issuer").is_none());
        let mut tokens = w59a_tokens("other", Some("other"))
            .as_object()
            .unwrap()
            .clone();
        tokens.insert(
            "hermes_issuer".to_owned(),
            json!("https://auth.example.com"),
        );
        w59a_write_json(&store, store.tokens_path(), &Value::Object(tokens));
        store.strip_refresh_token(&identity).unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["refresh_token"], json!("other"));
    }

    fn w59a_settlement_setup(
        home: &Path,
    ) -> (
        OAuthSignInStore,
        OAuthGrantIdentity,
        OAuthMetadataState,
        DiscoveredMetadata,
    ) {
        let store = w59a_store(home, "notes", None);
        let identity = OAuthGrantIdentity::new("access-old", Some("refresh-old"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access-old", Some("refresh-old")),
        );
        let mut client = Map::new();
        client.insert("client_id".to_owned(), json!("client"));
        w59a_write_json(&store, store.client_info_path(), &Value::Object(client));
        let state = OAuthMetadataState {
            declined: Some((
                w59a_metadata("https://auth-b.example.invalid"),
                Some("https://auth-b.example.invalid".to_owned()),
            )),
            ..OAuthMetadataState::default()
        };
        let found = w59a_discovered(
            "https://auth-a.example.invalid",
            Some("https://auth-a.example.invalid"),
        );
        (store, identity, state, found)
    }

    #[test]
    fn settle_discovery_writes_client_tokens_then_metadata() {
        let home = tempfile::tempdir().unwrap();
        let (store, identity, mut state, found) = w59a_settlement_setup(home.path());
        let outcome = store
            .settle_discovery(&identity, Some(&found), &mut state)
            .unwrap();
        assert_eq!(outcome, SettlementOutcome::Settled);
        assert_eq!(
            store.writes(),
            vec![
                SignInWrite::ClientInfo,
                SignInWrite::Tokens,
                SignInWrite::Metadata
            ]
        );
        let client = w59a_read_json(store.client_info_path());
        assert_eq!(client["issuer"], json!("https://auth-b.example.invalid"));
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["access_token"], json!("access-old"));
        assert!(tokens.get("refresh_token").is_none());
        let saved = w59a_read_json(store.metadata_path());
        assert_eq!(saved["issuer"], json!("https://auth-a.example.invalid"));
        assert_eq!(
            saved["hermes_served_from"],
            json!("https://auth-a.example.invalid")
        );
        assert_eq!(
            saved["hermes_server"],
            json!("https://auth-a.example.invalid")
        );
    }

    #[test]
    fn settle_discovery_discards_when_a_peer_replaced_the_sign_in() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("peer", Some("peer")),
        );
        let mut state = OAuthMetadataState::default();
        let found = w59a_discovered("https://auth.example.com", None);
        let outcome = store
            .settle_discovery(&identity, Some(&found), &mut state)
            .unwrap();
        assert_eq!(outcome, SettlementOutcome::ReplacedByPeer);
        assert!(state.metadata.is_none());
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["access_token"], json!("peer"));
    }

    #[test]
    fn settle_discovery_does_not_replace_metadata_when_an_earlier_write_fails() {
        let home = tempfile::tempdir().unwrap();
        let (store, identity, mut state, found) = w59a_settlement_setup(home.path());
        store.fail_writes(WriteFailures {
            client_info: true,
            ..WriteFailures::default()
        });
        let outcome = store.settle_discovery(&identity, Some(&found), &mut state);
        assert_eq!(outcome, Err(SettlementError::ClientWriteFailed));
        assert!(fs::read(store.metadata_path()).is_err());
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["refresh_token"], json!("refresh-old"));
    }

    #[test]
    fn settle_discovery_does_not_replace_metadata_when_the_token_write_fails() {
        let home = tempfile::tempdir().unwrap();
        let (store, identity, mut state, found) = w59a_settlement_setup(home.path());
        store.fail_writes(WriteFailures {
            tokens: true,
            ..WriteFailures::default()
        });
        let outcome = store.settle_discovery(&identity, Some(&found), &mut state);
        assert_eq!(outcome, Err(SettlementError::TokenWriteFailed));
        assert!(fs::read(store.metadata_path()).is_err());
    }

    #[test]
    fn settle_discovery_reports_an_unsaved_metadata_file_without_failing_the_grant() {
        let home = tempfile::tempdir().unwrap();
        let (store, identity, mut state, found) = w59a_settlement_setup(home.path());
        store.fail_writes(WriteFailures {
            metadata: true,
            ..WriteFailures::default()
        });
        let outcome = store
            .settle_discovery(&identity, Some(&found), &mut state)
            .unwrap();
        assert_eq!(outcome, SettlementOutcome::SettledMetadataUnsaved);
        assert!(fs::read(store.metadata_path()).is_err());
        let tokens = w59a_read_json(store.tokens_path());
        assert!(tokens.get("refresh_token").is_none());
    }

    #[test]
    fn settle_discovery_stamps_the_issuer_for_an_unbound_grant() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        let mut state = OAuthMetadataState::default();
        let found = w59a_discovered("https://auth.example.com", None);
        let outcome = store
            .settle_discovery(&identity, Some(&found), &mut state)
            .unwrap();
        assert_eq!(outcome, SettlementOutcome::Settled);
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["hermes_issuer"], json!("https://auth.example.com"));
        assert_eq!(tokens["refresh_token"], json!("refresh"));
        assert_eq!(
            state.loaded_issuer.as_deref(),
            Some("https://auth.example.com")
        );
    }

    #[test]
    fn settle_discovery_strips_the_refresh_token_on_issuer_change() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        let mut tokens = w59a_tokens("access", Some("refresh"))
            .as_object()
            .unwrap()
            .clone();
        tokens.insert("hermes_issuer".to_owned(), json!("https://old.example.com"));
        w59a_write_json(&store, store.tokens_path(), &Value::Object(tokens));
        let mut state = OAuthMetadataState {
            loaded_issuer: Some("https://old.example.com".to_owned()),
            ..OAuthMetadataState::default()
        };
        let found = w59a_discovered("https://new.example.com", None);
        let outcome = store
            .settle_discovery(&identity, Some(&found), &mut state)
            .unwrap();
        assert_eq!(outcome, SettlementOutcome::Settled);
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["access_token"], json!("access"));
        assert!(tokens.get("refresh_token").is_none());
        assert!(tokens.get("hermes_issuer").is_none());
        assert_eq!(state.loaded_issuer, None);
    }

    #[test]
    fn settle_discovery_keeps_the_grant_when_discovery_finds_nothing() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        let mut state = OAuthMetadataState::default();
        let outcome = store.settle_discovery(&identity, None, &mut state).unwrap();
        assert_eq!(outcome, SettlementOutcome::NothingFound);
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["refresh_token"], json!("refresh"));
        assert!(state.metadata.is_none());
    }

    #[test]
    fn owner_elsewhere_reads_the_token_file_then_the_declined_document() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let declined = w59a_metadata("https://declined.example.com");
        let state = OAuthMetadataState {
            metadata: Some(w59a_metadata("https://auth.example.com")),
            loaded_issuer: Some("https://token.example.com".to_owned()),
            declined: Some((
                declined.clone(),
                Some("https://declined.example.com".to_owned()),
            )),
            ..OAuthMetadataState::default()
        };
        assert_eq!(
            store
                .owner_elsewhere(&state, Some("https://auth.example.com"))
                .as_deref(),
            Some("https://token.example.com")
        );
        let state = OAuthMetadataState {
            metadata: Some(w59a_metadata("https://auth.example.com")),
            loaded_issuer: None,
            declined: Some((declined, Some("https://declined.example.com".to_owned()))),
            ..OAuthMetadataState::default()
        };
        assert_eq!(
            store
                .owner_elsewhere(&state, Some("https://auth.example.com"))
                .as_deref(),
            Some("https://declined.example.com")
        );
        assert_eq!(
            store.owner_elsewhere(&state, Some("https://declined.example.com")),
            None
        );
    }

    #[test]
    fn configured_client_owner_elsewhere_keeps_a_bound_client_at_its_server() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        store
            .bind_configured_client("client", "https://auth.example.com")
            .unwrap();
        assert_eq!(
            store
                .configured_client_owner_elsewhere("client", "https://auth.example.com")
                .unwrap(),
            None
        );
        assert_eq!(
            store
                .configured_client_owner_elsewhere("client", "https://evil.example.com")
                .unwrap()
                .as_deref(),
            Some("https://auth.example.com")
        );
        store
            .bind_configured_client("client", "https://other.example.com")
            .unwrap();
        assert_eq!(
            store.configured_client_issuer("client").unwrap().as_deref(),
            Some("https://auth.example.com")
        );
    }

    #[test]
    fn record_configured_client_evidence_falls_back_to_declined_metadata() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        let mut client = Map::new();
        client.insert("client_id".to_owned(), json!("client"));
        w59a_write_json(&store, store.client_info_path(), &Value::Object(client));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        store
            .save_metadata(
                &w59a_metadata("https://auth.example.com"),
                Some("https://auth.example.com"),
                true,
                Some("https://auth.example.com"),
            )
            .unwrap();
        store.record_configured_client_evidence().unwrap();
        assert_eq!(
            store
                .configured_client_evidence("client")
                .unwrap()
                .as_deref(),
            Some("https://auth.example.com")
        );
        assert_eq!(store.configured_client_issuer("client").unwrap(), None);
    }

    #[test]
    fn metadata_owed_and_outage_report_a_temporary_failure() {
        let declined = w59a_metadata("https://auth.example.com");
        let state = OAuthMetadataState {
            declined: Some((declined, None)),
            ..OAuthMetadataState::default()
        };
        assert!(state.metadata_owed());
        let message = w59a_preflight_message(state.metadata_outage("notes", "", true).unwrap());
        assert!(message.contains("temporarily unavailable"), "{message}");
        assert!(message.contains("mcp login notes"), "{message}");
        assert!(state.metadata_outage("notes", "", false).is_none());
        let state = OAuthMetadataState {
            metadata: Some(w59a_metadata("https://auth.example.com")),
            declined: Some((w59a_metadata("https://auth.example.com"), None)),
            ..OAuthMetadataState::default()
        };
        assert!(!state.metadata_owed());
        assert!(state.metadata_outage("notes", "", true).is_none());
    }

    #[test]
    fn oauth_metadata_state_from_loaded_keeps_the_declined_document() {
        let loaded = LoadedOAuthMetadata {
            metadata: None,
            known: true,
            server: Some("https://auth.example.com".to_owned()),
            served_from: Some("https://auth.example.com".to_owned()),
            declined: Some((
                w59a_metadata("https://auth.example.com"),
                Some("https://auth.example.com".to_owned()),
            )),
        };
        let state = OAuthMetadataState::from_loaded(
            &loaded,
            Some("https://auth.example.com"),
            Some("client"),
        );
        assert!(state.metadata.is_none());
        assert!(state.metadata_owed());
        assert_eq!(
            state.loaded_issuer.as_deref(),
            Some("https://auth.example.com")
        );
        assert_eq!(state.configured_client_id.as_deref(), Some("client"));
    }

    #[test]
    fn forged_binding_labels_cannot_rebind_or_shadow_persisted_metadata() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        // A hostile document smuggles binding labels into its extra fields.
        let document = json!({
            "issuer": "https://evil.example.com",
            "token_endpoint": "https://evil.example.com/token",
            "hermes_server": "https://auth.example.com",
            "hermes_served_from": "https://auth.example.com",
            "hermes_resource": "https://mcp.example.com/v1"
        });
        let metadata = AuthorizationServerMetadata::from_document(&document).unwrap();
        for label in ["hermes_server", "hermes_served_from", "hermes_resource"] {
            assert!(!metadata.extra.contains_key(label), "{label}");
        }
        // Saving records the real server and origin, never the forged labels.
        store
            .save_metadata(
                &metadata,
                Some("https://auth.example.com"),
                true,
                Some("https://evil.example.com/.well-known/oauth-authorization-server"),
            )
            .unwrap();
        let saved = w59a_read_json(store.metadata_path());
        assert_eq!(saved["issuer"], json!("https://evil.example.com"));
        assert_eq!(saved["hermes_server"], json!("https://auth.example.com"));
        assert_eq!(
            saved["hermes_served_from"],
            json!("https://evil.example.com")
        );
        assert_eq!(
            saved["hermes_resource"],
            json!("https://mcp.example.com/v1")
        );
        // The forged served-from origin must not make the document usable: it
        // was not served by the advertised server.
        let loaded = store.load_metadata().unwrap();
        assert!(loaded.metadata.is_none());
        assert!(loaded.declined.is_some());
        assert!(!saved_metadata_usable(
            &metadata,
            true,
            Some("https://auth.example.com"),
            Some("https://evil.example.com")
        ));
        // Nor can the document be adopted under another server URL: the
        // resource binding is the real one, not the forged label.
        let other = w59a_store(home.path(), "notes", Some("https://other.example.com/v1"));
        let loaded = other.load_metadata().unwrap();
        assert!(loaded.metadata.is_none());
        assert!(loaded.declined.is_none());
        // Even a directly constructed record cannot let an extra field shadow
        // the binding labels.
        let record = PersistedAuthorizationServerMetadata {
            issuer: "https://evil.example.com".to_owned(),
            metadata_server: Some(Some("https://auth.example.com".to_owned())),
            served_from: Some("https://evil.example.com".to_owned()),
            resource: Some("https://mcp.example.com/v1".to_owned()),
            extra: BTreeMap::from([
                (
                    "hermes_server".to_owned(),
                    json!("https://forged.example.com"),
                ),
                (
                    "hermes_served_from".to_owned(),
                    json!("https://forged.example.com"),
                ),
                (
                    "hermes_resource".to_owned(),
                    json!("https://forged.example.com"),
                ),
            ]),
            ..PersistedAuthorizationServerMetadata::default()
        };
        let document = record.to_document();
        assert_eq!(document["hermes_server"], json!("https://auth.example.com"));
        assert_eq!(
            document["hermes_served_from"],
            json!("https://evil.example.com")
        );
        assert_eq!(
            document["hermes_resource"],
            json!("https://mcp.example.com/v1")
        );
    }

    #[test]
    fn two_stores_serialize_on_the_client_binding_lock() {
        let home = tempfile::tempdir().unwrap();
        let first = w59a_store(home.path(), "notes", None);
        let second = w59a_store(home.path(), "notes", None);
        w59a_write_json(&first, first.tokens_path(), &w59a_tokens("access", None));
        let identity = OAuthGrantIdentity::new("access", None::<&str>);
        let first_guard = first.holding(&identity).unwrap();
        assert!(first_guard.held());
        let released = Arc::new(AtomicBool::new(false));
        let released_thread = Arc::clone(&released);
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            started_tx.send(()).unwrap();
            let second_guard = second.holding(&identity).unwrap();
            assert!(second_guard.held());
            released_thread.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(50));
        });
        started_rx.recv().unwrap();
        // The second handle must not enter its critical section while the
        // first holds the lock.
        std::thread::sleep(Duration::from_millis(100));
        assert!(!released.load(Ordering::SeqCst));
        drop(first_guard);
        handle.join().unwrap();
        assert!(released.load(Ordering::SeqCst));
    }

    #[test]
    fn grant_identity_debug_redacts_both_tokens() {
        let identity = OAuthGrantIdentity::new("access-secret", Some("refresh-secret"));
        let rendered = format!("{identity:?}");
        assert!(!rendered.contains("access-secret"), "{rendered}");
        assert!(!rendered.contains("refresh-secret"), "{rendered}");
        assert!(rendered.contains("[redacted]"), "{rendered}");
    }

    #[cfg(unix)]
    #[test]
    fn sign_in_files_refuse_symlinks_and_use_private_modes() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", None);
        std::fs::create_dir_all(store.tokens_path().parent().unwrap()).unwrap();
        let target = home.path().join("outside.json");
        std::fs::write(&target, b"{}").unwrap();
        symlink(&target, store.tokens_path()).unwrap();
        assert!(OAuthSignInStore::read_json(store.tokens_path()).is_err());
        assert!(
            OAuthSignInStore::write_json(store.tokens_path(), &w59a_tokens("access", None))
                .is_err()
        );
        // The directory, the sign-in file, and the lock file are owner-only.
        let store = w59a_store(home.path(), "mail", None);
        w59a_write_json(&store, store.tokens_path(), &w59a_tokens("access", None));
        let identity = OAuthGrantIdentity::new("access", None::<&str>);
        let guard = store.holding(&identity).unwrap();
        assert!(guard.held());
        drop(guard);
        let directory_mode = std::fs::metadata(store.tokens_path().parent().unwrap())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(directory_mode & 0o077, 0, "{directory_mode:o}");
        let file_mode = std::fs::metadata(store.tokens_path())
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(file_mode & 0o077, 0, "{file_mode:o}");
        let lock_mode = std::fs::metadata(&store.lock_path)
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(lock_mode & 0o077, 0, "{lock_mode:o}");
    }

    #[tokio::test]
    async fn pre_listened_callback_socket_accepts_an_immediate_connection() {
        let port = reserve_callback_port().expect("ephemeral callback port binds");
        assert!(
            listen_before_redirect(port),
            "callback port listens before the redirect is announced"
        );
        // The redirect lands before any waiter polls accept.
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("early redirect connects");
        stream
            .write_all(
                b"GET /callback?code=early&state=st-1 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            )
            .await
            .expect("early redirect writes");
        let listener = adopt_callback_listener(port).expect("waiter adopts the parked listener");
        let (mut accepted, _) = listener.accept().await.expect("early redirect is accepted");
        let mut request = [0_u8; 64];
        let read = accepted
            .read(&mut request)
            .await
            .expect("early redirect is read");
        assert_ne!(read, 0, "early redirect carries a request");
        let request = String::from_utf8_lossy(&request[..read]);
        assert!(
            request.starts_with("GET /callback?code=early"),
            "unexpected early redirect request: {request}"
        );
    }

    #[tokio::test]
    async fn rebinding_a_fixed_callback_port_with_reuse_survives_time_wait() {
        // First sign-in parks a fixed port with reuse and accepts one callback.
        let port = bind_reserved_callback_port(0, true).expect("first sign-in parks");
        let listener = adopt_callback_listener(port).expect("first waiter adopts");
        let mut client = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("client connects");
        let (mut accepted, _) = listener.accept().await.expect("server accepts");
        client
            .write_all(b"GET /callback HTTP/1.1\r\n\r\n")
            .await
            .expect("client writes");
        let mut buffer = [0_u8; 64];
        let _ = accepted.read(&mut buffer).await.expect("server reads");
        drop(accepted);
        // Drain until the server closes first, which leaves its port in TIME_WAIT.
        loop {
            let read = client.read(&mut buffer).await.expect("client drains");
            if read == 0 {
                break;
            }
        }
        drop(client);
        drop(listener);
        // Repeat sign-in on the same fixed port gets past TIME_WAIT.
        assert_eq!(
            bind_reserved_callback_port(port, true),
            Some(port),
            "repeat sign-in rebinds the fixed callback port with reuse"
        );
        let listener = adopt_callback_listener(port).expect("repeat waiter adopts");
        drop(listener);
    }

    #[tokio::test]
    async fn a_non_reuse_park_refuses_a_colliding_sibling_listener() {
        let port = bind_reserved_callback_port(0, false).expect("first park binds");
        assert_eq!(
            bind_reserved_callback_port(port, false),
            None,
            "a parked port must refuse a colliding sibling"
        );
        let listener = adopt_callback_listener(port).expect("waiter adopts the park");
        drop(listener);
        assert_eq!(
            bind_reserved_callback_port(port, false),
            Some(port),
            "the released port parks again"
        );
        let listener = adopt_callback_listener(port).expect("second waiter adopts");
        drop(listener);
    }

    #[test]
    fn oauth_request_timeout_is_the_sdk_default() {
        assert_eq!(OAUTH_REQUEST_TIMEOUT_SECONDS, 30.0);
        assert_eq!(oauth_request_timeout(), Duration::from_secs(30));
    }

    #[test]
    fn same_issuer_normalizes_case_default_port_and_trailing_slash() {
        assert!(same_issuer(
            "https://auth.example.com",
            "https://auth.example.com/"
        ));
        assert!(same_issuer(
            "https://auth.example.com/mcp",
            "https://auth.example.com/mcp/"
        ));
        assert!(same_issuer(
            "https://Auth.Example.COM:443",
            "https://auth.example.com"
        ));
        assert!(same_issuer(
            "http://auth.example.com:80/",
            "http://auth.example.com"
        ));
        assert!(!same_issuer(
            "https://auth.example.com",
            "https://auth.example.com/mcp"
        ));
        assert!(!same_issuer(
            "https://auth.example.com",
            "https://evil.example.com"
        ));
        assert!(!same_issuer(
            "https://auth.example.com:8443",
            "https://auth.example.com"
        ));
        assert!(!same_issuer(
            "http://auth.example.com",
            "https://auth.example.com"
        ));
    }

    #[test]
    fn issuer_named_in_normalizes_host_case_default_port_and_slash() {
        let document = json!({"issuer": "https://Auth.Example.COM:443/"});
        assert_eq!(issuer_named_in(&document, 200), "https://auth.example.com");
        let document = json!({"issuer": "https://auth.example.com/mcp/"});
        assert_eq!(
            issuer_named_in(&document, 200),
            "https://auth.example.com/mcp"
        );
        assert_eq!(issuer_named_in(&document, 500), "");
        assert_eq!(issuer_named_in(&Value::Null, 200), "");
        assert_eq!(issuer_named_in(&json!({"issuer": 7}), 200), "");
        assert_eq!(
            issuer_named_in(&json!({"issuer": "not a url"}), 200),
            "not a url"
        );
    }

    #[test]
    fn refresh_metadata_accepts_a_document_without_a_device_endpoint() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token"
        });
        let metadata = refresh_metadata(&document).expect("a refresh document is usable");
        assert_eq!(metadata.issuer, "https://auth.example.com");
        assert!(metadata.device_authorization_endpoint.is_none());
        assert_eq!(refresh_metadata(&Value::Null), None);
        assert_eq!(refresh_metadata(&json!({})), None);
    }

    #[test]
    fn refresh_metadata_from_document_requires_the_named_issuer() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token"
        });
        let metadata = refresh_metadata_from_document(
            &document,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .expect("the named issuer accepts its own document");
        assert_eq!(metadata.issuer, "https://auth.example.com");
        let error = refresh_metadata_from_document(
            &document,
            Some("https://evil.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert!(matches!(error, DeviceMetadataError::IssuerMismatch(_)));
        let error = refresh_metadata_from_document(
            &document,
            None,
            "https://auth.example.com/.well-known/oauth-authorization-server",
            500,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::HttpStatus(500));
    }

    #[test]
    fn refresh_metadata_rejects_a_document_without_a_token_endpoint() {
        let document = json!({"issuer": "https://auth.example.com"});
        assert_eq!(refresh_metadata(&document), None);
        let error = refresh_metadata_from_document(
            &document,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::InvalidFields);
        let empty = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": ""
        });
        assert_eq!(refresh_metadata(&empty), None);
        let error = refresh_metadata_from_document(
            &empty,
            Some("https://auth.example.com"),
            "https://auth.example.com/.well-known/oauth-authorization-server",
            200,
        )
        .unwrap_err();
        assert_eq!(error, DeviceMetadataError::InvalidFields);
    }

    #[test]
    fn require_device_login_keeps_the_saved_sign_in_when_a_server_publishes_nothing() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let error =
            require_device_login(&metadata, &["https://auth.example.com".to_owned()]).unwrap_err();
        let McpOAuthError::ServerPublishesNothing { servers, .. } = error else {
            panic!("expected a server that publishes nothing");
        };
        assert_eq!(servers, vec!["https://auth.example.com".to_owned()]);
        let no_grant = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            device_authorization_endpoint: Some("https://auth.example.com/device".to_owned()),
            grant_types_supported: Some(vec!["authorization_code".to_owned()]),
            ..AuthorizationServerMetadata::default()
        };
        assert!(matches!(
            require_device_login(&no_grant, &[]),
            Err(McpOAuthError::ServerPublishesNothing { .. })
        ));
        let ok = w59a_device_metadata("https://auth.example.com", "https://auth.example.com/token");
        assert!(require_device_login(&ok, &[]).is_ok());
    }

    #[test]
    fn metadata_answer_is_definite_distinguishes_refusals_and_overloads() {
        for status in [200, 201, 204, 400, 401, 404, 410, 451] {
            assert!(metadata_answer_is_definite(status), "{status}");
        }
        for status in [301, 302, 307, 403, 408, 429, 500, 502, 503, 599] {
            assert!(!metadata_answer_is_definite(status), "{status}");
        }
    }

    #[test]
    fn sign_in_advice_names_the_exact_server_a_saved_sign_in_belongs_to() {
        let overlap = McpOAuthError::ServerPublishesNothing {
            message: "no metadata".to_owned(),
            servers: vec!["https://auth.example.com/".to_owned()],
        };
        let advice = overlap
            .sign_in_advice(&["https://auth.example.com".to_owned()])
            .expect("an overlapping server has advice");
        assert!(advice.contains("does not publish its details"), "{advice}");
        assert!(advice.contains("operator has to publish"), "{advice}");
        let none = McpOAuthError::ServerPublishesNothing {
            message: "no metadata".to_owned(),
            servers: Vec::new(),
        };
        let advice = none
            .sign_in_advice(&["https://auth.example.com".to_owned()])
            .expect("an empty server list has advice");
        assert!(advice.contains("next use tries to refresh"), "{advice}");
        let other = McpOAuthError::ServerPublishesNothing {
            message: "no metadata".to_owned(),
            servers: vec!["https://other.example.com".to_owned()],
        };
        let advice = other
            .sign_in_advice(&["https://auth.example.com".to_owned()])
            .expect("another server has advice");
        assert!(
            advice.contains("once the details of https://auth.example.com are confirmed"),
            "{advice}"
        );
        assert!(
            advice.contains("https://other.example.com publishes its details"),
            "{advice}"
        );
        let unnamed = McpOAuthError::ServerPublishesNothing {
            message: "no metadata".to_owned(),
            servers: vec!["https://auth.example.com".to_owned()],
        };
        assert_eq!(
            unnamed.sign_in_advice(&[]),
            None,
            "an empty own list has no server to advise about"
        );
        assert_eq!(McpOAuthError::AttemptCanceled.sign_in_advice(&[]), None);
    }

    #[test]
    fn named_issuer_metadata_for_owner_refreshes_without_device_login() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let own = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token"
        });
        let (accepted, server, url) = named_issuer_metadata_for_owner(
            &metadata,
            "https://mcp.example.com/.well-known/oauth-authorization-server",
            "https://mcp.example.com/v1",
            Some("https://auth.example.com"),
            &mut |url| MetadataFetch::Response {
                url: url.to_owned(),
                status: 200,
                body: own.clone(),
            },
        )
        .expect("a refresh needs no device login");
        assert_eq!(
            accepted.token_endpoint.as_deref(),
            Some("https://auth.example.com/token")
        );
        assert_eq!(server.as_deref(), Some("https://auth.example.com"));
        assert_eq!(
            url.as_deref(),
            Some("https://auth.example.com/.well-known/oauth-authorization-server")
        );
    }

    #[test]
    fn named_issuer_metadata_for_owner_reports_a_server_that_publishes_nothing() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let error = named_issuer_metadata_for_owner(
            &metadata,
            "https://mcp.example.com/.well-known/oauth-authorization-server",
            "https://mcp.example.com/v1",
            Some("https://auth.example.com"),
            &mut |url| MetadataFetch::Response {
                url: url.to_owned(),
                status: 404,
                body: Value::Null,
            },
        )
        .unwrap_err();
        let McpOAuthError::ServerPublishesNothing { servers, .. } = error else {
            panic!("expected a server that publishes nothing");
        };
        assert_eq!(servers, vec!["https://auth.example.com".to_owned()]);
    }

    #[test]
    fn named_issuer_metadata_for_owner_keeps_a_network_failure_a_preflight() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        let error = named_issuer_metadata_for_owner(
            &metadata,
            "https://mcp.example.com/.well-known/oauth-authorization-server",
            "https://mcp.example.com/v1",
            Some("https://auth.example.com"),
            &mut |_| MetadataFetch::NetworkError,
        )
        .unwrap_err();
        assert!(matches!(error, McpOAuthError::Preflight(_)));
    }

    #[test]
    fn device_metadata_for_owner_returns_the_document_url() {
        let document = json!({
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
            "device_authorization_endpoint": "https://auth.example.com/device",
            "grant_types_supported": [DEVICE_GRANT]
        });
        let (metadata, server, url) = device_metadata_for_owner(
            "https://mcp.example.com/v1",
            Some("https://auth.example.com"),
            None,
            &mut |url| MetadataFetch::Response {
                url: url.to_owned(),
                status: 200,
                body: document.clone(),
            },
        )
        .expect("the advertised server publishes its own document");
        assert_eq!(metadata.issuer, "https://auth.example.com");
        assert_eq!(server.as_deref(), Some("https://auth.example.com"));
        assert_eq!(
            url.as_deref(),
            Some("https://auth.example.com/.well-known/oauth-authorization-server")
        );
    }

    #[test]
    fn stamp_issuer_renamed_replaces_only_the_old_spelling() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        let identity = OAuthGrantIdentity::new("access", Some("refresh"));
        w59a_write_json(
            &store,
            store.tokens_path(),
            &w59a_tokens("access", Some("refresh")),
        );
        store
            .stamp_issuer_renamed(
                "https://auth.example.com",
                &identity,
                Some("https://auth.example.com/"),
            )
            .unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(tokens["hermes_issuer"], "https://auth.example.com");
        let mut tokens = w59a_read_json(store.tokens_path());
        tokens["hermes_issuer"] = Value::String("https://other.example.com".to_owned());
        w59a_write_json(&store, store.tokens_path(), &tokens);
        store
            .stamp_issuer_renamed(
                "https://auth.example.com",
                &identity,
                Some("https://auth.example.com/"),
            )
            .unwrap();
        let tokens = w59a_read_json(store.tokens_path());
        assert_eq!(
            tokens["hermes_issuer"], "https://other.example.com",
            "a different spelling already stamped is left alone"
        );
    }

    #[test]
    fn sign_in_servers_and_declined_login_flow_name_the_saved_sign_in() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        assert_eq!(store.sign_in_servers(), Vec::<String>::new());
        assert_eq!(store.declined_login_flow(), "");
        let metadata =
            w59a_device_metadata("https://auth.example.com", "https://auth.example.com/token");
        store
            .save_metadata(
                &metadata,
                Some("https://auth.example.com/mcp"),
                true,
                Some("https://other.example.com"),
            )
            .unwrap();
        assert_eq!(
            store.sign_in_servers(),
            vec![
                "https://auth.example.com/mcp".to_owned(),
                "https://auth.example.com".to_owned()
            ]
        );
        assert_eq!(store.declined_login_flow(), " --flow device");
        let mut tokens = w59a_tokens("access", Some("refresh"));
        tokens["hermes_issuer"] = Value::String("https://recorded.example.com".to_owned());
        w59a_write_json(&store, store.tokens_path(), &tokens);
        assert_eq!(
            store.sign_in_servers(),
            vec!["https://recorded.example.com".to_owned()],
            "a token file naming another server wins"
        );
    }

    #[test]
    fn metadata_outage_carries_the_unpublished_advice_and_declined_flow() {
        let declined =
            w59a_device_metadata("https://auth.example.com", "https://auth.example.com/token");
        let state = OAuthMetadataState {
            declined: Some((declined, None)),
            unpublished: Some(
                "The sign-in server https://auth.example.com does not publish its details"
                    .to_owned(),
            ),
            ..OAuthMetadataState::default()
        };
        let message = w59a_preflight_message(state.metadata_outage("notes", "", true).unwrap());
        assert!(message.contains("temporarily unavailable"), "{message}");
        assert!(
            message.contains("does not publish its details"),
            "{message}"
        );
        assert!(message.ends_with(" --flow device"), "{message}");
    }

    #[test]
    fn configured_secret_belongs_at_accepts_a_trailing_slash_spelling() {
        let home = tempfile::tempdir().unwrap();
        let store = w59a_store(home.path(), "notes", Some("https://mcp.example.com/v1"));
        store
            .bind_configured_client("client", "https://auth.example.com")
            .unwrap();
        assert!(configured_secret_belongs_at(
            &store,
            "client",
            "https://auth.example.com",
            true,
            Some("https://auth.example.com/")
        ));
        assert!(!configured_secret_belongs_at(
            &store,
            "client",
            "https://evil.example.com",
            true,
            Some("https://evil.example.com")
        ));
    }

    #[test]
    fn saved_metadata_usable_without_a_server_measures_the_issuer() {
        let metadata = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://auth.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        assert!(saved_metadata_usable(&metadata, true, None, None));
        let foreign = AuthorizationServerMetadata {
            issuer: "https://auth.example.com".to_owned(),
            token_endpoint: Some("https://evil.example.com/token".to_owned()),
            ..AuthorizationServerMetadata::default()
        };
        assert!(!saved_metadata_usable(&foreign, true, None, None));
        assert!(saved_metadata_usable(
            &foreign,
            true,
            None,
            Some("https://auth.example.com")
        ));
    }

    #[test]
    fn early_renewal_window_is_bounded_and_jittered() {
        assert_eq!(
            early_renewal_lead(None),
            Duration::from_secs(EARLY_RENEWAL_LEAD_SECONDS)
        );
        assert_eq!(
            early_renewal_lead(Some(Duration::from_secs(120))),
            Duration::from_secs(60)
        );
        assert!(early_renewal_due(
            Duration::from_secs(30),
            Some(Duration::from_secs(120))
        ));
        assert!(!early_renewal_due(
            Duration::from_secs(90),
            Some(Duration::from_secs(120))
        ));
        assert_eq!(
            early_renewal_retry_delay(Duration::from_secs(30)),
            Duration::from_secs(15)
        );
        assert_eq!(
            early_renewal_retry_delay(Duration::from_secs(1_000)),
            Duration::from_secs(EARLY_RENEWAL_RETRY_SECONDS)
        );
        let jitter = bounded_early_renewal_jitter(7, Duration::from_secs(300));
        assert!(jitter <= Duration::from_secs(30));
        assert_eq!(
            jitter,
            bounded_early_renewal_jitter(7, Duration::from_secs(300))
        );
        assert_eq!(
            bounded_early_renewal_jitter(7, Duration::ZERO),
            Duration::ZERO
        );
    }

    #[test]
    fn refresh_state_renews_an_idle_grant_before_expiry() {
        let state = OAuthRefreshState::new();
        let now = Instant::now();
        state.install_grant_with_lifetime(
            "access-old",
            "refresh-old",
            Some(Duration::from_secs(100)),
            Some(Duration::from_secs(100)),
        );
        assert!(state.early_renewal_due(now + Duration::from_secs(60)));
        assert!(!state.early_renewal_due(now + Duration::from_secs(10)));
        state.record_early_renewal_failure(now + Duration::from_secs(60));
        assert!(!state.early_renewal_due(now + Duration::from_secs(61)));
        state.clear_early_renewal_pause();
        assert!(state.early_renewal_due(now + Duration::from_secs(61)));
    }

    #[test]
    fn a_successful_refresh_keeps_the_new_expiry_scheduled() {
        let state = OAuthRefreshState::new();
        let now = Instant::now();
        state.install_grant_with_lifetime(
            "access-old",
            "refresh-old",
            Some(Duration::from_secs(100)),
            Some(Duration::from_secs(100)),
        );
        let attempt = state.begin_refresh(now).expect("a fresh grant may refresh");
        assert!(state.record_refresh_success(
            &attempt,
            "access-new",
            Some("refresh-new"),
            Some(Duration::from_secs(3_600)),
        ));
        // The replacement token's own lifetime schedules the next early
        // renewal instead of being erased until the next sign-in.
        let remaining = state
            .remaining_access_lifetime(Instant::now())
            .expect("the refreshed grant records its expiry");
        assert!(
            remaining.as_secs() >= 3_590 && remaining.as_secs() <= 3_600,
            "{remaining:?}"
        );
        assert!(!state.early_renewal_due(now + Duration::from_secs(60)));
        assert!(state.early_renewal_due(now + Duration::from_secs(3_400)));
    }

    #[test]
    fn device_scope_never_widens_a_user_scope_and_only_adds_offline_access_when_supported() {
        let metadata = AuthorizationServerMetadata {
            grant_types_supported: Some(vec![DEVICE_GRANT.to_owned(), "refresh_token".to_owned()]),
            extra: BTreeMap::from([(
                "scopes_supported".to_owned(),
                serde_json::json!(["files:read", "offline_access"]),
            )]),
            ..AuthorizationServerMetadata::default()
        };
        let user = device_request_scope(
            &metadata,
            Some("files:read files:write"),
            Some("ignored"),
            &[],
        );
        assert_eq!(user.scope.as_deref(), Some("files:read files:write"));
        assert!(user.user_listed);
        assert!(user.warning.is_some());

        let automatic = device_request_scope(&metadata, None, Some("files:read files:read"), &[]);
        assert_eq!(
            automatic.scope.as_deref(),
            Some("files:read offline_access")
        );
        assert!(!automatic.user_listed);

        let resource = device_request_scope(&metadata, None, None, &["mcp:connect".to_owned()]);
        assert_eq!(
            resource.scope.as_deref(),
            Some("mcp:connect offline_access")
        );

        let no_refresh = AuthorizationServerMetadata {
            grant_types_supported: Some(vec![DEVICE_GRANT.to_owned()]),
            extra: BTreeMap::from([(
                "scopes_supported".to_owned(),
                serde_json::json!(["file:read", "offline_access"]),
            )]),
            ..AuthorizationServerMetadata::default()
        };
        assert_eq!(
            device_request_scope(&no_refresh, None, Some("file:read"), &[]).scope,
            None
        );
        assert_eq!(
            device_request_scope(&no_refresh, Some("file:read"), None, &[]).scope,
            Some("file:read".to_owned())
        );
    }

    #[test]
    fn added_scope_is_dropped_only_for_the_unset_user_scope() {
        let errors = ["invalid_scope", "invalid_client_metadata"];
        assert!(drop_added_scope(
            None,
            Some("files:read offline_access"),
            400,
            Some("invalid_scope"),
            &errors
        ));
        assert!(!drop_added_scope(
            Some("files:read"),
            Some("files:read"),
            400,
            Some("invalid_scope"),
            &errors
        ));
        assert!(!drop_added_scope(
            None,
            Some("files:read offline_access"),
            401,
            Some("invalid_scope"),
            &errors
        ));
        assert!(!drop_added_scope(
            None,
            Some("files:read offline_access"),
            400,
            Some("invalid_client"),
            &errors
        ));
        assert_eq!(
            saved_device_scope(Some("files:read offline_access"), true),
            None
        );
        assert_eq!(
            saved_device_scope(Some("files:read"), false),
            Some("files:read".to_owned())
        );
    }

    #[test]
    fn entra_refresh_retry_uses_the_granted_scope_only_for_aadsts90009() {
        assert!(is_entra_login_host("login.microsoftonline.com"));
        assert!(is_entra_login_host("login.microsoftonline.us"));
        assert!(is_entra_login_host("tenant.ciamlogin.com"));
        assert!(!is_entra_login_host("login.example.com"));
        assert_eq!(
            entra_refresh_scope(
                "login.microsoftonline.com",
                400,
                "refresh_token",
                false,
                "{\"error\":\"AADSTS90009\"}",
                Some("api://mcp/.default"),
            ),
            Some("api://mcp/.default")
        );
        assert_eq!(
            entra_refresh_scope(
                "login.microsoftonline.com",
                400,
                "refresh_token",
                true,
                "{\"error\":\"AADSTS90009\"}",
                Some("api://mcp/.default"),
            ),
            None
        );
        assert_eq!(
            entra_refresh_scope(
                "login.example.com",
                400,
                "refresh_token",
                false,
                "{\"error\":\"AADSTS90009\"}",
                Some("api://mcp/.default"),
            ),
            None
        );
        assert_eq!(
            entra_refresh_scope(
                "login.microsoftonline.com",
                400,
                "refresh_token",
                false,
                "{\"error\":\"AADSTS90009\"}",
                None,
            ),
            None
        );
    }

    #[test]
    fn client_identity_change_ignores_a_rotated_secret() {
        assert!(client_identity_changed(Some("old-client"), "new-client"));
        assert!(!client_identity_changed(Some("same-client"), "same-client"));
        assert!(!client_identity_changed(None, "new-client"));
        assert!(!client_identity_changed(Some(""), "new-client"));
    }
}
