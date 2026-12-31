//! OAuth 2.0 PKCE (RFC 7636) and Device Authorization Grant (RFC 8628) client with
//! `Zeroizing` secret handling, SSRF guards, and `SecretScope` persistence.
//!
//! Token requests re-validate their destination at send time: HTTPS endpoints are
//! DNS-pinned through the shared SSRF transport, and a cleartext HTTP endpoint is
//! accepted only after every address its host resolves to is loopback, with the
//! client then pinned to those verified addresses while the request keeps its
//! configured host. A name that passes the config check can therefore never carry
//! a credential-bearing form to a non-loopback peer.

use std::fmt;
use std::future::Future;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hermes_core::{HermesError, HermesResult, SecretScope, truncate_head_tail};
use hermes_security::{Redactor, SsrfPolicy};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime, UtcOffset};
use url::{Host, Url};
use zeroize::{Zeroize, Zeroizing};

use crate::support::{
    DEFAULT_HTTP_TIMEOUT_SECS, read_bounded_bytes, reject_redirect, resolve_and_build_client,
};

/// Default Client ID Metadata Document (CIMD) URL used as the MCP OAuth `client_id`.
pub const MCP_CIMD_CLIENT_METADATA_URL: &str = "https://hermesagent.com/oauth/client-metadata.json";

/// Legacy CIMD URL retained so existing saved MCP server logins keep working.
pub const LEGACY_MCP_CIMD_CLIENT_METADATA_URL: &str =
    "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json";

/// Returns `true` when `url` is exactly one of the supported MCP CIMD document URLs.
///
/// Matching is deliberately exact: lookalike hosts, query strings, fragments, and
/// plain-HTTP variants are not valid client identifiers.
pub fn is_supported_mcp_cimd_url(url: &str) -> bool {
    url == MCP_CIMD_CLIENT_METADATA_URL || url == LEGACY_MCP_CIMD_CLIENT_METADATA_URL
}

/// Maximum accepted length of a CIMD `client_id` metadata URL in bytes.
pub const MAX_MCP_CIMD_CLIENT_ID_URL_BYTES: usize = 2_048;

/// Validated Client ID Metadata Document (CIMD) URL usable as an MCP OAuth `client_id`.
///
/// Construction enforces an absolute HTTPS URL with a document path, no userinfo,
/// query string, fragment, dot-segment traversal, or non-public SSRF destination.
/// The URL is public client identity, so [`fmt::Debug`] and [`fmt::Display`] show it
/// verbatim; no secret material is ever stored in this type.
#[derive(Clone, PartialEq, Eq)]
pub struct McpCimdClientId {
    url: Url,
}

impl McpCimdClientId {
    /// Validate a CIMD metadata URL for use as an OAuth `client_id`.
    ///
    /// Matching is fail-closed: plain HTTP, embedded credentials, query strings,
    /// fragments, root-only paths, `.`/`..` traversals (including percent-encoded
    /// forms), and loopback/private/link-local/metadata destinations are refused.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        let url = validate_mcp_cimd_client_id_url(raw)?;
        Ok(Self { url })
    }

    /// Access the canonical metadata URL.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }

    /// Whether this is the current or retained legacy published document URL.
    #[must_use]
    pub fn is_supported_document(&self) -> bool {
        is_supported_mcp_cimd_url(self.as_str())
    }
}

impl fmt::Debug for McpCimdClientId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpCimdClientId")
            .field("url", &self.as_str())
            .finish()
    }
}

impl fmt::Display for McpCimdClientId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

fn validate_mcp_cimd_client_id_url(raw: &str) -> HermesResult<Url> {
    if raw.is_empty() || raw.len() > MAX_MCP_CIMD_CLIENT_ID_URL_BYTES {
        return Err(HermesError::Validation(format!(
            "CIMD client_id metadata URL must be 1..={MAX_MCP_CIMD_CLIENT_ID_URL_BYTES} bytes"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain whitespace or control characters"
                .to_owned(),
        ));
    }
    if raw.contains('\\') {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain backslashes".to_owned(),
        ));
    }
    let url = Url::parse(raw).map_err(|_| {
        HermesError::Validation("CIMD client_id metadata URL must be an absolute URL".to_owned())
    })?;
    if url.scheme() != "https" {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must use HTTPS".to_owned(),
        ));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not embed credentials".to_owned(),
        ));
    }
    if url.query().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain a query string".to_owned(),
        ));
    }
    if url.fragment().is_some() {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain a fragment".to_owned(),
        ));
    }
    if url.path().is_empty() || url.path() == "/" {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must name a metadata document path".to_owned(),
        ));
    }
    if cimd_url_has_traversal(raw) {
        return Err(HermesError::Validation(
            "CIMD client_id metadata URL must not contain dot-segment traversal".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(url.as_str(), false).map_err(|_| {
        HermesError::Security(
            "CIMD client_id metadata URL failed public HTTPS SSRF validation".to_owned(),
        )
    })?;
    Ok(url)
}

fn cimd_url_has_traversal(raw: &str) -> bool {
    let Some((_scheme, remainder)) = raw.split_once("://") else {
        return true;
    };
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let path = &remainder[authority_end..];
    let path = path.split(['?', '#']).next().unwrap_or_default();
    let mut decoded = path.as_bytes().to_vec();
    for _ in 0..=MAX_CIMD_DECODE_ROUNDS {
        if cimd_path_bytes_have_traversal(&decoded) {
            return true;
        }
        let Some(next) = percent_decode_once(&decoded) else {
            return true;
        };
        if next == decoded {
            return false;
        }
        decoded = next;
    }
    true
}

fn cimd_path_bytes_have_traversal(path: &[u8]) -> bool {
    path.split(|byte| *byte == b'/').any(|segment| {
        let lowercase = segment.to_ascii_lowercase();
        is_dot_segment(&lowercase) || contains_encoded_path_separator(&lowercase)
    })
}

fn is_dot_segment(segment: &[u8]) -> bool {
    (segment.len() == 1 && segment[0] == b'.')
        || (segment.len() == 2 && segment[0] == b'.' && segment[1] == b'.')
}

fn contains_encoded_path_separator(segment: &[u8]) -> bool {
    segment.windows(3).any(|window| {
        window[0] == b'%'
            && (window[1..].eq_ignore_ascii_case(b"2f") || window[1..].eq_ignore_ascii_case(b"5c"))
    })
}

fn percent_decode_once(input: &[u8]) -> Option<Vec<u8>> {
    let mut decoded = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        if input[index] != b'%' {
            decoded.push(input[index]);
            index += 1;
            continue;
        }
        let high = hex_value(*input.get(index + 1)?)?;
        let low = hex_value(*input.get(index + 2)?)?;
        decoded.push((high << 4) | low);
        index += 3;
    }
    Some(decoded)
}

const fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// PKCE code challenge method (always SHA-256 per RFC 7636).
pub const PKCE_METHOD_S256: &str = "S256";

/// Query parameters that the authorization endpoint reserves for the client request.
const RESERVED_AUTHORIZE_QUERY_PARAMS: &[&str] = &[
    "response_type",
    "client_id",
    "redirect_uri",
    "scope",
    "state",
    "code_challenge",
    "code_challenge_method",
];

/// Maximum percent-decoding rounds applied to CIMD path segments.
const MAX_CIMD_DECODE_ROUNDS: usize = 3;

/// Default expiration leeway in seconds when checking whether a token should be refreshed.
pub const DEFAULT_EXPIRY_LEEWAY_SECS: i64 = 30;

/// Maximum OAuth JSON response body size (256 KiB).
pub const MAX_OAUTH_RESPONSE_BYTES: usize = 256 * 1024;

/// Default RFC 8628 device flow polling interval in seconds.
const DEFAULT_DEVICE_POLL_INTERVAL_SECS: u64 = 5;

/// RFC 8628 `slow_down` increment in seconds.
const DEVICE_SLOW_DOWN_INCREMENT_SECS: u64 = 5;

/// Maximum accepted token lifetime.
const MAX_TOKEN_EXPIRES_IN_SECS: i64 = 365 * 24 * 3600;

/// Maximum accepted device-flow lifetime used for the polling deadline.
const MAX_DEVICE_FLOW_EXPIRES_IN_SECS: u64 = 3_600;

/// Maximum delay between device-flow token requests.
const MAX_DEVICE_POLL_INTERVAL_SECS: u64 = 60;

/// Minimum positive delay between device-flow token requests.
const MIN_DEVICE_POLL_INTERVAL: Duration = Duration::from_millis(1);

/// Maximum characters in device verification URLs.
const MAX_VERIFICATION_URI_CHARS: usize = 2_048;

/// Maximum characters preserved in sanitized OAuth error descriptions.
const MAX_OAUTH_ERROR_DESC_CHARS: usize = 240;

/// RFC 7636 PKCE verifier and S256 challenge pair.
///
/// The `verifier` is held in [`Zeroizing<String>`] and redacted from [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct PkceChallenge {
    /// High-entropy PKCE `code_verifier` (43..=128 URL-safe characters), zeroized on drop.
    pub verifier: Zeroizing<String>,
    /// Base64url-encoded SHA-256 `code_challenge`.
    pub challenge: String,
    /// Challenge method (`"S256"`).
    pub method: String,
}

impl fmt::Debug for PkceChallenge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PkceChallenge")
            .field("verifier", &"[REDACTED]")
            .field("challenge", &self.challenge)
            .field("method", &self.method)
            .finish()
    }
}

impl PkceChallenge {
    /// Generate a cryptographically random 32-byte PKCE verifier and its S256 challenge.
    pub fn generate() -> Self {
        let mut entropy = Zeroizing::new([0_u8; 32]);
        rand::rng().fill_bytes(&mut entropy[..]);
        let verifier = URL_SAFE_NO_PAD.encode(&entropy[..]);
        let challenge = compute_s256_challenge(&verifier);
        Self {
            verifier: Zeroizing::new(verifier),
            challenge,
            method: PKCE_METHOD_S256.to_owned(),
        }
    }

    /// Construct a PKCE challenge from an explicit verifier string (validated per RFC 7636 §4.1).
    pub fn from_verifier(verifier: impl Into<String>) -> HermesResult<Self> {
        let mut verifier = verifier.into();
        let len = verifier.len();
        if !(43..=128).contains(&len) {
            verifier.zeroize();
            return Err(HermesError::Validation(format!(
                "PKCE verifier length must be 43..=128 bytes, got {len}"
            )));
        }
        if !verifier
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~'))
        {
            verifier.zeroize();
            return Err(HermesError::Validation(
                "PKCE verifier contains characters outside RFC 7636 unreserved set".to_owned(),
            ));
        }
        let challenge = compute_s256_challenge(&verifier);
        Ok(Self {
            verifier: Zeroizing::new(verifier),
            challenge,
            method: PKCE_METHOD_S256.to_owned(),
        })
    }

    /// Access the PKCE `code_verifier` secret string.
    pub fn verifier(&self) -> &str {
        self.verifier.as_str()
    }

    /// Access the derived S256 `code_challenge`.
    pub fn challenge(&self) -> &str {
        &self.challenge
    }

    /// Access the PKCE challenge method (`"S256"`).
    pub fn method(&self) -> &str {
        &self.method
    }
}

fn compute_s256_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Configuration for an OAuth 2.0 provider.
///
/// Every endpoint URL (`authorize_url`, `token_url`, `device_authorization_url`, and
/// `redirect_uri`) is validated against [`SsrfPolicy`]. Non-loopback endpoints require
/// HTTPS; loopback redirect URIs may use HTTP independently as permitted by RFC 8252.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthConfig {
    /// Logical provider name (used to derive `SecretScope` keys, e.g. `"github"`, `"openai"`).
    pub provider: String,
    /// OAuth 2.0 authorization endpoint URL.
    pub authorize_url: String,
    /// OAuth 2.0 token endpoint URL.
    pub token_url: String,
    /// Optional RFC 8628 device authorization endpoint URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_authorization_url: Option<String>,
    /// Public OAuth client identifier.
    pub client_id: String,
    /// Requested OAuth scopes.
    #[serde(default)]
    pub scopes: Vec<String>,
    /// Optional redirect URI for authorization-code flows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redirect_uri: Option<String>,
}

impl OAuthConfig {
    /// Validate provider identifier, client ID, and all configured URLs under [`SsrfPolicy`].
    pub fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_provider_name(&self.provider)?;
        if self.client_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "OAuth client_id must not be empty".to_owned(),
            ));
        }
        validate_oauth_endpoint(&self.authorize_url, "authorize_url", allow_private, false)?;
        reject_reserved_authorize_query(&self.authorize_url)?;
        validate_oauth_endpoint(&self.token_url, "token_url", allow_private, false)?;
        if let Some(device_url) = self.device_authorization_url.as_deref() {
            validate_oauth_endpoint(device_url, "device_authorization_url", allow_private, false)?;
        }
        if let Some(redirect) = self.redirect_uri.as_deref() {
            validate_oauth_endpoint(redirect, "redirect_uri", allow_private, true)?;
        }
        Ok(())
    }
}

fn validate_oauth_endpoint(
    raw: &str,
    field: &str,
    allow_private: bool,
    rfc8252_loopback: bool,
) -> HermesResult<()> {
    let parsed = Url::parse(raw)
        .map_err(|_| HermesError::Security(format!("OAuth {field} is not a valid absolute URL")))?;
    validate_oauth_url_parts(&parsed, field)?;
    let loopback = is_loopback_url(&parsed);
    let allow_private_target = allow_private || (rfc8252_loopback && loopback);
    let url = SsrfPolicy::validate_url(raw, allow_private_target)
        .map_err(|_| HermesError::Security(format!("OAuth {field} failed SSRF validation")))?;
    let loopback_http = loopback && (allow_private || rfc8252_loopback);
    if url.scheme() != "https" && !(loopback_http && url.scheme() == "http") {
        return Err(HermesError::Validation(format!(
            "OAuth {field} must use HTTPS (or loopback HTTP when permitted)"
        )));
    }
    Ok(())
}

fn validate_oauth_url_parts(url: &Url, field: &str) -> HermesResult<()> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Security(format!(
            "OAuth {field} must not embed credentials"
        )));
    }
    if url.fragment().is_some() {
        return Err(HermesError::Security(format!(
            "OAuth {field} must not contain a URL fragment"
        )));
    }
    Ok(())
}

fn reject_reserved_authorize_query(raw: &str) -> HermesResult<()> {
    let url = Url::parse(raw)
        .map_err(|_| HermesError::Security("OAuth authorize_url is not a valid URL".to_owned()))?;
    reject_reserved_authorize_query_url(&url)
}

fn reject_reserved_authorize_query_url(url: &Url) -> HermesResult<()> {
    let Some(query) = url.query() else {
        return Ok(());
    };
    let mut decoded = query.as_bytes().to_vec();
    for _ in 0..=MAX_CIMD_DECODE_ROUNDS {
        if query_bytes_contain_reserved_parameter(&decoded) {
            return Err(HermesError::Security(
                "OAuth authorize_url must not contain reserved query parameters".to_owned(),
            ));
        }
        let Some(next) = percent_decode_once(&decoded) else {
            return Err(HermesError::Security(
                "OAuth authorize_url query contains malformed percent-encoding".to_owned(),
            ));
        };
        if next == decoded {
            return Ok(());
        }
        decoded = next;
    }
    Err(HermesError::Security(
        "OAuth authorize_url query is encoded too many times".to_owned(),
    ))
}

fn query_bytes_contain_reserved_parameter(query: &[u8]) -> bool {
    query
        .split(|byte| matches!(*byte, b'&' | b';'))
        .any(|pair| {
            let name = pair.split(|byte| *byte == b'=').next().unwrap_or_default();
            let Ok(decoded_name) = std::str::from_utf8(name) else {
                return true;
            };
            if decoded_name.chars().any(char::is_control) {
                return true;
            }
            RESERVED_AUTHORIZE_QUERY_PARAMS
                .iter()
                .any(|reserved| decoded_name.eq_ignore_ascii_case(reserved))
        })
}

fn is_loopback_url(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

/// Deadline applied to the post-DNS loopback check for a cleartext endpoint.
const CLEARTEXT_LOOPBACK_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// A token endpoint whose destination was verified for one request.
#[derive(Debug)]
enum TokenEndpoint {
    /// HTTPS endpoint handed to the shared SSRF transport, which resolves and
    /// pins it; its TLS layer authenticates the peer.
    Secure(Url),
    /// Cleartext endpoint whose every resolved address was verified loopback.
    /// The client is pinned to exactly these addresses.
    Cleartext { url: Url, addrs: Vec<SocketAddr> },
}

/// Verify the destination of a token endpoint before any form field leaves the
/// process.
///
/// A token endpoint may name its host instead of spelling an address, and a name
/// can resolve somewhere else after the config-time check: a `*.localhost`
/// label, a rewritten hosts entry, or a rebinding resolver all pass a name-only
/// test. Credential-bearing forms are therefore only sent over plain HTTP after
/// every address the host resolves to is loopback, and the client is pinned to
/// exactly those addresses, so the connection cannot be rebound between the check
/// and the send.
///
/// The request URL stays as configured: replacing its host with the verified
/// address would also replace the `Host` header, which a local OAuth server may
/// route by.
///
/// HTTPS endpoints are only parsed here: their transport authenticates the peer,
/// and the shared client still pins the SSRF-validated addresses.
async fn pin_cleartext_http_loopback(
    raw_url: &str,
    allow_private: bool,
) -> HermesResult<TokenEndpoint> {
    let parsed = Url::parse(raw_url).map_err(|_| {
        HermesError::Validation("OAuth endpoint is not a valid absolute URL".to_owned())
    })?;
    if parsed.scheme() != "http" {
        return Ok(TokenEndpoint::Secure(parsed));
    }
    if !allow_private {
        return Err(HermesError::Security(
            "OAuth cleartext HTTP endpoints require the private-target allowance".to_owned(),
        ));
    }

    let target = raw_url.to_owned();
    let resolved = tokio::time::timeout(
        CLEARTEXT_LOOPBACK_LOOKUP_TIMEOUT,
        tokio::task::spawn_blocking(move || SsrfPolicy::resolve_and_validate_url(&target, true)),
    )
    .await
    .map_err(|_| HermesError::Timeout("OAuth cleartext endpoint resolution timed out".to_owned()))?
    .map_err(|error| {
        HermesError::Protocol(format!("OAuth endpoint resolution task failed: {error}"))
    })?
    .map_err(|_| {
        HermesError::Security("OAuth cleartext endpoint failed SSRF validation".to_owned())
    })?;
    let (_, addrs) = resolved;

    let addrs = loopback_addresses(&addrs)?;
    Ok(TokenEndpoint::Cleartext { url: parsed, addrs })
}

/// The addresses a cleartext endpoint may connect to.
///
/// Every resolved address must be loopback. IPv4 is placed first because a local
/// development server usually binds `127.0.0.1` only.
fn loopback_addresses(addrs: &[SocketAddr]) -> HermesResult<Vec<SocketAddr>> {
    if addrs.is_empty() {
        return Err(HermesError::Security(
            "OAuth cleartext HTTP endpoint resolved to no address".to_owned(),
        ));
    }
    if addrs.iter().any(|address| !address.ip().is_loopback()) {
        return Err(HermesError::Security(
            "OAuth cleartext HTTP endpoint resolved outside the loopback interface".to_owned(),
        ));
    }
    let mut ordered = Vec::with_capacity(addrs.len());
    ordered.extend(addrs.iter().filter(|address| address.is_ipv4()).copied());
    ordered.extend(addrs.iter().filter(|address| address.is_ipv6()).copied());
    Ok(ordered)
}

/// Build the cleartext client for a verified loopback endpoint.
///
/// The client resolves the configured host to exactly the addresses the loopback
/// check verified, so the request keeps its `Host` header while the connection
/// itself stays on the loopback interface.
fn build_loopback_pinned_client(
    url: &Url,
    addrs: &[SocketAddr],
    timeout_secs: u64,
) -> HermesResult<reqwest::Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy();
    if let Some(Host::Domain(domain)) = url.host() {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(concat!("hermes-ecosystem/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| {
            HermesError::Protocol(format!(
                "HTTP client initialization failed: {}",
                err.without_url()
            ))
        })
}

/// Response from an RFC 8628 Device Authorization endpoint.
///
/// `device_code` is stored in [`Zeroizing<String>`] and redacted from [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct DeviceCodeResponse {
    /// Secret device verification code used to poll the token endpoint.
    pub device_code: Zeroizing<String>,
    /// Short user-facing verification code entered in the browser.
    pub user_code: String,
    /// Verification URL presented to the user.
    pub verification_uri: String,
    /// Optional verification URL with `user_code` pre-populated.
    pub verification_uri_complete: Option<String>,
    /// Lifetime of `device_code` and `user_code` in seconds.
    pub expires_in: u64,
    /// Minimum polling interval in seconds recommended by the server.
    pub interval: u64,
}

impl fmt::Debug for DeviceCodeResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceCodeResponse")
            .field("device_code", &"[REDACTED]")
            .field("user_code", &self.user_code)
            .field("verification_uri", &self.verification_uri)
            .field("verification_uri_complete", &self.verification_uri_complete)
            .field("expires_in", &self.expires_in)
            .field("interval", &self.interval)
            .finish()
    }
}

/// OAuth 2.0 token bundle with redacted [`fmt::Debug`] and zeroized token storage.
#[derive(Clone, PartialEq, Eq)]
pub struct OAuthTokenSet {
    /// Bearer access token, zeroized on drop.
    pub access_token: Zeroizing<String>,
    /// Optional refresh token, zeroized on drop.
    pub refresh_token: Option<Zeroizing<String>>,
    /// Token type reported by the authorization server (typically `"Bearer"`).
    pub token_type: String,
    /// Granted scope string, if returned.
    pub scope: Option<String>,
    /// UTC expiry instant computed from `expires_in`, if returned.
    pub expires_at: Option<OffsetDateTime>,
}

impl fmt::Debug for OAuthTokenSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OAuthTokenSet")
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("token_type", &self.token_type)
            .field("scope", &self.scope)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

impl OAuthTokenSet {
    /// Returns `true` if the token has an expiry timestamp and is expired (or within
    /// [`DEFAULT_EXPIRY_LEEWAY_SECS`] of expiry) relative to `OffsetDateTime::now_utc()`.
    pub fn is_expired(&self) -> bool {
        self.is_expired_at(OffsetDateTime::now_utc(), DEFAULT_EXPIRY_LEEWAY_SECS)
    }

    /// Deterministic expiry check relative to `now` with configurable `leeway_secs`.
    pub fn is_expired_at(&self, now: OffsetDateTime, leeway_secs: i64) -> bool {
        let Some(expires_at) = self.expires_at else {
            return false;
        };
        let Some(threshold) = now.checked_add(TimeDuration::seconds(leeway_secs.max(0))) else {
            return true;
        };
        expires_at <= threshold
    }
}

/// Prepared PKCE authorization request with CSRF `state` and verifier bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationRequest {
    /// Full provider authorize URL including PKCE `code_challenge` and CSRF `state`.
    pub url: Url,
    /// Random CSRF state token that must match the callback's `state` parameter.
    pub state: String,
    /// Associated PKCE verifier/challenge pair.
    pub pkce: PkceChallenge,
}

#[derive(Deserialize)]
struct WireDeviceCodeResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    expires_in: u64,
    #[serde(default = "default_device_interval")]
    interval: u64,
}

const fn default_device_interval() -> u64 {
    DEFAULT_DEVICE_POLL_INTERVAL_SECS
}

impl Drop for WireDeviceCodeResponse {
    fn drop(&mut self) {
        self.device_code.zeroize();
        self.user_code.zeroize();
    }
}

#[derive(Deserialize)]
struct WireTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default = "default_token_type")]
    token_type: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    expires_in: Option<i64>,
}

impl Drop for WireTokenResponse {
    fn drop(&mut self) {
        self.access_token.zeroize();
        if let Some(refresh_token) = self.refresh_token.as_mut() {
            refresh_token.zeroize();
        }
    }
}

fn default_token_type() -> String {
    "Bearer".to_owned()
}

#[derive(Deserialize)]
struct WireOAuthError {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

/// Hardened OAuth 2.0 client supporting PKCE code exchange, RFC 8628 device flows,
/// token refresh, and [`SecretScope`] persistence.
#[derive(Debug, Clone)]
pub struct OAuthClient {
    config: OAuthConfig,
    allow_private: bool,
    timeout_secs: u64,
}

impl OAuthClient {
    /// Construct an OAuth client with strict public-only SSRF enforcement (`allow_private = false`).
    pub fn new(config: OAuthConfig) -> HermesResult<Self> {
        Self::new_with_allow_private(config, false)
    }

    /// Construct an OAuth client with explicit control over private/loopback SSRF allowance
    /// (intended for loopback mock-server tests or explicitly trusted local IdPs).
    pub fn new_with_allow_private(config: OAuthConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
        })
    }

    /// Access the validated [`OAuthConfig`].
    pub fn config(&self) -> &OAuthConfig {
        &self.config
    }

    /// Build a PKCE S256 authorization URL with a fresh random CSRF `state` token.
    ///
    /// A provider URL that already carries a reserved OAuth query parameter is
    /// refused before any client-controlled parameter is appended.
    pub fn build_authorize_request(&self) -> HermesResult<AuthorizationRequest> {
        let mut url = SsrfPolicy::validate_url(&self.config.authorize_url, self.allow_private)?;
        validate_oauth_url_parts(&url, "authorize_url")?;
        reject_reserved_authorize_query_url(&url)?;
        let pkce = PkceChallenge::generate();
        let state = generate_csrf_state();

        {
            let mut query = url.query_pairs_mut();
            query.append_pair("response_type", "code");
            query.append_pair("client_id", &self.config.client_id);
            if let Some(redirect_uri) = self.config.redirect_uri.as_deref() {
                query.append_pair("redirect_uri", redirect_uri);
            }
            if !self.config.scopes.is_empty() {
                query.append_pair("scope", &self.config.scopes.join(" "));
            }
            query.append_pair("state", &state);
            query.append_pair("code_challenge", pkce.challenge());
            query.append_pair("code_challenge_method", pkce.method());
        }

        Ok(AuthorizationRequest { url, state, pkce })
    }

    /// Verify that the callback's `returned_state` matches `expected_state` in constant time.
    pub fn verify_state(expected_state: &str, returned_state: &str) -> HermesResult<()> {
        if expected_state.is_empty() || returned_state.is_empty() {
            return Err(HermesError::Security(
                "OAuth CSRF state parameter must not be empty".to_owned(),
            ));
        }
        if !Redactor::constant_time_eq(expected_state.as_bytes(), returned_state.as_bytes()) {
            return Err(HermesError::Security(
                "OAuth CSRF state mismatch - possible cross-site request forgery".to_owned(),
            ));
        }
        Ok(())
    }

    /// Exchange an authorization `code` for an [`OAuthTokenSet`] after verifying CSRF `state`.
    pub async fn exchange_code(
        &self,
        code: &str,
        expected_state: &str,
        returned_state: &str,
        pkce: &PkceChallenge,
    ) -> HermesResult<OAuthTokenSet> {
        Self::verify_state(expected_state, returned_state)?;
        if code.trim().is_empty() {
            return Err(HermesError::Validation(
                "OAuth authorization code must not be empty".to_owned(),
            ));
        }

        let mut form: Vec<(&str, &str)> = vec![
            ("grant_type", "authorization_code"),
            ("code", code),
            ("client_id", &self.config.client_id),
            ("code_verifier", pkce.verifier()),
        ];
        if let Some(redirect_uri) = self.config.redirect_uri.as_deref() {
            form.push(("redirect_uri", redirect_uri));
        }

        let (status, body) = self.post_form(&self.config.token_url, &form).await?;
        parse_token_response(status, &body, None, &[code, pkce.verifier()])
    }

    /// Initiate an RFC 8628 Device Authorization flow and return the user/device code bundle.
    pub async fn start_device_flow(&self) -> HermesResult<DeviceCodeResponse> {
        let Some(device_url) = self.config.device_authorization_url.as_deref() else {
            return Err(HermesError::Config(format!(
                "OAuth provider '{}' has no device_authorization_url configured",
                self.config.provider
            )));
        };

        let scope_str = self.config.scopes.join(" ");
        let mut form: Vec<(&str, &str)> = vec![("client_id", &self.config.client_id)];
        if !scope_str.is_empty() {
            form.push(("scope", &scope_str));
        }

        let (status, body) = self.post_form(device_url, &form).await?;
        if !status.is_success() {
            return Err(parse_oauth_error(status, &body, &[]));
        }
        let mut wire: WireDeviceCodeResponse = serde_json::from_slice(&body).map_err(|err| {
            let detail = redact_oauth_text(&err.to_string(), &[]);
            HermesError::Protocol(format!(
                "invalid OAuth device authorization response JSON: {detail}"
            ))
        })?;
        if wire.device_code.is_empty() || wire.user_code.is_empty() {
            return Err(HermesError::Protocol(
                "device authorization response missing device_code or user_code".to_owned(),
            ));
        }
        let verification_uri = validate_verification_uri(
            &wire.verification_uri,
            "verification_uri",
            self.allow_private,
        )?;
        let verification_uri_complete = wire
            .verification_uri_complete
            .as_deref()
            .map(|raw| {
                validate_verification_uri(raw, "verification_uri_complete", self.allow_private)
            })
            .transpose()?;
        let device_code = std::mem::take(&mut wire.device_code);
        let user_code = std::mem::take(&mut wire.user_code);
        Ok(DeviceCodeResponse {
            device_code: Zeroizing::new(device_code),
            user_code,
            verification_uri,
            verification_uri_complete,
            expires_in: wire.expires_in,
            interval: wire.interval.clamp(1, MAX_DEVICE_POLL_INTERVAL_SECS),
        })
    }

    /// Poll the token endpoint for an RFC 8628 device flow until a token is granted,
    /// handling `authorization_pending` and `slow_down` per RFC 8628 §3.5.
    ///
    /// Pass `poll_interval_override` (e.g. `Some(Duration::from_millis(5))`) in tests to avoid
    /// multi-second sleeps while still exercising `slow_down` backoff behavior.
    pub async fn poll_device_token(
        &self,
        device: &DeviceCodeResponse,
        max_attempts: usize,
        poll_interval_override: Option<Duration>,
    ) -> HermesResult<OAuthTokenSet> {
        self.poll_device_token_with_cancellation(device, max_attempts, poll_interval_override, None)
            .await
    }

    /// Poll a device flow while honoring an explicit cancellation watch.
    ///
    /// Cancellation interrupts both token requests and authorization backoff. Dropping
    /// the sender while its value is false leaves polling cancellation unavailable.
    pub async fn poll_device_token_with_cancellation(
        &self,
        device: &DeviceCodeResponse,
        max_attempts: usize,
        poll_interval_override: Option<Duration>,
        mut cancel: Option<tokio::sync::watch::Receiver<bool>>,
    ) -> HermesResult<OAuthTokenSet> {
        if max_attempts == 0 {
            return Err(HermesError::Validation(
                "device flow max_attempts must be >= 1".to_owned(),
            ));
        }

        let max_poll_interval = Duration::from_secs(MAX_DEVICE_POLL_INTERVAL_SECS);
        let mut interval = effective_device_poll_interval(device.interval, poll_interval_override);
        let slow_down_step = poll_interval_override.map_or_else(
            || Duration::from_secs(DEVICE_SLOW_DOWN_INCREMENT_SECS),
            |base| base.max(MIN_DEVICE_POLL_INTERVAL),
        );
        let device_lifetime =
            Duration::from_secs(device.expires_in.clamp(1, MAX_DEVICE_FLOW_EXPIRES_IN_SECS));
        let deadline = tokio::time::Instant::now()
            .checked_add(device_lifetime)
            .ok_or_else(|| {
                HermesError::Protocol("OAuth device flow expiry is out of range".to_owned())
            })?;
        let explicit_secrets = [device.device_code.as_str()];

        let form: [(&str, &str); 3] = [
            ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ("device_code", device.device_code.as_str()),
            ("client_id", &self.config.client_id),
        ];

        for attempt in 0..max_attempts {
            ensure_oauth_not_cancelled(cancel.as_ref())?;
            if tokio::time::Instant::now() >= deadline {
                return Err(HermesError::Timeout(
                    "OAuth device authorization code expired before completion".to_owned(),
                ));
            }

            let (status, body) = await_with_oauth_cancellation(
                &mut cancel,
                self.post_form(&self.config.token_url, &form),
            )
            .await??;
            ensure_oauth_not_cancelled(cancel.as_ref())?;
            if status.is_success() {
                return parse_token_response(status, &body, None, &explicit_secrets);
            }

            if let Ok(err_payload) = serde_json::from_slice::<WireOAuthError>(&body) {
                match err_payload.error.as_str() {
                    "authorization_pending" => {
                        if attempt + 1 < max_attempts {
                            wait_for_device_poll(&mut cancel, deadline, interval).await?;
                        }
                        continue;
                    }
                    "slow_down" => {
                        interval = interval
                            .saturating_add(slow_down_step)
                            .min(max_poll_interval);
                        if attempt + 1 < max_attempts {
                            wait_for_device_poll(&mut cancel, deadline, interval).await?;
                        }
                        continue;
                    }
                    "access_denied" => {
                        return Err(HermesError::Security(
                            "OAuth device authorization denied by user".to_owned(),
                        ));
                    }
                    "expired_token" => {
                        return Err(HermesError::Timeout(
                            "OAuth device authorization code expired".to_owned(),
                        ));
                    }
                    other => {
                        let code = sanitize_oauth_error_text(other, &explicit_secrets);
                        let desc =
                            err_payload
                                .error_description
                                .as_deref()
                                .map_or_default(|text| {
                                    sanitize_oauth_error_text(text, &explicit_secrets)
                                });
                        return Err(HermesError::Protocol(format!(
                            "OAuth device token error '{code}': {desc}"
                        )));
                    }
                }
            }

            return Err(HermesError::Protocol(format!(
                "OAuth device token polling failed with status {status}"
            )));
        }

        Err(HermesError::Timeout(format!(
            "OAuth device polling exhausted {max_attempts} attempts without authorization"
        )))
    }

    /// Refresh an [`OAuthTokenSet`] using its `refresh_token`.
    ///
    /// Preserves the existing `refresh_token` if the provider omits a rotated one.
    pub async fn refresh_token(&self, current: &OAuthTokenSet) -> HermesResult<OAuthTokenSet> {
        let Some(refresh) = current.refresh_token.as_ref() else {
            return Err(HermesError::Validation(format!(
                "cannot refresh OAuth token for '{}': no refresh_token present",
                self.config.provider
            )));
        };
        if refresh.is_empty() {
            return Err(HermesError::Validation(format!(
                "cannot refresh OAuth token for '{}': refresh_token is empty",
                self.config.provider
            )));
        }

        let scope_str = self.config.scopes.join(" ");
        let mut form: Vec<(&str, &str)> = vec![
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh.as_str()),
            ("client_id", &self.config.client_id),
        ];
        if !scope_str.is_empty() {
            form.push(("scope", &scope_str));
        }

        let (status, body) = self.post_form(&self.config.token_url, &form).await?;
        parse_token_response(
            status,
            &body,
            current.refresh_token.clone(),
            &[refresh.as_str()],
        )
    }

    /// Persist `tokens` for this client's provider into a profile-scoped [`SecretScope`].
    pub fn save_tokens(&self, tokens: &OAuthTokenSet, scope: &mut SecretScope) -> HermesResult<()> {
        persist_tokens(&self.config.provider, tokens, scope)
    }

    /// Load previously persisted tokens for this client's provider from [`SecretScope`].
    pub fn load_tokens(&self, scope: &SecretScope) -> HermesResult<Option<OAuthTokenSet>> {
        load_tokens(&self.config.provider, scope)
    }

    /// Remove persisted tokens for this client's provider from [`SecretScope`].
    pub fn clear_tokens(&self, scope: &mut SecretScope) -> HermesResult<()> {
        clear_tokens(&self.config.provider, scope)
    }

    /// Send one credential-bearing form to a token endpoint.
    ///
    /// The destination is verified before any form field leaves the process. A
    /// cleartext HTTP endpoint must resolve to loopback addresses only, and its
    /// client is pinned to those addresses while the request keeps its configured
    /// host; HTTPS endpoints keep the strictly validated, pinned transport.
    async fn post_form(
        &self,
        raw_url: &str,
        form: &[(&str, &str)],
    ) -> HermesResult<(reqwest::StatusCode, Zeroizing<Vec<u8>>)> {
        let explicit_secrets: Vec<&str> = form
            .iter()
            .filter(|(key, value)| {
                matches!(
                    *key,
                    "code" | "code_verifier" | "client_secret" | "device_code" | "refresh_token"
                ) && !value.trim().is_empty()
            })
            .map(|(_, value)| *value)
            .collect();
        let (url, client) = match pin_cleartext_http_loopback(raw_url, self.allow_private).await? {
            TokenEndpoint::Secure(url) => {
                resolve_and_build_client(url.as_str(), self.allow_private, self.timeout_secs)
                    .await?
            }
            TokenEndpoint::Cleartext { url, addrs } => {
                let client = build_loopback_pinned_client(&url, &addrs, self.timeout_secs)?;
                (url, client)
            }
        };
        let response = client
            .post(url)
            .header(reqwest::header::ACCEPT, "application/json")
            .form(form)
            .send()
            .await
            .map_err(|err| {
                let detail = redact_oauth_text(&err.without_url().to_string(), &explicit_secrets);
                HermesError::Protocol(format!("OAuth HTTP POST failed: {detail}"))
            })?;
        reject_redirect(&response)?;
        let status = response.status();
        let body = Zeroizing::new(read_bounded_bytes(response, MAX_OAUTH_RESPONSE_BYTES).await?);
        Ok((status, body))
    }
}

fn ensure_oauth_not_cancelled(
    cancel: Option<&tokio::sync::watch::Receiver<bool>>,
) -> HermesResult<()> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(hermes_oauth_cancelled_error())
    } else {
        Ok(())
    }
}

fn hermes_oauth_cancelled_error() -> HermesError {
    HermesError::Cancelled("OAuth device authorization cancelled by user".to_owned())
}

async fn await_with_oauth_cancellation<T>(
    cancel: &mut Option<tokio::sync::watch::Receiver<bool>>,
    future: impl Future<Output = T>,
) -> HermesResult<T> {
    tokio::pin!(future);
    loop {
        ensure_oauth_not_cancelled(cancel.as_ref())?;
        let Some(receiver) = cancel.as_mut() else {
            return Ok(future.await);
        };
        tokio::select! {
            biased;
            changed = receiver.changed() => {
                if *receiver.borrow() {
                    return Err(hermes_oauth_cancelled_error());
                }
                if changed.is_err() {
                    return Ok(future.await);
                }
            }
            result = &mut future => return Ok(result),
        }
    }
}

async fn wait_for_device_poll(
    cancel: &mut Option<tokio::sync::watch::Receiver<bool>>,
    deadline: tokio::time::Instant,
    interval: Duration,
) -> HermesResult<()> {
    let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
    if remaining.is_zero() {
        return Err(HermesError::Timeout(
            "OAuth device authorization code expired before completion".to_owned(),
        ));
    }
    await_with_oauth_cancellation(cancel, tokio::time::sleep(interval.min(remaining))).await
}

fn effective_device_poll_interval(
    device_interval_secs: u64,
    override_interval: Option<Duration>,
) -> Duration {
    override_interval
        .unwrap_or_else(|| Duration::from_secs(device_interval_secs.max(1)))
        .clamp(
            MIN_DEVICE_POLL_INTERVAL,
            Duration::from_secs(MAX_DEVICE_POLL_INTERVAL_SECS),
        )
}

/// Persist an [`OAuthTokenSet`] under provider-namespaced keys inside [`SecretScope`].
///
/// Every key and value is validated before the first mutation. Materialized token values
/// and snapshots stay in [`Zeroizing<String>`] storage, and any unexpected write failure
/// restores the previous bundle. Rollback failures are appended rather than discarded.
pub fn persist_tokens(
    provider: &str,
    tokens: &OAuthTokenSet,
    scope: &mut SecretScope,
) -> HermesResult<()> {
    persist_tokens_with_setter(provider, tokens, scope, |scope, key, value| {
        scope.set(key, value)
    })
}

fn persist_tokens_with_setter<F>(
    provider: &str,
    tokens: &OAuthTokenSet,
    scope: &mut SecretScope,
    mut set_token: F,
) -> HermesResult<()>
where
    F: FnMut(&mut SecretScope, &str, &str) -> HermesResult<()>,
{
    let prefix = provider_env_prefix(provider)?;
    let expires_at = tokens
        .expires_at
        .map(|expires_at| {
            expires_at
                .format(&Rfc3339)
                .map(|value| value.replacen('Z', "+00:00", 1))
                .map_err(|error| {
                    HermesError::Config(format!("OAuth expiry timestamp is out of range: {error}"))
                })
        })
        .transpose()?;
    let updates: [(String, Option<Zeroizing<String>>); 5] = [
        (
            format!("{prefix}_ACCESS_TOKEN"),
            Some(Zeroizing::new(tokens.access_token.as_str().to_owned())),
        ),
        (
            format!("{prefix}_TOKEN_TYPE"),
            Some(Zeroizing::new(tokens.token_type.clone())),
        ),
        (
            format!("{prefix}_REFRESH_TOKEN"),
            tokens
                .refresh_token
                .as_ref()
                .map(|refresh| Zeroizing::new(refresh.as_str().to_owned())),
        ),
        (
            format!("{prefix}_SCOPE"),
            tokens
                .scope
                .as_ref()
                .map(|scope| Zeroizing::new(scope.clone())),
        ),
        (
            format!("{prefix}_EXPIRES_AT"),
            expires_at.map(Zeroizing::new),
        ),
    ];

    for (key, value) in &updates {
        validate_token_storage_key(key)?;
        if let Some(value) = value.as_ref() {
            validate_token_storage_value(key, value.as_str())?;
        }
    }

    let snapshot: Vec<TokenScopeSnapshot> = updates
        .iter()
        .map(|(key, _)| TokenScopeSnapshot {
            key: key.clone(),
            value: scope.get_respecting_empty(key),
        })
        .collect();

    for (key, value) in &updates {
        let result = if let Some(value) = value.as_ref() {
            set_token(scope, key.as_str(), value.as_str())
        } else {
            scope.remove(key.as_str());
            Ok(())
        };
        if let Err(error) = result {
            let rollback_errors = restore_token_scope(scope, &snapshot);
            return Err(append_rollback_errors(error, &rollback_errors));
        }
    }
    Ok(())
}

struct TokenScopeSnapshot {
    key: String,
    value: Option<Zeroizing<String>>,
}

fn validate_token_storage_key(key: &str) -> HermesResult<()> {
    if key.is_empty()
        || !key
            .bytes()
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_')
    {
        return Err(HermesError::Config(format!(
            "invalid OAuth token storage key '{key}'"
        )));
    }
    Ok(())
}

fn validate_token_storage_value(key: &str, value: &str) -> HermesResult<()> {
    if value.contains('\0') {
        return Err(HermesError::Validation(format!(
            "OAuth token value for '{key}' must not contain NUL bytes"
        )));
    }
    Ok(())
}

fn restore_token_scope(
    scope: &mut SecretScope,
    snapshot: &[TokenScopeSnapshot],
) -> Vec<HermesError> {
    let mut errors = Vec::new();
    for entry in snapshot {
        match entry.value.as_ref() {
            Some(value) => {
                if let Err(error) = scope.set(entry.key.as_str(), value.as_str()) {
                    errors.push(error);
                }
            }
            None => {
                // `SecretScope::remove` is infallible; only restoration writes can fail.
                let _ = scope.remove(entry.key.as_str());
            }
        }
    }
    errors
}

fn append_rollback_errors(error: HermesError, rollback_errors: &[HermesError]) -> HermesError {
    if rollback_errors.is_empty() {
        return error;
    }
    let details = rollback_errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ");
    let suffix = format!("; token persistence rollback failed: {details}");
    match error {
        HermesError::Config(message) => HermesError::Config(format!("{message}{suffix}")),
        HermesError::Io(source) => HermesError::Io(std::io::Error::new(
            source.kind(),
            format!("{source}{suffix}"),
        )),
        HermesError::Serialization(message) => {
            HermesError::Serialization(format!("{message}{suffix}"))
        }
        HermesError::NotFound(message) => HermesError::NotFound(format!("{message}{suffix}")),
        HermesError::Security(message) => HermesError::Security(format!("{message}{suffix}")),
        HermesError::Provider(message) => HermesError::Provider(format!("{message}{suffix}")),
        HermesError::Tool(message) => HermesError::Tool(format!("{message}{suffix}")),
        HermesError::Storage(message) => HermesError::Storage(format!("{message}{suffix}")),
        HermesError::Conflict(message) => HermesError::Conflict(format!("{message}{suffix}")),
        HermesError::Protocol(message) => HermesError::Protocol(format!("{message}{suffix}")),
        HermesError::Validation(message) => HermesError::Validation(format!("{message}{suffix}")),
        HermesError::Cancelled(message) => HermesError::Cancelled(format!("{message}{suffix}")),
        HermesError::Timeout(message) => HermesError::Timeout(format!("{message}{suffix}")),
    }
}

/// Load a provider's [`OAuthTokenSet`] from [`SecretScope`], returning `None` if absent.
pub fn load_tokens(provider: &str, scope: &SecretScope) -> HermesResult<Option<OAuthTokenSet>> {
    let prefix = provider_env_prefix(provider)?;
    let Some(access_token) = scope.get(&format!("{prefix}_ACCESS_TOKEN")) else {
        return Ok(None);
    };
    let refresh_token = scope.get(&format!("{prefix}_REFRESH_TOKEN"));
    let token_type = scope
        .get(&format!("{prefix}_TOKEN_TYPE"))
        .map_or_else(default_token_type, |val| val.as_str().to_owned());
    let granted_scope = scope
        .get(&format!("{prefix}_SCOPE"))
        .map(|val| val.as_str().to_owned());
    let expires_at = match scope.get(&format!("{prefix}_EXPIRES_AT")) {
        Some(raw) => {
            let parsed = OffsetDateTime::parse(raw.as_str(), &Rfc3339).map_err(|err| {
                HermesError::Config(format!(
                    "invalid stored OAuth expiry timestamp for '{provider}': {err}"
                ))
            })?;
            Some(parsed.to_offset(UtcOffset::UTC))
        }
        None => None,
    };

    Ok(Some(OAuthTokenSet {
        access_token,
        refresh_token,
        token_type,
        scope: granted_scope,
        expires_at,
    }))
}

/// Remove all stored OAuth keys for `provider` from [`SecretScope`].
pub fn clear_tokens(provider: &str, scope: &mut SecretScope) -> HermesResult<()> {
    let prefix = provider_env_prefix(provider)?;
    for suffix in [
        "ACCESS_TOKEN",
        "REFRESH_TOKEN",
        "TOKEN_TYPE",
        "SCOPE",
        "EXPIRES_AT",
    ] {
        scope.remove(&format!("{prefix}_{suffix}"));
    }
    Ok(())
}

fn parse_token_response(
    status: reqwest::StatusCode,
    body: &[u8],
    fallback_refresh: Option<Zeroizing<String>>,
    explicit_secrets: &[&str],
) -> HermesResult<OAuthTokenSet> {
    if !status.is_success() {
        return Err(parse_oauth_error(status, body, explicit_secrets));
    }
    let mut wire: WireTokenResponse = serde_json::from_slice(body).map_err(|err| {
        let detail = redact_oauth_text(&err.to_string(), explicit_secrets);
        HermesError::Protocol(format!("invalid OAuth token response JSON: {detail}"))
    })?;
    if wire.access_token.trim().is_empty() {
        return Err(HermesError::Protocol(
            "OAuth token response contained an empty access_token".to_owned(),
        ));
    }
    let expires_at = wire.expires_in.map(token_expiry).transpose()?;
    let access_token = std::mem::take(&mut wire.access_token);
    let refresh_token = std::mem::take(&mut wire.refresh_token)
        .filter(|tok| !tok.is_empty())
        .map(Zeroizing::new)
        .or(fallback_refresh);
    let token_type = std::mem::take(&mut wire.token_type);
    let scope = std::mem::take(&mut wire.scope);

    Ok(OAuthTokenSet {
        access_token: Zeroizing::new(access_token),
        refresh_token,
        token_type,
        scope,
        expires_at,
    })
}

fn token_expiry(secs: i64) -> HermesResult<OffsetDateTime> {
    if !(1..=MAX_TOKEN_EXPIRES_IN_SECS).contains(&secs) {
        return Err(HermesError::Protocol(format!(
            "OAuth token response expires_in must be 1..={MAX_TOKEN_EXPIRES_IN_SECS} seconds"
        )));
    }
    OffsetDateTime::now_utc()
        .checked_add(TimeDuration::seconds(secs))
        .ok_or_else(|| {
            HermesError::Protocol("OAuth token response expiry is out of range".to_owned())
        })
}

fn redact_oauth_text(raw: &str, explicit_secrets: &[&str]) -> String {
    let mut scrubbed = raw.to_owned();
    for &secret in explicit_secrets {
        if !secret.trim().is_empty() {
            scrubbed = scrubbed.replace(secret, "[REDACTED]");
        }
    }
    Redactor::redact_text(&scrubbed, None)
}

fn sanitize_oauth_error_text(raw: &str, explicit_secrets: &[&str]) -> String {
    let redacted = redact_oauth_text(raw, explicit_secrets);
    truncate_head_tail(&redacted, MAX_OAUTH_ERROR_DESC_CHARS)
}

fn parse_oauth_error(
    status: reqwest::StatusCode,
    body: &[u8],
    explicit_secrets: &[&str],
) -> HermesError {
    if let Ok(err) = serde_json::from_slice::<WireOAuthError>(body) {
        let code = sanitize_oauth_error_text(&err.error, explicit_secrets);
        let desc = err
            .error_description
            .as_deref()
            .map_or_default(|text| sanitize_oauth_error_text(text, explicit_secrets));
        return HermesError::Protocol(format!("OAuth endpoint error ({status}) '{code}': {desc}"));
    }
    HermesError::Protocol(format!("OAuth endpoint returned HTTP {status}"))
}

fn validate_verification_uri(raw: &str, field: &str, allow_private: bool) -> HermesResult<String> {
    if raw.is_empty() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not be empty"
        )));
    }
    if raw.chars().count() > MAX_VERIFICATION_URI_CHARS {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} exceeds {MAX_VERIFICATION_URI_CHARS} characters"
        )));
    }
    if raw
        .chars()
        .any(|character| character.is_whitespace() || character.is_control())
    {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not contain whitespace or control characters"
        )));
    }
    let url = SsrfPolicy::validate_url(raw, allow_private)
        .map_err(|_| HermesError::Protocol(format!("OAuth {field} failed SSRF validation")))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must not embed credentials"
        )));
    }
    let loopback = is_loopback_url(&url);
    let valid_scheme =
        url.scheme() == "https" || (allow_private && loopback && url.scheme() == "http");
    if !valid_scheme || url.host().is_none() {
        return Err(HermesError::Protocol(format!(
            "OAuth {field} must use HTTPS (or loopback HTTP when explicitly allowed)"
        )));
    }
    Ok(url.to_string())
}

fn generate_csrf_state() -> String {
    let mut bytes = Zeroizing::new([0_u8; 32]);
    rand::rng().fill_bytes(&mut bytes[..]);
    URL_SAFE_NO_PAD.encode(&bytes[..])
}

fn validate_provider_name(provider: &str) -> HermesResult<()> {
    if provider.is_empty() || provider.len() > 48 {
        return Err(HermesError::Validation(format!(
            "OAuth provider name '{provider}' must be 1..=48 characters"
        )));
    }
    if !provider
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(HermesError::Validation(format!(
            "invalid OAuth provider name '{provider}': only [A-Za-z0-9_-] allowed"
        )));
    }
    Ok(())
}

fn provider_env_prefix(provider: &str) -> HermesResult<String> {
    validate_provider_name(provider)?;
    let normalized: String = provider
        .bytes()
        .map(|b| {
            if b == b'-' {
                '_'
            } else {
                char::from(b).to_ascii_uppercase()
            }
        })
        .collect();
    if provider
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        return Ok(format!("HERMES_OAUTH_{normalized}"));
    }
    let digest = Sha256::digest(provider.as_bytes());
    let suffix = hex::encode_upper(&digest[..4]);
    Ok(format!("HERMES_OAUTH_{normalized}_{suffix}"))
}

/// Maximum accepted MCP gateway public base URL length.
pub const MAX_MCP_PUBLIC_BASE_URL_BYTES: usize = 4_096;

/// Maximum accepted MCP server name length used in a callback path.
pub const MAX_MCP_CALLBACK_SERVER_NAME_BYTES: usize = 255;

/// Detail recorded when an unfinished MCP browser sign-in reaches its deadline.
pub const SIGN_IN_UNFINISHED: &str = "The sign-in was not finished in time.";

/// Connector refusal code, machine reason, and safe display message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnectorRefusal {
    /// Wire error code.
    pub code: u16,
    /// Stable machine-readable reason.
    pub reason: &'static str,
    /// Safe display message without callback parameters.
    pub message: &'static str,
}

/// Refusal returned when a row cannot supply another sign-in link.
pub const SIGN_IN_REFUSED: ConnectorRefusal = ConnectorRefusal {
    code: 4002,
    reason: "REISSUE_REFUSED",
    message: "This card is not waiting for a sign-in.",
};

/// Refusal returned when neither a client listener nor a public route exists.
pub const NO_PUBLIC_ADDRESS: ConnectorRefusal = ConnectorRefusal {
    code: 4002,
    reason: "NO_PUBLIC_ADDRESS",
    message: "This gateway has no public address a browser on another device can return to.",
};

/// Refusal returned for an invalid client redirect or public address.
pub const INVALID_SIGN_IN_PARAMS: ConnectorRefusal = ConnectorRefusal {
    code: 4000,
    reason: "INVALID_PARAMS",
    message: "Connector parameters are invalid.",
};

fn validate_mcp_server_name(server_name: &str) -> HermesResult<()> {
    if server_name.is_empty()
        || server_name == "."
        || server_name == ".."
        || server_name.len() > MAX_MCP_CALLBACK_SERVER_NAME_BYTES
        || server_name.trim() != server_name
        || server_name.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "MCP callback server name must be 1..=255 non-control bytes without surrounding whitespace"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Whether a cleartext HTTP target may name a browser-reachable gateway base.
///
/// Loopback targets are always allowed. With the private-target allowance, an
/// IP literal that only that allowance admits (RFC 1918 and other reserved
/// non-routable ranges) is allowed too; a DNS name or a publicly routable
/// address is never allowed in plaintext.
fn cleartext_target_allowed(url: &Url, allow_private: bool, loopback: bool) -> bool {
    if loopback {
        return true;
    }
    if !allow_private {
        return false;
    }
    let address = match url.host() {
        Some(Host::Ipv4(ip)) => IpAddr::V4(ip),
        Some(Host::Ipv6(ip)) => IpAddr::V6(ip),
        Some(Host::Domain(_)) | None => return false,
    };
    is_private_cleartext_ip(address)
}

/// Whether `ip` is a strict positive private or non-routable cleartext target.
///
/// Only RFC 1918 IPv4, RFC 6598 CGNAT IPv4, and RFC 4193 IPv6 Unique Local
/// Addresses qualify. IPv4-mapped, compatible, translated, NAT64, 6to4, Teredo,
/// link-local, multicast, and unspecified addresses are explicitly excluded.
fn is_private_cleartext_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_private() || (v4.octets()[0] == 100 && (v4.octets()[1] & 0xc0) == 64) // RFC 6598 CGNAT 100.64.0.0/10
        }
        IpAddr::V6(v6) => {
            // ONLY RFC 4193 Unique Local Addresses (fc00::/7).
            // Explicitly excludes IPv4-mapped/compatible/translated, NAT64, 6to4, Teredo, link-local, multicast, unspecified.
            (v6.segments()[0] & 0xfe00) == 0xfc00
        }
    }
}

/// Validate a browser-reachable MCP gateway base address.
///
/// This is the lexical, pre-DNS check: it parses and validates the address
/// without resolving its host. Callers that perform live requests or follow
/// redirects MUST additionally call [`resolve_and_validate_mcp_public_base`],
/// which re-validates the URL against the addresses its host actually resolves
/// to and refuses a rebinding answer.
///
/// Only absolute HTTP or HTTPS addresses with no credentials, query, fragment,
/// traversal, or encoded path separator are accepted. HTTPS is mandatory for
/// every host that is not loopback, including plain DNS names when private
/// targets were explicitly allowed. Plaintext HTTP is limited to loopback
/// targets, or to private-network IP literals under that same allowance.
pub fn validate_mcp_public_base(raw: &str, allow_private: bool) -> HermesResult<Url> {
    if raw.is_empty()
        || raw.len() > MAX_MCP_PUBLIC_BASE_URL_BYTES
        || raw.chars().any(|character| {
            character.is_control() || character.is_whitespace() || character == '\\'
        })
    {
        return Err(HermesError::Validation(
            "MCP gateway public address must be a nonempty URL without whitespace or backslashes"
                .to_owned(),
        ));
    }
    let parsed = Url::parse(raw).map_err(|_| {
        HermesError::Validation("MCP gateway public address must be an absolute URL".to_owned())
    })?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || cimd_url_has_traversal(raw)
    {
        return Err(HermesError::Security(
            "MCP gateway public address has an unsafe scheme, authority, or path".to_owned(),
        ));
    }
    let loopback = is_loopback_url(&parsed);
    if parsed.scheme() == "http" && !cleartext_target_allowed(&parsed, allow_private, loopback) {
        return Err(HermesError::Security(
            "MCP gateway public address requires HTTPS outside the allowed local targets"
                .to_owned(),
        ));
    }
    SsrfPolicy::validate_url(raw, allow_private || loopback).map_err(|_| {
        HermesError::Security("MCP gateway public address failed SSRF validation".to_owned())
    })?;
    Ok(parsed)
}

/// Validate a browser-reachable MCP gateway base address against DNS.
///
/// The lexical [`validate_mcp_public_base`] check runs first, then the host is
/// resolved and every resolved address is checked under the SSRF policy: a
/// name that resolves to cloud-metadata addresses (or to nothing) is refused,
/// and unless private targets were allowed, a loopback or private answer is
/// refused too. Loopback literals keep the same plaintext exception the lexical
/// check grants them. Callers that only build or compare URLs may use
/// [`validate_mcp_public_base`]; callers that connect, fetch, or redirect MUST
/// use this function.
pub async fn resolve_and_validate_mcp_public_base(
    raw: &str,
    allow_private: bool,
) -> HermesResult<Url> {
    let url = validate_mcp_public_base(raw, allow_private)?;
    let loopback = is_loopback_url(&url);
    let target = raw.to_owned();
    let (url, addrs) = tokio::task::spawn_blocking(move || {
        SsrfPolicy::resolve_and_validate_url(&target, allow_private || loopback)
    })
    .await
    .map_err(|error| {
        HermesError::Protocol(format!(
            "MCP gateway address resolution task failed: {error}"
        ))
    })?
    .map_err(|_| {
        HermesError::Security("MCP gateway public address failed SSRF validation".to_owned())
    })?;
    if loopback && !allow_private && addrs.iter().any(|addr| !addr.ip().is_loopback()) {
        return Err(HermesError::Security(
            "MCP gateway loopback host resolved outside the loopback interface".to_owned(),
        ));
    }
    Ok(url)
}

/// Build the public OAuth callback for one MCP server name.
pub fn mcp_public_callback_url(
    public_base: &str,
    server_name: &str,
    allow_private: bool,
) -> HermesResult<String> {
    validate_mcp_server_name(server_name)?;
    let mut url = validate_mcp_public_base(public_base, allow_private)?;
    {
        let mut segments = url.path_segments_mut().map_err(|()| {
            HermesError::Validation(
                "MCP gateway public address cannot carry a callback path".to_owned(),
            )
        })?;
        segments
            .pop_if_empty()
            .extend(["api", "mcp", "oauth", "callback"])
            .push(server_name);
    }
    Ok(url.into())
}

/// Where the OAuth callback should arrive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpCallbackReceiver {
    /// The redirect is delivered to another process or client listener.
    None,
    /// The MCP backend must start a temporary loopback receiver.
    StartLoopback,
}

/// Callback choice for one MCP OAuth attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpOAuthRedirectPlan {
    /// Redirect sent to the authorization server. `None` means the temporary
    /// loopback listener will supply it after binding.
    pub redirect_uri: Option<String>,
    /// Receiver that the backend must create.
    pub receiver: McpCallbackReceiver,
    /// Whether the caller may add loopback-over-SSH setup guidance.
    pub include_ssh_detail: bool,
}

/// Existing MCP callback configuration.
#[derive(Debug, Clone, Copy, Default)]
pub struct McpOAuthRedirectConfig<'a> {
    /// Explicit pinned loopback callback, which takes precedence over all others.
    pub pinned_redirect_uri: Option<&'a str>,
    /// Explicit configured callback used instead of a derived public callback.
    pub configured_redirect_uri: Option<&'a str>,
}

fn canonical_loopback_redirect(raw: &str) -> HermesResult<String> {
    crate::plugin_sdk_core_parity::validate_loopback_redirect_uri(raw)
        .map(|redirect| redirect.as_string())
        .map_err(|_| {
            HermesError::Validation(
                "MCP client redirect must be a canonical loopback URI with an explicit port and path"
                    .to_owned(),
            )
        })
}

/// Choose a client, public-gateway, pinned, or temporary-loopback OAuth redirect.
pub fn choose_mcp_oauth_redirect(
    config: McpOAuthRedirectConfig<'_>,
    server_name: &str,
    client_redirect_uri: Option<&str>,
    public_base: Option<&str>,
    allow_private: bool,
) -> HermesResult<McpOAuthRedirectPlan> {
    if let Some(pinned) = config.pinned_redirect_uri {
        return Ok(McpOAuthRedirectPlan {
            redirect_uri: Some(canonical_loopback_redirect(pinned)?),
            receiver: McpCallbackReceiver::None,
            include_ssh_detail: true,
        });
    }
    if let Some(client) = client_redirect_uri {
        return Ok(McpOAuthRedirectPlan {
            redirect_uri: Some(canonical_loopback_redirect(client)?),
            receiver: McpCallbackReceiver::None,
            include_ssh_detail: false,
        });
    }
    if let Some(base) = public_base.filter(|base| !base.is_empty()) {
        let redirect_uri = match config.configured_redirect_uri {
            Some(configured) => {
                validate_oauth_endpoint(configured, "redirect_uri", allow_private, true)?;
                Url::parse(configured)
                    .map_err(|_| {
                        HermesError::Validation(
                            "MCP configured redirect is not a valid URL".to_owned(),
                        )
                    })?
                    .into()
            }
            None => mcp_public_callback_url(base, server_name, allow_private)?,
        };
        return Ok(McpOAuthRedirectPlan {
            redirect_uri: Some(redirect_uri),
            receiver: McpCallbackReceiver::None,
            include_ssh_detail: false,
        });
    }
    validate_mcp_server_name(server_name)?;
    Ok(McpOAuthRedirectPlan {
        redirect_uri: None,
        receiver: McpCallbackReceiver::StartLoopback,
        include_ssh_detail: true,
    })
}

/// Select the validated browser base supplied by a relay or derived locally.
pub fn socket_browser_base(
    relayed_base: Option<&str>,
    request_base: Option<&str>,
    allow_private: bool,
) -> HermesResult<Option<String>> {
    let Some(raw) = relayed_base
        .or(request_base)
        .filter(|base| !base.is_empty())
    else {
        return Ok(None);
    };
    let url = validate_mcp_public_base(raw, allow_private)?;
    Ok(Some(url.as_str().trim_end_matches('/').to_owned()))
}

/// Lifecycle state of a tracked card OAuth session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpOAuthSessionStatus {
    /// Waiting for the browser authorization redirect.
    AuthorizationRequired,
    /// Authorization finished successfully.
    Completed,
    /// Authorization failed.
    Failed,
    /// Authorization was cancelled.
    Cancelled,
}

/// How long a pending MCP OAuth flow may wait for its browser redirect.
///
/// Matches the upstream connector operation deadline: as long as a connect
/// link lives, a slow authorization settles connected rather than failed.
pub const MAX_OAUTH_SESSION_TTL: Duration = Duration::from_secs(600);

/// Maximum number of MCP OAuth flows the registry tracks at once.
///
/// Expired flows are evicted first; once the registry is still full, the
/// oldest flow is dropped, so its callback state can never match again.
pub const MAX_OAUTH_SESSIONS: usize = 256;

/// MCP OAuth flow registered by one chat session.
#[derive(Clone, PartialEq, Eq)]
pub struct McpOAuthSession {
    flow_id: String,
    session_id: String,
    server_name: String,
    state: Zeroizing<String>,
    status: McpOAuthSessionStatus,
    expires_at: Instant,
}

impl fmt::Debug for McpOAuthSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpOAuthSession")
            .field("flow_id", &self.flow_id)
            .field("session_id", &self.session_id)
            .field("server_name", &self.server_name)
            .field("state", &"[REDACTED]")
            .field("status", &self.status)
            .field("expires_at", &self.expires_at)
            .finish()
    }
}

impl McpOAuthSession {
    /// Register a newly validated pending flow with the default deadline.
    pub fn new(
        flow_id: impl Into<String>,
        session_id: impl Into<String>,
        server_name: impl Into<String>,
        state: impl Into<String>,
    ) -> HermesResult<Self> {
        Self::new_expiring(
            flow_id,
            session_id,
            server_name,
            state,
            Instant::now() + MAX_OAUTH_SESSION_TTL,
        )
    }

    /// Register a newly validated pending flow with an explicit deadline.
    pub fn new_expiring(
        flow_id: impl Into<String>,
        session_id: impl Into<String>,
        server_name: impl Into<String>,
        state: impl Into<String>,
        expires_at: Instant,
    ) -> HermesResult<Self> {
        let flow_id = flow_id.into();
        let session_id = session_id.into();
        let server_name = server_name.into();
        let state = state.into();
        if flow_id.trim().is_empty() || session_id.trim().is_empty() || state.is_empty() {
            return Err(HermesError::Validation(
                "MCP OAuth flow id, session id, and state must not be empty".to_owned(),
            ));
        }
        validate_mcp_server_name(&server_name)?;
        let expires_at = Instant::now()
            .checked_add(MAX_OAUTH_SESSION_TTL)
            .map_or(expires_at, |max| expires_at.min(max));
        Ok(Self {
            flow_id,
            session_id,
            server_name,
            state: Zeroizing::new(state),
            status: McpOAuthSessionStatus::AuthorizationRequired,
            expires_at,
        })
    }

    /// Flow identifier used by polling and callback methods.
    #[must_use]
    pub fn flow_id(&self) -> &str {
        &self.flow_id
    }

    /// Owning chat session identifier.
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// MCP server name.
    #[must_use]
    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    /// Current lifecycle state.
    #[must_use]
    pub const fn status(&self) -> McpOAuthSessionStatus {
        self.status
    }

    /// Update the flow state after polling or cancellation.
    pub fn set_status(&mut self, status: McpOAuthSessionStatus) {
        self.status = status;
    }

    /// Deadline after which the flow no longer accepts its callback.
    #[must_use]
    pub const fn expires_at(&self) -> Instant {
        self.expires_at
    }

    /// Whether the flow is past its deadline at `now`.
    #[must_use]
    pub fn is_expired(&self, now: Instant) -> bool {
        self.expires_at <= now
    }

    /// Compare callback state without early-exit equality.
    #[must_use]
    pub fn state_matches(&self, candidate: &str) -> bool {
        Redactor::constant_time_eq(self.state.as_bytes(), candidate.as_bytes())
    }
}

/// Insertion-ordered registry of MCP card OAuth sessions.
///
/// The registry is bounded: it holds at most [`MAX_OAUTH_SESSIONS`] flows,
/// evicts expired entries on insert, and removes the previous pending flow of
/// a server and session the moment a fresh flow registers for that pair, so a
/// stale callback state can never match. Callback state is consumed exactly
/// once: [`McpOAuthSessions::consume_pending_flow`] removes the flow it
/// answers, and every replay of the same state finds nothing.
#[derive(Debug, Default)]
pub struct McpOAuthSessions {
    flows: Vec<McpOAuthSession>,
}

impl McpOAuthSessions {
    /// Add a flow, replacing the same flow id without changing its order.
    ///
    /// Fails closed when the flow is already expired or when another tracked
    /// flow already holds the same callback state. Registering a fresh flow
    /// for a server and session cancels and removes that pair's previous
    /// pending flow first.
    pub fn register(&mut self, flow: McpOAuthSession) -> HermesResult<()> {
        self.register_at(flow, Instant::now())
    }

    /// [`McpOAuthSessions::register`] evaluated at an explicit instant.
    fn register_at(&mut self, flow: McpOAuthSession, now: Instant) -> HermesResult<()> {
        if flow.is_expired(now) {
            return Err(HermesError::Validation(
                "MCP OAuth flow is already past its expiry".to_owned(),
            ));
        }
        if self
            .flows
            .iter()
            .any(|other| other.flow_id != flow.flow_id && other.state_matches(flow.state.as_str()))
        {
            return Err(HermesError::Security(
                "MCP OAuth callback state is already tracked by another flow".to_owned(),
            ));
        }
        // A fresh sign-in for the same server and session cancels the earlier
        // pending flow: its callback state can never match again.
        self.flows.retain(|other| {
            !(other.flow_id != flow.flow_id
                && other.session_id == flow.session_id
                && other.server_name == flow.server_name
                && other.status == McpOAuthSessionStatus::AuthorizationRequired)
        });
        if let Some(existing) = self
            .flows
            .iter_mut()
            .find(|existing| existing.flow_id == flow.flow_id)
        {
            *existing = flow;
            return Ok(());
        }
        self.flows.retain(|existing| !existing.is_expired(now));
        while self.flows.len() >= MAX_OAUTH_SESSIONS {
            self.flows.remove(0);
        }
        self.flows.push(flow);
        Ok(())
    }

    /// Find the pending flow named by a public callback's server and state.
    #[must_use]
    pub fn pending_flow_by_state(
        &self,
        server_name: &str,
        state: Option<&str>,
    ) -> Option<&McpOAuthSession> {
        self.pending_flow_by_state_at(server_name, state, Instant::now())
    }

    /// [`McpOAuthSessions::pending_flow_by_state`] evaluated at an explicit instant.
    fn pending_flow_by_state_at(
        &self,
        server_name: &str,
        state: Option<&str>,
        now: Instant,
    ) -> Option<&McpOAuthSession> {
        let state = state.filter(|state| !state.is_empty())?;
        self.flows.iter().find(|flow| {
            !flow.is_expired(now)
                && flow.server_name == server_name
                && flow.status == McpOAuthSessionStatus::AuthorizationRequired
                && flow.state_matches(state)
        })
    }

    /// Consume the pending flow named by a public callback's server and state.
    ///
    /// The flow is removed from the registry before it is returned, so the
    /// callback state is spent exactly once: a replayed callback finds no
    /// flow and must be answered with the unknown-flow failure.
    pub fn consume_pending_flow(
        &mut self,
        server_name: &str,
        state: Option<&str>,
    ) -> Option<McpOAuthSession> {
        self.consume_pending_flow_at(server_name, state, Instant::now())
    }

    /// [`McpOAuthSessions::consume_pending_flow`] evaluated at an explicit instant.
    fn consume_pending_flow_at(
        &mut self,
        server_name: &str,
        state: Option<&str>,
        now: Instant,
    ) -> Option<McpOAuthSession> {
        let state = state.filter(|state| !state.is_empty())?;
        let index = self.flows.iter().position(|flow| {
            !flow.is_expired(now)
                && flow.server_name == server_name
                && flow.status == McpOAuthSessionStatus::AuthorizationRequired
                && flow.state_matches(state)
        })?;
        let mut flow = self.flows.remove(index);
        flow.status = McpOAuthSessionStatus::Completed;
        Some(flow)
    }
}

/// Connector row kind whose unresolved outcome is being settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectorTargetKind {
    /// MCP OAuth card row.
    Mcp,
    /// Connector row without MCP browser-sign-in semantics.
    Other,
}

/// Current state of one connector card row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectorTargetState {
    /// Waiting for setup work to start.
    Pending,
    /// Waiting for browser authorization.
    Initiated,
    /// Connected successfully.
    Connected,
    /// Ended without a connection, without a specific failure.
    NotConnected,
    /// Failed with a preserved detail.
    Failed,
}

impl ConnectorTargetState {
    fn resolved(self) -> bool {
        matches!(self, Self::Connected | Self::NotConnected | Self::Failed)
    }
}

/// Why a connector operation was settled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectorSettleReason {
    /// Browser sign-in deadline elapsed.
    Deadline,
    /// The card was interrupted.
    Interrupt,
    /// Every target resolved.
    Complete,
    /// The user cancelled the card.
    Cancelled,
}

/// State tracked for one connector target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectorTarget {
    /// Row name.
    pub name: String,
    /// Connector kind.
    pub kind: ConnectorTargetKind,
    /// Current row state.
    pub state: ConnectorTargetState,
    /// Current browser sign-in URL.
    pub connect_url: Option<String>,
    /// Row detail or failure reason.
    pub detail: String,
    /// Whether the backend still tracks work for this row.
    pub work_present: bool,
    /// Current OAuth flow id, replaced by a successful re-mint.
    pub flow_id: Option<String>,
}

impl ConnectorTarget {
    /// Construct an MCP row waiting for its first sign-in attempt.
    #[must_use]
    pub fn new_mcp(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            kind: ConnectorTargetKind::Mcp,
            state: ConnectorTargetState::Pending,
            connect_url: None,
            detail: String::new(),
            work_present: true,
            flow_id: None,
        }
    }
}

/// Fresh authorization URL produced by a sign-in attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpSignInAttempt {
    /// Authorization URL, absent when the row moved on without a link.
    pub auth_url: Option<String>,
    /// OAuth flow id for polling and callback delivery.
    pub flow_id: String,
    /// Setup detail for the row.
    pub detail: String,
}

impl McpSignInAttempt {
    /// Build an attempt whose authorization URL is validated fail-closed.
    ///
    /// The URL must be an absolute `https://` address (loopback `http://` is
    /// admitted only with the private-target allowance) with no credentials,
    /// control characters, or `javascript:`/`data:` scheme, and it must pass
    /// the SSRF policy.
    pub fn new(
        auth_url: Option<String>,
        flow_id: impl Into<String>,
        detail: impl Into<String>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let flow_id = flow_id.into();
        let detail = detail.into();
        if let Some(url) = auth_url.as_deref() {
            validate_mcp_sign_in_auth_url(url, allow_private)?;
        }
        Ok(Self {
            auth_url,
            flow_id,
            detail,
        })
    }
}

/// Validate a browser sign-in authorization URL fail-closed.
///
/// The URL may carry a query (authorization requests name their client,
/// redirect, state, and challenge there) but never credentials, a fragment,
/// control characters or CRLF, a non-HTTP(S) scheme such as `javascript:` or
/// `data:`, or a plaintext non-loopback destination.
fn validate_mcp_sign_in_auth_url(raw: &str, allow_private: bool) -> HermesResult<()> {
    if raw.is_empty()
        || raw.len() > MAX_MCP_PUBLIC_BASE_URL_BYTES
        || raw.chars().any(|character| {
            character.is_control() || character.is_whitespace() || character == '\\'
        })
    {
        return Err(HermesError::Validation(
            "MCP sign-in URL must be a nonempty URL without control characters".to_owned(),
        ));
    }
    let parsed = Url::parse(raw).map_err(|_| {
        HermesError::Validation("MCP sign-in URL is not an absolute URL".to_owned())
    })?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.fragment().is_some()
    {
        return Err(HermesError::Security(
            "MCP sign-in URL has an unsafe scheme or authority".to_owned(),
        ));
    }
    let loopback = is_loopback_url(&parsed);
    if parsed.scheme() == "http" && (!loopback || !allow_private) {
        return Err(HermesError::Security(
            "MCP sign-in URL requires HTTPS outside loopback".to_owned(),
        ));
    }
    SsrfPolicy::validate_url(raw, allow_private || loopback)
        .map_err(|_| HermesError::Security("MCP sign-in URL failed SSRF validation".to_owned()))?;
    Ok(())
}

/// Result returned only to the client that requested a sign-in link.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConnectionSignInResult {
    /// Fresh authorization URL.
    pub connect_url: Option<String>,
    /// Fresh OAuth flow id.
    pub flow_id: Option<String>,
}

/// Mutable state machine for one connector operation card.
#[derive(Debug, Default)]
pub struct ConnectionOperation {
    /// Card rows.
    pub targets: Vec<ConnectorTarget>,
    /// Whether no later operation may change the card.
    pub settled: bool,
    /// Why the card settled.
    pub settled_by: Option<ConnectorSettleReason>,
    skipped: std::collections::BTreeSet<String>,
}

impl ConnectionOperation {
    /// Mark the user's cancellation of one sign-in before settling the card.
    pub fn skip_sign_in(&mut self, name: &str) {
        self.skipped.insert(name.to_owned());
        if let Some(target) = self.targets.iter_mut().find(|target| target.name == name) {
            target.work_present = false;
        }
    }

    /// Settle every unresolved row while preserving existing failure details.
    pub fn settle(&mut self, reason: ConnectorSettleReason) {
        if self.settled {
            return;
        }
        self.settled = true;
        self.settled_by = Some(reason);
        for target in &mut self.targets {
            if !target.state.resolved() {
                if target.kind == ConnectorTargetKind::Mcp {
                    target.detail = if reason == ConnectorSettleReason::Deadline
                        && target.connect_url.is_some()
                    {
                        SIGN_IN_UNFINISHED.to_owned()
                    } else {
                        String::new()
                    };
                }
                target.state = ConnectorTargetState::NotConnected;
            }
        }
    }

    /// Interrupt the card, preserving MCP failures and their reasons.
    pub fn interrupt(&mut self, detail: &str) {
        if self.settled {
            return;
        }
        let detail = detail.to_owned();
        for target in &mut self.targets {
            if !target.state.resolved() {
                target.detail.clone_from(&detail);
                if target.kind == ConnectorTargetKind::Mcp {
                    target.state = ConnectorTargetState::Failed;
                }
            }
        }
        self.settle(ConnectorSettleReason::Interrupt);
    }

    /// Publish an initial or refreshed authorization URL on a card row.
    ///
    /// Fail-closed before any row mutation: an authorization URL that does not
    /// survive validation never lands on a card, whatever constructed the
    /// attempt.
    pub fn begin_oauth_attempt(
        &mut self,
        name: &str,
        attempt: &McpSignInAttempt,
    ) -> Result<(), ConnectorRefusal> {
        if let Some(url) = attempt.auth_url.as_deref() {
            let loopback = Url::parse(url).is_ok_and(|parsed| is_loopback_url(&parsed));
            if validate_mcp_sign_in_auth_url(url, loopback).is_err() {
                return Err(INVALID_SIGN_IN_PARAMS);
            }
        }
        let target = self
            .targets
            .iter_mut()
            .find(|target| target.name == name)
            .ok_or(SIGN_IN_REFUSED)?;
        if !matches!(
            target.state,
            ConnectorTargetState::Pending | ConnectorTargetState::Initiated
        ) {
            return Err(SIGN_IN_REFUSED);
        }
        target.state = ConnectorTargetState::Initiated;
        target.connect_url.clone_from(&attempt.auth_url);
        target.detail.clone_from(&attempt.detail);
        target.flow_id = Some(attempt.flow_id.clone());
        target.work_present = true;
        Ok(())
    }

    /// Re-mint the waiting row's sign-in URL for the asking client.
    ///
    /// `&mut self` serializes re-mints. The old tracked work is removed before
    /// invoking the backend, and a successful attempt replaces its flow id and
    /// URL atomically from the caller's perspective.
    pub fn remint_sign_in<F>(
        &mut self,
        name: &str,
        config: McpOAuthRedirectConfig<'_>,
        client_redirect_uri: Option<&str>,
        public_base: Option<&str>,
        allow_private: bool,
        start: F,
    ) -> Result<Option<ConnectionSignInResult>, ConnectorRefusal>
    where
        F: FnOnce(McpOAuthRedirectPlan) -> HermesResult<McpSignInAttempt>,
    {
        if client_redirect_uri.is_none() && public_base.is_none_or(str::is_empty) {
            return Err(NO_PUBLIC_ADDRESS);
        }
        let plan = choose_mcp_oauth_redirect(
            config,
            name,
            client_redirect_uri,
            public_base,
            allow_private,
        )
        .map_err(|_| INVALID_SIGN_IN_PARAMS)?;
        let target = self
            .targets
            .iter_mut()
            .find(|target| target.name == name)
            .ok_or(SIGN_IN_REFUSED)?;
        if self.settled
            || target.state != ConnectorTargetState::Initiated
            || !target.work_present
            || self.skipped.contains(name)
        {
            return Err(SIGN_IN_REFUSED);
        }
        target.work_present = false;
        let Ok(attempt) = start(plan) else {
            target.state = ConnectorTargetState::Failed;
            "The sign-in could not be started.".clone_into(&mut target.detail);
            return Ok(None);
        };
        self.begin_oauth_attempt(name, &attempt)?;
        if attempt.auth_url.is_some() {
            Ok(Some(ConnectionSignInResult {
                connect_url: attempt.auth_url,
                flow_id: Some(attempt.flow_id),
            }))
        } else {
            Ok(None)
        }
    }
}

/// OAuth parameters accepted by a public MCP callback route.
#[derive(Debug, Clone, Copy, Default)]
pub struct McpGatewayCallbackParams<'a> {
    /// Authorization code.
    pub code: Option<&'a str>,
    /// CSRF state. Missing state never triggers a gateway relay.
    pub state: Option<&'a str>,
    /// Authorization error code.
    pub error: Option<&'a str>,
    /// Optional issuer.
    pub iss: Option<&'a str>,
}

/// Whether a callback without a local flow should ask a gateway process.
#[must_use]
pub fn should_relay_mcp_callback(state: Option<&str>, gateway_runner_present: bool) -> bool {
    state.is_some_and(|state| !state.is_empty()) && !gateway_runner_present
}

/// Build the no-redirect gateway callback relay URL.
///
/// The origin is discovered locally and validated before any code or state is
/// added to its query. Missing state returns `Ok(None)`.
pub fn mcp_gateway_callback_url(
    api_origin: &str,
    server_name: &str,
    params: McpGatewayCallbackParams<'_>,
    allow_private: bool,
) -> HermesResult<Option<Url>> {
    if !should_relay_mcp_callback(params.state, false) {
        return Ok(None);
    }
    let mut url = Url::parse(&mcp_public_callback_url(
        api_origin,
        server_name,
        allow_private,
    )?)
    .map_err(|_| HermesError::Validation("MCP gateway callback URL is invalid".to_owned()))?;
    {
        let mut query = url.query_pairs_mut();
        for (key, value) in [
            ("code", params.code),
            ("state", params.state),
            ("error", params.error),
            ("iss", params.iss),
        ] {
            if let Some(value) = value {
                query.append_pair(key, value);
            }
        }
    }
    Ok(Some(url))
}

/// Security headers every gateway callback answer must carry.
///
/// The callback route renders status HTML only: the CSP blocks every remote
/// and embedded resource, framing is refused outright, sniffing is disabled,
/// no referrer leaks the callback parameters, and no cache may retain an
/// answer that carries an authorization code or state.
pub const CALLBACK_SECURITY_HEADERS: &[(&str, &str)] = &[
    (
        "Content-Security-Policy",
        "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src 'none'; connect-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
    ),
    ("X-Frame-Options", "DENY"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Cache-Control", "no-store"),
];

/// HTML status, body, and mandatory security headers of a gateway callback probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpGatewayCallbackAnswer {
    /// HTTP status code.
    pub status: u16,
    /// HTML response body.
    pub body: Vec<u8>,
    /// Security headers the browser response must carry.
    pub headers: &'static [(&'static str, &'static str)],
}

/// Select the first gateway response other than an unknown-flow 404.
#[must_use]
pub fn select_gateway_callback_answer(
    answers: impl IntoIterator<Item = McpGatewayCallbackAnswer>,
) -> Option<McpGatewayCallbackAnswer> {
    answers.into_iter().find(|answer| answer.status != 404)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::post;
    use axum::{Json, Router};
    use serde_json::json;

    use super::*;

    /// Build the cleartext client configuration shared by the send-time checks.
    fn cleartext_config() -> OAuthConfig {
        OAuthConfig {
            provider: "cleartext".to_owned(),
            authorize_url: "https://issuer.example/authorize".to_owned(),
            token_url: "http://127.0.0.1:1/token".to_owned(),
            device_authorization_url: None,
            client_id: "hermes-test".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        }
    }

    #[tokio::test]
    async fn cleartext_endpoints_are_pinned_only_after_a_loopback_resolution() {
        // HTTPS keeps its validated URL untouched.
        let https = pin_cleartext_http_loopback("https://issuer.example/token", true)
            .await
            .unwrap();
        let TokenEndpoint::Secure(https) = https else {
            panic!("an HTTPS endpoint must be handed to the shared transport");
        };
        assert_eq!(https.as_str(), "https://issuer.example/token");

        // A literal IPv4 loopback address is verified without a resolver, stays
        // spelled as itself, and is the only address the client may use.
        let ipv4 = pin_cleartext_http_loopback("http://127.0.0.1:8080/token", true)
            .await
            .unwrap();
        let TokenEndpoint::Cleartext { url, addrs } = ipv4 else {
            panic!("a cleartext endpoint must carry its verified addresses");
        };
        assert_eq!(url.host_str(), Some("127.0.0.1"));
        assert_eq!(url.port(), Some(8080));
        assert_eq!(url.path(), "/token");
        assert_eq!(
            addrs,
            vec![SocketAddr::new(
                std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
                8080
            )]
        );

        // IPv6 loopback is spelled in its bracketed form.
        let ipv6 = pin_cleartext_http_loopback("http://[::1]:8080/token", true)
            .await
            .unwrap();
        let TokenEndpoint::Cleartext { url, addrs } = ipv6 else {
            panic!("a cleartext endpoint must carry its verified addresses");
        };
        assert_eq!(url.host_str(), Some("[::1]"));
        assert_eq!(
            addrs,
            vec![SocketAddr::new(
                std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST),
                8080
            )]
        );

        // A cleartext endpoint whose resolved address is not loopback is
        // refused even with the private-target allowance, so an ordinary name
        // or a rebinding answer can never carry the form in plaintext.
        let error = pin_cleartext_http_loopback("http://192.0.2.9:8080/token", true)
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert!(
            error.to_string().contains("loopback"),
            "unexpected refusal: {error}"
        );

        // Cleartext is refused outright without the private-target allowance.
        let error = pin_cleartext_http_loopback("http://127.0.0.1:8080/token", false)
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
    }

    #[test]
    fn loopback_addresses_refuse_any_other_peer_and_prefer_ipv4() {
        let v4 = SocketAddr::new(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST), 8080);
        let v6 = SocketAddr::new(std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST), 8080);
        let outside = SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::new(10, 0, 0, 5)),
            8080,
        );
        assert_eq!(loopback_addresses(&[v6, v4]).unwrap(), vec![v4, v6]);

        let error = loopback_addresses(&[v4, outside]).unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        let error = loopback_addresses(&[]).unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
    }

    #[tokio::test]
    async fn cleartext_post_keeps_the_configured_host_header() {
        use std::sync::Mutex;

        let seen_host = std::sync::Arc::new(Mutex::new(None::<String>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let captured = std::sync::Arc::clone(&seen_host);
        let app = Router::new().route(
            "/token",
            post(move |headers: axum::http::HeaderMap| {
                let captured = std::sync::Arc::clone(&captured);
                async move {
                    let host = headers
                        .get(axum::http::header::HOST)
                        .and_then(|value| value.to_str().ok())
                        .map(str::to_owned);
                    *captured.lock().unwrap() = host;
                    Json(json!({"accepted": true}))
                }
            }),
        );
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // The named host resolves to loopback addresses; the connection is
        // pinned to them while the request itself still names that host.
        let client = OAuthClient::new_with_allow_private(cleartext_config(), true).unwrap();
        let url = format!("http://localhost:{port}/token");
        let (status, _body) = client
            .post_form(&url, &[("client_id", "hermes-test")])
            .await
            .unwrap();
        server.abort();

        assert_eq!(status.as_u16(), 200);
        let expected_host = format!("localhost:{port}");
        assert_eq!(
            seen_host.lock().unwrap().as_deref(),
            Some(expected_host.as_str()),
            "the cleartext request did not keep its configured host"
        );
    }

    #[tokio::test]
    async fn cleartext_post_form_refuses_a_non_loopback_endpoint_before_sending() {
        let client = OAuthClient::new_with_allow_private(cleartext_config(), true).unwrap();
        // Config validation only ever admits a loopback cleartext endpoint; the
        // request re-checks whatever URL it is asked to send to, so a
        // destination that resolves off the loopback interface is refused here
        // instead of after the form has left the process.
        let error = client
            .post_form(
                "http://192.0.2.9:8080/token",
                &[("client_id", "hermes-test")],
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
    }

    #[test]
    fn mcp_cimd_urls_accept_default_and_legacy_but_reject_lookalikes() {
        assert_eq!(
            MCP_CIMD_CLIENT_METADATA_URL,
            "https://hermesagent.com/oauth/client-metadata.json"
        );
        assert_eq!(
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL,
            "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json"
        );
        assert!(is_supported_mcp_cimd_url(MCP_CIMD_CLIENT_METADATA_URL));
        assert!(is_supported_mcp_cimd_url(
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL
        ));

        for rejected in [
            "",
            "https://hermesagent.com/oauth/client-metadata.json/",
            "https://hermesagent.com/oauth/client-metadata.json?x=1",
            "https://hermesagent.com/oauth/client-metadata.json#fragment",
            "http://hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com.evil.example/oauth/client-metadata.json",
            "https://evil-hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com@evil.example/oauth/client-metadata.json",
            "https://nousresearch.github.io.evil.example/hermes-agent/docs/oauth/client-metadata.json",
            "https://evil-nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json",
            "https://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json?x=1",
            "http://nousresearch.github.io/hermes-agent/docs/oauth/client-metadata.json",
            " https://hermesagent.com/oauth/client-metadata.json",
            "https://hermesagent.com/oauth/client-metadata.json ",
        ] {
            assert!(
                !is_supported_mcp_cimd_url(rejected),
                "{rejected:?} must not be accepted as a CIMD client_id"
            );
        }
    }

    #[test]
    fn validated_cimd_client_id_renders_without_secret_material() {
        for raw in [
            MCP_CIMD_CLIENT_METADATA_URL,
            LEGACY_MCP_CIMD_CLIENT_METADATA_URL,
            "https://client.example.com/oauth/client-metadata.json",
        ] {
            let client_id = McpCimdClientId::parse(raw).unwrap();
            assert_eq!(client_id.as_str(), raw);
            assert_eq!(client_id.to_string(), raw);
            let debug = format!("{client_id:?}");
            assert!(debug.contains("McpCimdClientId"), "{debug}");
            assert!(debug.contains(raw), "{debug}");
            assert!(!debug.contains("Bearer "), "{debug}");
            assert!(!format!("{client_id}").contains("Bearer "));
        }
        assert!(
            McpCimdClientId::parse(MCP_CIMD_CLIENT_METADATA_URL)
                .unwrap()
                .is_supported_document()
        );
        assert!(
            !McpCimdClientId::parse("https://client.example.com/oauth/client-metadata.json")
                .unwrap()
                .is_supported_document()
        );
    }

    #[test]
    fn cimd_client_id_validation_refuses_unsafe_urls_without_echoing_them() {
        for rejected in [
            "",
            "http://client.example.com/oauth/client-metadata.json",
            "http://127.0.0.1:8443/oauth/client-metadata.json",
            "ftp://client.example.com/oauth/client-metadata.json",
            "https://user:pass@client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json?tok=cimd-q77",
            "https://client.example.com/oauth/client-metadata.json#fragment",
            "https://169.254.169.254/latest/meta-data/iam/security-credentials",
            "https://metadata.google.internal/oauth/client-metadata.json",
            "https://127.0.0.1/oauth/client-metadata.json",
            "https://10.0.0.5/oauth/client-metadata.json",
            "https://[fe80::1]/oauth/client-metadata.json",
            "https://client.example.com/",
            "https://client.example.com",
            "https://client.example.com/oauth/../client-metadata.json",
            "https://client.example.com/oauth/%2e%2e/client-metadata.json",
            "https://client.example.com/oauth/.%2e/client-metadata.json",
            "https://client.example.com/oauth/%2E%2E/client-metadata.json",
            "https://client.example.com/oauth/%252e%252e/client-metadata.json",
            "https://client.example.com/oauth/%252E%252E/client-metadata.json",
            "https://client.example.com/oauth/%252e%252e%252fclient-metadata.json",
            " https://client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json ",
            "https://client.example.com/oauth/client-metadata\\json",
        ] {
            let error = McpCimdClientId::parse(rejected).unwrap_err();
            let rendered = error.to_string();
            assert!(!rendered.contains("cimd-q77"), "{rejected:?}: {rendered}");
            assert!(!rendered.contains("user:pass"), "{rejected:?}: {rendered}");
            assert!(
                !rendered.contains("client.example.com"),
                "{rejected:?}: {rendered}"
            );
        }
    }

    fn public_oauth_config() -> OAuthConfig {
        OAuthConfig {
            provider: "test".to_owned(),
            authorize_url: "https://issuer.example/authorize".to_owned(),
            token_url: "https://issuer.example/token".to_owned(),
            device_authorization_url: None,
            client_id: "client".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        }
    }

    #[test]
    fn config_requires_https_for_non_loopback_endpoints() {
        let mut config = public_oauth_config();
        for allow_private in [false, true] {
            config.token_url = "http://issuer.example/token".to_owned();
            assert!(config.validate(allow_private).is_err());

            config.token_url = "https://issuer.example/token".to_owned();
            config.authorize_url = "http://issuer.example/authorize".to_owned();
            assert!(config.validate(allow_private).is_err());

            config.authorize_url = "https://issuer.example/authorize".to_owned();
            config.device_authorization_url = Some("http://issuer.example/device".to_owned());
            assert!(config.validate(allow_private).is_err());
            config.device_authorization_url = None;
        }

        config.token_url = "http://127.0.0.1:8080/token".to_owned();
        assert!(config.validate(false).is_err());

        config.token_url = "https://issuer.example:invalid/token?secret=raw-url-secret".to_owned();
        let message = config.validate(false).unwrap_err().to_string();
        assert!(message.contains("token_url"), "{message}");
        assert!(!message.contains("raw-url-secret"), "{message}");
    }

    #[test]
    fn config_allows_rfc8252_loopback_redirects_without_private_access() {
        let mut config = public_oauth_config();
        for redirect in [
            "http://127.0.0.1:8080/cb",
            "http://[::1]:8080/cb",
            "http://localhost:8080/cb",
        ] {
            config.redirect_uri = Some(redirect.to_owned());
            assert!(config.validate(false).is_ok(), "{redirect} was rejected");
        }

        for redirect in ["http://10.0.0.1/cb", "http://169.254.169.254/cb"] {
            config.redirect_uri = Some(redirect.to_owned());
            assert!(config.validate(false).is_err(), "{redirect} passed");
        }
    }

    #[test]
    fn provider_env_prefix_preserves_simple_names_and_disambiguates_variants() {
        assert_eq!(
            provider_env_prefix("openai").unwrap(),
            "HERMES_OAUTH_OPENAI"
        );

        for (left, right) in [
            ("foo-bar", "foo_bar"),
            ("foo-bar-baz", "foo_bar_baz"),
            ("Foo", "foo"),
        ] {
            let left_prefix = provider_env_prefix(left).unwrap();
            let right_prefix = provider_env_prefix(right).unwrap();
            assert_ne!(
                left_prefix, right_prefix,
                "{left:?} and {right:?} must not share an environment prefix"
            );
            for prefix in [left_prefix, right_prefix] {
                assert!(
                    prefix
                        .bytes()
                        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
                    "invalid environment-variable character in {prefix}"
                );
            }
        }
    }

    #[test]
    fn token_response_rejects_invalid_and_extreme_expirations() {
        for expires_in in [
            i128::from(i64::MAX),
            i128::from(u64::MAX),
            i128::from(MAX_TOKEN_EXPIRES_IN_SECS) + 1,
            0,
            -1,
        ] {
            let body = format!(r#"{{"access_token":"token","expires_in":{expires_in}}}"#);
            assert!(
                parse_token_response(reqwest::StatusCode::OK, body.as_bytes(), None, &[]).is_err(),
                "expires_in={expires_in} should be rejected"
            );
        }
        assert!(
            parse_token_response(
                reqwest::StatusCode::OK,
                br#"{"access_token":"token","expires_in":3600}"#,
                None,
                &[],
            )
            .is_ok()
        );
    }

    #[test]
    fn expiry_leeway_overflow_fails_closed() {
        let tokens = OAuthTokenSet {
            access_token: Zeroizing::new("token".to_owned()),
            refresh_token: None,
            token_type: default_token_type(),
            scope: None,
            expires_at: Some(OffsetDateTime::now_utc()),
        };
        assert!(tokens.is_expired_at(OffsetDateTime::now_utc(), i64::MAX));
    }

    #[tokio::test]
    async fn device_poll_caps_a_malicious_interval_at_the_deadline() {
        async fn pending() -> impl IntoResponse {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "authorization_pending"})),
            )
        }

        let app = Router::new().route("/token", post(pending));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let config = OAuthConfig {
            provider: "interval-cap".to_owned(),
            authorize_url: format!("{base}/authorize"),
            token_url: format!("{base}/token"),
            device_authorization_url: Some(format!("{base}/device")),
            client_id: "hermes-test".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        };
        let client = OAuthClient::new_with_allow_private(config, true).unwrap();
        let device = DeviceCodeResponse {
            device_code: Zeroizing::new("device-secret".to_owned()),
            user_code: "ABCD-1234".to_owned(),
            verification_uri: "https://verify.example/device".to_owned(),
            verification_uri_complete: None,
            expires_in: 1,
            interval: u64::MAX,
        };

        let result = tokio::time::timeout(
            Duration::from_secs(2),
            client.poll_device_token(&device, 3, None),
        )
        .await
        .expect("device polling did not expire promptly");
        let error = result.unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error:?}");
    }

    #[test]
    fn verification_uris_reject_insecure_schemes_and_control_characters() {
        let invalid = [
            "javascript:alert(1)",
            "http://evil.example/device",
            "https://verify.example/device\nnext",
            "https://verify.example/device\rnext",
            "https://verify.example/device\x1bnext",
        ];
        for field in ["verification_uri", "verification_uri_complete"] {
            for allow_private in [false, true] {
                for raw in invalid {
                    assert!(
                        validate_verification_uri(raw, field, allow_private).is_err(),
                        "{raw:?} passed for {field} with allow_private={allow_private}"
                    );
                }
            }
        }
    }

    #[test]
    fn verification_uris_allow_only_explicit_loopback_http() {
        assert_eq!(
            validate_verification_uri("https://verify.example/device", "verification_uri", false)
                .unwrap(),
            "https://verify.example/device"
        );
        assert!(
            validate_verification_uri("http://127.0.0.1:4123/device", "verification_uri", true,)
                .is_ok()
        );
        assert!(
            validate_verification_uri("http://127.0.0.1:4123/device", "verification_uri", false,)
                .is_err()
        );
        assert!(
            validate_verification_uri("http://192.168.1.2/device", "verification_uri", true)
                .is_err()
        );
        assert!(
            validate_verification_uri(
                "https://user:pass@verify.example/device",
                "verification_uri",
                false,
            )
            .is_err()
        );
        let oversized = format!("https://verify.example/{}", "a".repeat(2_048));
        assert!(validate_verification_uri(&oversized, "verification_uri", false).is_err());
    }

    #[test]
    fn oauth_error_scrubs_explicit_secrets_before_truncation() {
        let refresh = "opaque-refresh-secret-123";
        let device = "opaque-device-secret-456";
        let verifier = "opaque-verifier-secret-789";
        let description = format!(
            "{refresh} {} {device} {} {verifier}",
            "A".repeat(160),
            "B".repeat(160)
        );
        let body = serde_json::to_vec(&json!({
            "error": "invalid_grant",
            "error_description": description,
        }))
        .unwrap();
        let message = parse_oauth_error(
            reqwest::StatusCode::BAD_REQUEST,
            &body,
            &[refresh, device, verifier, "", " \t"],
        )
        .to_string();
        for secret in [refresh, device, verifier] {
            assert!(!message.contains(secret), "secret leaked: {message}");
        }
        assert!(message.contains("[REDACTED]"), "{message}");

        let blank_body = br#"{"error":"invalid_grant","error_description":"plain message"}"#;
        let blank_message =
            parse_oauth_error(reqwest::StatusCode::BAD_REQUEST, blank_body, &["", " \t"])
                .to_string();
        assert!(blank_message.contains("plain message"), "{blank_message}");
    }

    #[test]
    fn pkce_and_csrf_generation_use_fresh_unreserved_entropy() {
        let first = PkceChallenge::generate();
        let second = PkceChallenge::generate();
        assert_eq!(first.verifier().len(), 43);
        assert_eq!(first.method(), PKCE_METHOD_S256);
        assert_ne!(first.verifier(), second.verifier());
        assert_eq!(first.challenge(), compute_s256_challenge(first.verifier()));
        assert!(
            first
                .verifier()
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric()
                    || matches!(byte, b'-' | b'.' | b'_' | b'~'))
        );

        let first_state = generate_csrf_state();
        let second_state = generate_csrf_state();
        assert_eq!(first_state.len(), 43);
        assert_ne!(first_state, second_state);
        assert!(
            PkceChallenge::from_verifier("too-short").is_err(),
            "short verifier was accepted"
        );
        assert!(
            PkceChallenge::from_verifier("v".repeat(43)).is_ok(),
            "valid verifier was rejected"
        );
    }

    #[test]
    fn cimd_traversal_check_decodes_repeated_percent_escaping() {
        for rejected in [
            "https://client.example.com/oauth/%252e%252e/client-metadata.json",
            "https://client.example.com/oauth/%252E%252E/client-metadata.json",
            "https://client.example.com/oauth/a%252f..%252fclient-metadata.json",
            "https://client.example.com/oauth/%252e%252e%252fclient-metadata.json",
            "https://client.example.com/oauth/%2e%2e/client-metadata.json",
            "https://client.example.com/oauth/%zz/client-metadata.json",
        ] {
            assert!(
                cimd_url_has_traversal(rejected),
                "{rejected:?} must be rejected as traversal"
            );
        }
        for accepted in [
            "https://client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/%2520/client-metadata.json",
            "https://client.example.com/oauth/client%2520metadata.json",
        ] {
            assert!(
                !cimd_url_has_traversal(accepted),
                "{accepted:?} must not be rejected as traversal"
            );
        }
    }

    #[test]
    fn oauth_endpoints_reject_userinfo_and_fragments() {
        for raw in [
            "https://user:pass@issuer.example/authorize",
            "https://issuer.example/authorize#fragment",
            "https://user@issuer.example/authorize",
        ] {
            assert!(
                validate_oauth_endpoint(raw, "authorize_url", false, false).is_err(),
                "{raw:?} passed endpoint validation"
            );
        }

        let mut config = public_oauth_config();
        config.redirect_uri = Some("https://issuer.example/callback#fragment".to_owned());
        assert!(config.validate(false).is_err());
        config.redirect_uri = Some("https://user:pass@issuer.example/callback".to_owned());
        assert!(config.validate(false).is_err());
    }

    #[test]
    fn authorize_request_rejects_prepopulated_reserved_query_parameters() {
        for reserved in RESERVED_AUTHORIZE_QUERY_PARAMS {
            for raw in [
                format!("https://issuer.example/authorize?{reserved}=attacker"),
                format!(
                    "https://issuer.example/authorize?{}=attacker",
                    reserved.to_ascii_uppercase()
                ),
            ] {
                let mut config = public_oauth_config();
                config.authorize_url = raw;
                assert!(
                    config.validate(false).is_err(),
                    "config accepted reserved parameter {reserved}"
                );
            }
        }

        for raw in [
            "https://issuer.example/authorize?%73tate=attacker",
            "https://issuer.example/authorize?%73tate=attacker&junk=%zz",
            "https://issuer.example/authorize?%72edirect_uri=https://evil.example&x=%zz",
            "https://issuer.example/authorize?tenant=acme;response_type=token",
            "https://issuer.example/authorize?Code_Challenge_Method=plain",
        ] {
            let mut config = public_oauth_config();
            config.authorize_url = raw.to_owned();
            let client = OAuthClient {
                config,
                allow_private: false,
                timeout_secs: crate::support::DEFAULT_HTTP_TIMEOUT_SECS,
            };
            assert!(
                matches!(
                    client.build_authorize_request(),
                    Err(HermesError::Security(_))
                ),
                "{raw:?} was accepted"
            );
        }

        let mut config = public_oauth_config();
        config.authorize_url = "https://issuer.example/authorize?tenant=acme".to_owned();
        let client = OAuthClient {
            config,
            allow_private: false,
            timeout_secs: crate::support::DEFAULT_HTTP_TIMEOUT_SECS,
        };
        let request = client.build_authorize_request().unwrap();
        let pairs: Vec<(String, String)> = request
            .url
            .query_pairs()
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        assert!(
            pairs
                .iter()
                .any(|(key, value)| key.as_str() == "tenant" && value.as_str() == "acme")
        );
        assert!(pairs.iter().any(|(key, _)| key.as_str() == "response_type"));
        assert!(
            pairs
                .iter()
                .any(|(key, _)| key.as_str() == "code_challenge")
        );
    }

    #[test]
    fn malformed_authorize_query_percent_encoding_fails_closed() {
        for raw in [
            "https://issuer.example/authorize?%73tate=attacker&junk=%zz",
            "https://issuer.example/authorize?%72edirect_uri=https://evil.example&x=%zz",
        ] {
            let parsed = Url::parse(raw).unwrap();
            assert!(
                matches!(
                    reject_reserved_authorize_query_url(&parsed),
                    Err(HermesError::Security(_))
                ),
                "{raw:?} bypassed reserved-parameter validation"
            );

            let mut config = public_oauth_config();
            config.authorize_url = raw.to_owned();
            assert!(
                config.validate(false).is_err(),
                "{raw:?} passed configuration validation"
            );
        }
    }

    #[test]
    fn device_poll_interval_has_a_positive_floor() {
        assert_eq!(
            effective_device_poll_interval(0, Some(Duration::ZERO)),
            MIN_DEVICE_POLL_INTERVAL
        );
        assert_eq!(
            effective_device_poll_interval(0, None),
            Duration::from_secs(1)
        );
        assert_eq!(
            effective_device_poll_interval(5, Some(Duration::from_millis(5))),
            Duration::from_millis(5)
        );
        assert_eq!(
            effective_device_poll_interval(u64::MAX, None),
            Duration::from_secs(MAX_DEVICE_POLL_INTERVAL_SECS)
        );
    }

    #[tokio::test]
    async fn device_poll_zero_override_does_not_busy_loop() {
        async fn pending() -> impl IntoResponse {
            (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": "authorization_pending"})),
            )
        }

        let app = Router::new().route("/token", post(pending));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let config = OAuthConfig {
            provider: "zero-interval".to_owned(),
            authorize_url: format!("{base}/authorize"),
            token_url: format!("{base}/token"),
            device_authorization_url: Some(format!("{base}/device")),
            client_id: "hermes-test".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        };
        let client = OAuthClient::new_with_allow_private(config, true).unwrap();
        let device = DeviceCodeResponse {
            device_code: Zeroizing::new("device-secret".to_owned()),
            user_code: "ABCD-1234".to_owned(),
            verification_uri: "https://verify.example/device".to_owned(),
            verification_uri_complete: None,
            expires_in: 60,
            interval: 0,
        };

        let started = std::time::Instant::now();
        let error = client
            .poll_device_token(&device, 3, Some(Duration::ZERO))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error:?}");
        assert!(
            started.elapsed() >= MIN_DEVICE_POLL_INTERVAL,
            "zero poll interval did not sleep"
        );
    }

    #[test]
    fn persist_tokens_is_atomic_and_clears_stale_keys() {
        let mut scope = SecretScope::in_memory();
        let expires_at = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        let original = OAuthTokenSet {
            access_token: Zeroizing::new("old-access".to_owned()),
            refresh_token: Some(Zeroizing::new("old-refresh".to_owned())),
            token_type: "Bearer".to_owned(),
            scope: Some("old-scope".to_owned()),
            expires_at: Some(expires_at),
        };
        persist_tokens("atomic", &original, &mut scope).unwrap();

        let poisoned = OAuthTokenSet {
            access_token: Zeroizing::new("new-access".to_owned()),
            refresh_token: Some(Zeroizing::new("new-refresh".to_owned())),
            token_type: "Bearer\0evil".to_owned(),
            scope: Some("new-scope".to_owned()),
            expires_at: None,
        };
        assert!(persist_tokens("atomic", &poisoned, &mut scope).is_err());
        assert_eq!(
            scope
                .get("HERMES_OAUTH_ATOMIC_ACCESS_TOKEN")
                .unwrap()
                .as_str(),
            "old-access"
        );
        assert_eq!(load_tokens("atomic", &scope).unwrap(), Some(original));

        let cleared = OAuthTokenSet {
            access_token: Zeroizing::new("fresh-access".to_owned()),
            refresh_token: None,
            token_type: "Bearer".to_owned(),
            scope: None,
            expires_at: None,
        };
        persist_tokens("atomic", &cleared, &mut scope).unwrap();
        assert_eq!(load_tokens("atomic", &scope).unwrap(), Some(cleared));
        assert!(scope.get("HERMES_OAUTH_ATOMIC_REFRESH_TOKEN").is_none());
        assert!(scope.get("HERMES_OAUTH_ATOMIC_SCOPE").is_none());
        assert!(scope.get("HERMES_OAUTH_ATOMIC_EXPIRES_AT").is_none());
    }

    #[test]
    fn persist_tokens_rolls_back_a_mid_sequence_failure() {
        let mut scope = SecretScope::in_memory();
        let expires_at = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        let original = OAuthTokenSet {
            access_token: Zeroizing::new("old-access".to_owned()),
            refresh_token: Some(Zeroizing::new("old-refresh".to_owned())),
            token_type: "Bearer".to_owned(),
            scope: Some("old-scope".to_owned()),
            expires_at: Some(expires_at),
        };
        persist_tokens("rollback", &original, &mut scope).unwrap();

        let replacement = OAuthTokenSet {
            access_token: Zeroizing::new("new-access".to_owned()),
            refresh_token: Some(Zeroizing::new("new-refresh".to_owned())),
            token_type: "Bearer".to_owned(),
            scope: Some("new-scope".to_owned()),
            expires_at: None,
        };
        let mut set_calls = 0_usize;
        let error = persist_tokens_with_setter(
            "rollback",
            &replacement,
            &mut scope,
            |scope, key, value| {
                set_calls = set_calls.saturating_add(1);
                if set_calls == 2 {
                    return Err(HermesError::Tool(
                        "injected mid-sequence token write failure".to_owned(),
                    ));
                }
                scope.set(key, value)
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("mid-sequence"), "{error:?}");
        assert_eq!(set_calls, 2);
        assert_eq!(load_tokens("rollback", &scope).unwrap(), Some(original));
    }

    #[test]
    fn rollback_failures_are_collected_and_included_in_the_primary_error() {
        let mut scope = SecretScope::in_memory();
        let snapshot = [
            TokenScopeSnapshot {
                key: "VALID_ROLLBACK_KEY".to_owned(),
                value: Some(Zeroizing::new("restored-value".to_owned())),
            },
            TokenScopeSnapshot {
                key: "INVALID KEY".to_owned(),
                value: Some(Zeroizing::new("cannot-restore".to_owned())),
            },
        ];
        let rollback_errors = restore_token_scope(&mut scope, &snapshot);
        assert_eq!(rollback_errors.len(), 1, "{rollback_errors:?}");
        assert!(
            scope
                .get("VALID_ROLLBACK_KEY")
                .is_some_and(|value| value.as_str() == "restored-value")
        );

        let error = append_rollback_errors(
            HermesError::Tool("primary token write failed".to_owned()),
            &rollback_errors,
        );
        let message = error.to_string();
        assert!(message.contains("primary token write failed"), "{message}");
        // `SecretScope::set` rejects the malformed snapshot key at the scope layer, so the
        // collected rollback detail is its key rule rather than the OAuth-specific one.
        assert!(
            message.contains("secret key must match [A-Za-z_][A-Za-z0-9_]*"),
            "{message}"
        );
        assert!(
            message.contains("token persistence rollback failed"),
            "{message}"
        );
    }

    #[test]
    fn verification_uris_enforce_ssrf_and_block_imds_even_with_allow_private() {
        for raw in [
            "https://127.0.0.1/device",
            "https://10.0.0.5/device",
            "https://192.168.1.2/device",
            "https://localhost/device",
        ] {
            assert!(
                validate_verification_uri(raw, "verification_uri", false).is_err(),
                "{raw} must be blocked when allow_private=false"
            );
        }
        for allow_private in [false, true] {
            for raw in [
                "https://169.254.169.254/latest/meta-data",
                "https://metadata.google.internal/computeMetadata/v1/",
                "https://instance-data.ec2.internal/latest",
                "https://[fe80::1]/device",
                "https://[fd00:ec2::254]/device",
            ] {
                assert!(
                    validate_verification_uri(raw, "verification_uri", allow_private).is_err(),
                    "{raw} must be blocked with allow_private={allow_private}"
                );
            }
        }
    }

    #[test]
    fn token_response_json_parse_error_redacts_explicit_secrets_and_maps_to_protocol() {
        let secret = "opaque-refresh-token-value-987654";
        let body = format!(r#"{{"access_token":"tok","expires_in":"{secret}"}}"#);
        let err = parse_token_response(reqwest::StatusCode::OK, body.as_bytes(), None, &[secret])
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err:?}");
        let rendered = err.to_string();
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }

    #[tokio::test]
    async fn device_flow_json_parse_error_redacts_secrets_and_maps_to_protocol() {
        async fn malformed_device() -> impl IntoResponse {
            (
                StatusCode::OK,
                Json(json!({
                    "device_code": "dev",
                    "user_code": "USER-1234",
                    "verification_uri": "https://verify.example/device",
                    "expires_in": "sk-deviceleaksecret1234567890abcdef"
                })),
            )
        }

        let app = Router::new().route("/device", post(malformed_device));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let base = format!("http://{addr}");
        let config = OAuthConfig {
            provider: "device-json-redact".to_owned(),
            authorize_url: format!("{base}/authorize"),
            token_url: format!("{base}/token"),
            device_authorization_url: Some(format!("{base}/device")),
            client_id: "hermes-test".to_owned(),
            scopes: Vec::new(),
            redirect_uri: None,
        };
        let client = OAuthClient::new_with_allow_private(config, true).unwrap();
        let err = client.start_device_flow().await.unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err:?}");
        let rendered = err.to_string();
        assert!(!rendered.contains("deviceleaksecret"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod wave66a_mcp_sign_in_tests {
    use super::*;

    #[test]
    fn public_callbacks_preserve_prefixes_and_encode_the_server_name() {
        let callback =
            mcp_public_callback_url("https://gateway.example/root/", "research/eu west", false)
                .unwrap();
        assert_eq!(
            callback,
            "https://gateway.example/root/api/mcp/oauth/callback/research%2Feu%20west"
        );
        assert_eq!(
            mcp_public_callback_url("http://127.0.0.1:8787", "local", false).unwrap(),
            "http://127.0.0.1:8787/api/mcp/oauth/callback/local"
        );
        assert!(mcp_public_callback_url("http://127.0.0.1:8787", " bad ", false).is_err());
    }

    #[test]
    fn public_bases_fail_closed_on_ssrf_schemes_and_open_redirects() {
        for rejected in [
            "javascript:alert(1)",
            "data:text/html,hello",
            "//gateway.example/root",
            "http://gateway.example/root",
            "https://user:pass@gateway.example/root",
            "https://good.example@evil.example/root",
            "https://gateway.example/root?return=evil.example",
            "https://gateway.example/root#fragment",
            "https://gateway.example/root/../callback",
            "https://gateway.example/root/%2e%2e/callback",
            "https://gateway.example/root/%252e%252e/callback",
            "https://gateway.example/root/%2f%2fevil.example",
            "https://169.254.169.254/latest/meta-data",
            "http://169.254.169.254/latest/meta-data",
        ] {
            assert!(
                validate_mcp_public_base(rejected, true).is_err(),
                "{rejected} must be refused"
            );
        }
        assert!(validate_mcp_public_base("https://10.0.0.5/gateway", false).is_err());
        assert!(validate_mcp_public_base("https://10.0.0.5/gateway", true).is_ok());
        assert!(validate_mcp_public_base("http://192.0.2.5/gateway", false).is_err());
        assert!(validate_mcp_public_base("http://192.0.2.5/gateway", true).is_err());
    }

    #[test]
    fn plaintext_http_never_names_a_public_dns_or_routable_target() {
        // A DNS name is never accepted in plaintext, whatever the allowance is.
        for rejected in [
            "http://gateway.example/root",
            "http://localhost.example:8787",
            "http://8.8.8.8/gateway",
        ] {
            assert!(
                validate_mcp_public_base(rejected, true).is_err(),
                "{rejected} must be refused even with the private allowance"
            );
            assert!(validate_mcp_public_base(rejected, false).is_err());
        }
        // Loopback keeps its plaintext exception.
        for allowed in [
            "http://localhost:8787",
            "http://127.0.0.1:8787",
            "http://[::1]:8787",
        ] {
            assert!(
                validate_mcp_public_base(allowed, false).is_ok(),
                "{allowed} must stay allowed without the private allowance"
            );
            assert!(validate_mcp_public_base(allowed, true).is_ok());
        }
        // A private-network IP literal needs the explicit allowance.
        assert!(validate_mcp_public_base("http://10.0.0.5/gateway", false).is_err());
        assert!(validate_mcp_public_base("http://10.0.0.5/gateway", true).is_ok());
        assert!(validate_mcp_public_base("http://192.168.1.5/gateway", true).is_ok());
        assert!(validate_mcp_public_base("http://172.16.0.9/gateway", true).is_ok());
    }

    #[test]
    fn cleartext_private_targets_are_strictly_positive() {
        for rejected in [
            "http://[::8.8.8.8]/",
            "http://[64:ff9b::8.8.8.8]/",
            "http://[2002:0808:0808::]/",
            "http://[2001:0::1]/",
            "http://[::ffff:0:8.8.8.8]/",
        ] {
            assert!(
                validate_mcp_public_base(rejected, true).is_err(),
                "{rejected} must be refused even with the private allowance"
            );
        }
        for allowed in [
            "http://10.0.0.5/",
            "http://192.168.1.2/",
            "http://[fd00::1]/",
        ] {
            assert!(
                validate_mcp_public_base(allowed, true).is_ok(),
                "{allowed} must be allowed with the private allowance"
            );
            assert!(
                validate_mcp_public_base(allowed, false).is_err(),
                "{allowed} must be refused without the private allowance"
            );
        }
    }

    #[tokio::test]
    async fn resolved_public_bases_reject_private_and_metadata_destinations() {
        // Loopback literals are verified without a resolver.
        assert!(
            resolve_and_validate_mcp_public_base("http://127.0.0.1:8787", false)
                .await
                .is_ok()
        );
        // A private literal needs the allowance and then resolves without DNS.
        assert!(
            resolve_and_validate_mcp_public_base("http://10.0.0.5/gateway", true)
                .await
                .is_ok()
        );
        assert!(
            resolve_and_validate_mcp_public_base("http://10.0.0.5/gateway", false)
                .await
                .is_err()
        );
        // Metadata addresses are refused unconditionally, before any DNS.
        assert!(
            resolve_and_validate_mcp_public_base("http://169.254.169.254/latest/meta-data", true)
                .await
                .is_err()
        );
        // The lexical check fails first: a DNS name is never plaintext.
        assert!(
            resolve_and_validate_mcp_public_base("http://gateway.example/root", true)
                .await
                .is_err()
        );
    }

    #[test]
    fn redirect_choice_honors_pinned_client_and_public_precedence() {
        let pinned = choose_mcp_oauth_redirect(
            McpOAuthRedirectConfig {
                pinned_redirect_uri: Some("http://127.0.0.1:8765/callback"),
                configured_redirect_uri: None,
            },
            "server",
            Some("javascript:alert(1)"),
            Some("javascript:alert(1)"),
            false,
        )
        .unwrap();
        assert_eq!(
            pinned.redirect_uri.as_deref(),
            Some("http://127.0.0.1:8765/callback")
        );
        assert_eq!(pinned.receiver, McpCallbackReceiver::None);
        assert!(pinned.include_ssh_detail);

        let client = choose_mcp_oauth_redirect(
            McpOAuthRedirectConfig::default(),
            "server",
            Some("http://localhost:4321/client-callback"),
            Some("https://gateway.example"),
            false,
        )
        .unwrap();
        assert_eq!(
            client.redirect_uri.as_deref(),
            Some("http://localhost:4321/client-callback")
        );
        assert!(!client.include_ssh_detail);

        let configured = choose_mcp_oauth_redirect(
            McpOAuthRedirectConfig {
                pinned_redirect_uri: None,
                configured_redirect_uri: Some("https://gateway.example/custom-callback"),
            },
            "server",
            None,
            Some("https://gateway.example/prefix"),
            false,
        )
        .unwrap();
        assert_eq!(
            configured.redirect_uri.as_deref(),
            Some("https://gateway.example/custom-callback")
        );

        let temporary = choose_mcp_oauth_redirect(
            McpOAuthRedirectConfig::default(),
            "server",
            None,
            None,
            false,
        )
        .unwrap();
        assert_eq!(temporary.receiver, McpCallbackReceiver::StartLoopback);
        assert_eq!(temporary.redirect_uri, None);
        assert!(temporary.include_ssh_detail);
    }

    #[test]
    fn client_redirects_reject_remote_and_ambiguous_targets() {
        for rejected in [
            "javascript:alert(1)",
            "HTTP://127.0.0.1:8080/callback",
            "http://192.0.2.5:8080/callback",
            "http://127.0.0.1/callback",
            "http://127.0.0.1:8080/callback?next=evil.example",
            "http://user@127.0.0.1:8080/callback",
        ] {
            assert!(
                choose_mcp_oauth_redirect(
                    McpOAuthRedirectConfig::default(),
                    "server",
                    Some(rejected),
                    None,
                    false,
                )
                .is_err(),
                "{rejected} must be refused"
            );
        }
    }

    #[test]
    fn pending_flow_lookup_requires_pending_status_and_exact_state() {
        let mut sessions = McpOAuthSessions::default();
        let flow = McpOAuthSession::new("flow-1", "session-1", "server", "state-one").unwrap();
        assert!(!format!("{flow:?}").contains("state-one"));
        sessions.register(flow).unwrap();
        let found = sessions
            .pending_flow_by_state("server", Some("state-one"))
            .unwrap();
        assert_eq!(found.flow_id(), "flow-1");
        assert_eq!(found.session_id(), "session-1");
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-two"))
                .is_none()
        );
        assert!(
            sessions
                .pending_flow_by_state("other", Some("state-one"))
                .is_none()
        );
        assert!(sessions.pending_flow_by_state("server", None).is_none());
        sessions.flows[0].set_status(McpOAuthSessionStatus::Completed);
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-one"))
                .is_none()
        );
    }

    #[test]
    fn duplicate_callback_states_are_rejected_fail_closed() {
        let mut sessions = McpOAuthSessions::default();
        sessions
            .register(McpOAuthSession::new("flow-1", "session-1", "server", "state-one").unwrap())
            .unwrap();
        assert!(
            sessions
                .register(
                    McpOAuthSession::new("flow-2", "session-2", "server", "state-one").unwrap()
                )
                .is_err(),
            "a second flow must never track the same callback state"
        );
        // The refusal leaves the original flow intact.
        assert_eq!(
            sessions
                .pending_flow_by_state("server", Some("state-one"))
                .unwrap()
                .flow_id(),
            "flow-1"
        );
        // Re-registering the same flow id (a re-mint) replaces it in place.
        sessions
            .register(McpOAuthSession::new("flow-1", "session-1", "server", "state-new").unwrap())
            .unwrap();
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-one"))
                .is_none()
        );
        assert_eq!(
            sessions
                .pending_flow_by_state("server", Some("state-new"))
                .unwrap()
                .flow_id(),
            "flow-1"
        );
    }

    #[test]
    fn reminting_a_flow_cancels_the_previous_state_for_its_server_and_session() {
        let mut sessions = McpOAuthSessions::default();
        sessions
            .register(McpOAuthSession::new("flow-1", "session-1", "server", "state-one").unwrap())
            .unwrap();
        sessions
            .register(McpOAuthSession::new("flow-2", "session-1", "server", "state-two").unwrap())
            .unwrap();
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-one"))
                .is_none(),
            "a stale callback state must never match after a re-mint"
        );
        assert_eq!(
            sessions
                .pending_flow_by_state("server", Some("state-two"))
                .unwrap()
                .flow_id(),
            "flow-2"
        );
        // A different session's flow for the same server is untouched.
        sessions
            .register(McpOAuthSession::new("flow-3", "session-2", "server", "state-three").unwrap())
            .unwrap();
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-two"))
                .is_some()
        );
    }

    #[test]
    fn callback_state_is_consumed_exactly_once() {
        let mut sessions = McpOAuthSessions::default();
        sessions
            .register(McpOAuthSession::new("flow-1", "session-1", "server", "state-one").unwrap())
            .unwrap();
        let consumed = sessions
            .consume_pending_flow("server", Some("state-one"))
            .unwrap();
        assert_eq!(consumed.flow_id(), "flow-1");
        assert_eq!(consumed.status(), McpOAuthSessionStatus::Completed);
        // The replay of the same callback finds no flow and must fail.
        assert!(
            sessions
                .consume_pending_flow("server", Some("state-one"))
                .is_none()
        );
        assert!(
            sessions
                .pending_flow_by_state("server", Some("state-one"))
                .is_none()
        );
    }

    #[test]
    fn session_registry_enforces_its_ttl_and_capacity() {
        let start = Instant::now();
        let mut sessions = McpOAuthSessions::default();

        // An already-expired flow is refused at insert.
        assert!(
            sessions
                .register_at(
                    McpOAuthSession::new_expiring(
                        "expired",
                        "session-x",
                        "server",
                        "state-x",
                        start
                    )
                    .unwrap(),
                    start
                )
                .is_err()
        );

        // A live flow answers lookups until its deadline elapses.
        sessions
            .register_at(
                McpOAuthSession::new_expiring(
                    "flow-1",
                    "session-1",
                    "server",
                    "state-one",
                    start + Duration::from_secs(60),
                )
                .unwrap(),
                start,
            )
            .unwrap();
        assert!(
            sessions
                .pending_flow_by_state_at("server", Some("state-one"), start)
                .is_some()
        );
        assert!(
            sessions
                .pending_flow_by_state_at(
                    "server",
                    Some("state-one"),
                    start + Duration::from_secs(61)
                )
                .is_none(),
            "an expired flow must not answer its callback"
        );

        // The registry never grows past its cap: expired entries go first,
        // then the oldest flow is evicted. Filling the registry to the cap
        // keeps flow-1, the oldest entry, in place.
        for index in 0..MAX_OAUTH_SESSIONS - 1 {
            sessions
                .register_at(
                    McpOAuthSession::new_expiring(
                        format!("flow-cap-{index}"),
                        format!("session-cap-{index}"),
                        "server",
                        format!("state-cap-{index}"),
                        start + Duration::from_secs(60),
                    )
                    .unwrap(),
                    start,
                )
                .unwrap();
        }
        assert_eq!(sessions.flows.len(), MAX_OAUTH_SESSIONS);
        assert!(sessions.flows.iter().any(|flow| flow.flow_id() == "flow-1"));
        sessions
            .register_at(
                McpOAuthSession::new_expiring(
                    "flow-last",
                    "session-last",
                    "server",
                    "state-last",
                    start + Duration::from_secs(60),
                )
                .unwrap(),
                start,
            )
            .unwrap();
        assert_eq!(sessions.flows.len(), MAX_OAUTH_SESSIONS);
        assert!(
            !sessions.flows.iter().any(|flow| flow.flow_id() == "flow-1"),
            "the oldest flow must be evicted once the registry is full"
        );
        assert_eq!(
            sessions
                .pending_flow_by_state_at("server", Some("state-last"), start)
                .unwrap()
                .flow_id(),
            "flow-last"
        );
    }

    #[test]
    fn explicit_session_deadlines_are_clamped_to_the_registry_ttl() {
        let flow = McpOAuthSession::new_expiring(
            "flow-long",
            "session-long",
            "server",
            "state-long",
            Instant::now() + MAX_OAUTH_SESSION_TTL + Duration::from_hours(24),
        )
        .unwrap();
        assert!(
            flow.expires_at() <= Instant::now() + MAX_OAUTH_SESSION_TTL,
            "an explicit session deadline must not exceed the registry TTL"
        );
    }

    #[test]
    fn sign_in_auth_urls_are_validated_fail_closed() {
        assert!(
            McpSignInAttempt::new(
                Some("https://issuer.example/authorize?client_id=x".to_owned()),
                "flow-1",
                "",
                false
            )
            .is_ok()
        );
        assert!(
            McpSignInAttempt::new(
                Some("http://127.0.0.1:1/authorize?client_id=x".to_owned()),
                "flow-1",
                "",
                true
            )
            .is_ok()
        );
        for rejected in [
            "javascript:alert(1)",
            "data:text/html,hello",
            "https://user:pass@issuer.example/authorize",
            "https://issuer.example/authorize#a",
            "http://issuer.example/authorize",
            "http://169.254.169.254/authorize",
            "https://issuer.example/authorize\r\nX-Injected: 1",
            "https://issuer.example/authorize\u{1}",
        ] {
            assert!(
                McpSignInAttempt::new(Some(rejected.to_owned()), "flow-1", "", true).is_err(),
                "{rejected} must be refused"
            );
        }
        // Loopback plaintext still needs the explicit allowance.
        assert!(
            McpSignInAttempt::new(
                Some("http://127.0.0.1:1/authorize".to_owned()),
                "flow-1",
                "",
                false
            )
            .is_err()
        );
        assert!(McpSignInAttempt::new(None, "flow-1", "", false).is_ok());
    }

    #[test]
    fn card_rows_never_publish_an_invalid_authorization_url() {
        let mut operation = ConnectionOperation {
            targets: vec![ConnectorTarget::new_mcp("server")],
            ..ConnectionOperation::default()
        };
        assert_eq!(
            operation.begin_oauth_attempt(
                "server",
                &McpSignInAttempt {
                    auth_url: Some("javascript:alert(1)".to_owned()),
                    flow_id: "flow-1".to_owned(),
                    detail: String::new(),
                },
            ),
            Err(INVALID_SIGN_IN_PARAMS)
        );
        assert_eq!(
            operation.targets[0].state,
            ConnectorTargetState::Pending,
            "a refused URL must leave the row untouched"
        );
        assert_eq!(operation.targets[0].connect_url, None);
    }

    #[test]
    fn card_rows_revalidate_attempts_without_a_private_allowance() {
        let mut operation = ConnectionOperation {
            targets: vec![ConnectorTarget::new_mcp("server")],
            ..ConnectionOperation::default()
        };
        assert_eq!(
            operation.begin_oauth_attempt(
                "server",
                &McpSignInAttempt {
                    auth_url: Some("http://10.0.0.5/authorize".to_owned()),
                    flow_id: "flow-private".to_owned(),
                    detail: String::new(),
                },
            ),
            Err(INVALID_SIGN_IN_PARAMS)
        );
        assert_eq!(operation.targets[0].state, ConnectorTargetState::Pending);

        operation
            .begin_oauth_attempt(
                "server",
                &McpSignInAttempt {
                    auth_url: Some("http://127.0.0.1:1/authorize".to_owned()),
                    flow_id: "flow-loopback".to_owned(),
                    detail: String::new(),
                },
            )
            .unwrap();
        assert_eq!(
            operation.targets[0].connect_url.as_deref(),
            Some("http://127.0.0.1:1/authorize")
        );
    }

    fn waiting_operation() -> ConnectionOperation {
        let mut operation = ConnectionOperation {
            targets: vec![ConnectorTarget::new_mcp("server")],
            ..ConnectionOperation::default()
        };
        operation
            .begin_oauth_attempt(
                "server",
                &McpSignInAttempt {
                    auth_url: Some("https://issuer.example/old".to_owned()),
                    flow_id: "old-flow".to_owned(),
                    detail: String::new(),
                },
            )
            .unwrap();
        operation
    }

    #[test]
    fn remint_replaces_the_old_link_only_for_the_asking_client() {
        let mut operation = waiting_operation();
        let result = operation
            .remint_sign_in(
                "server",
                McpOAuthRedirectConfig::default(),
                None,
                Some("https://gateway.example/prefix"),
                false,
                |plan| {
                    assert_eq!(
                        plan.redirect_uri.as_deref(),
                        Some("https://gateway.example/prefix/api/mcp/oauth/callback/server")
                    );
                    assert!(!plan.include_ssh_detail);
                    Ok(McpSignInAttempt {
                        auth_url: Some("https://issuer.example/new".to_owned()),
                        flow_id: "new-flow".to_owned(),
                        detail: String::new(),
                    })
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            result.connect_url.as_deref(),
            Some("https://issuer.example/new")
        );
        assert_eq!(result.flow_id.as_deref(), Some("new-flow"));
        assert_eq!(operation.targets[0].flow_id.as_deref(), Some("new-flow"));
        assert_eq!(
            operation.targets[0].connect_url.as_deref(),
            Some("https://issuer.example/new")
        );
        assert!(operation.targets[0].work_present);
    }

    #[test]
    fn remint_refusals_do_not_fabricate_a_public_route_or_replace_failure_details() {
        let mut operation = waiting_operation();
        assert_eq!(
            operation.remint_sign_in(
                "server",
                McpOAuthRedirectConfig::default(),
                None,
                None,
                false,
                |_| unreachable!(),
            ),
            Err(NO_PUBLIC_ADDRESS)
        );
        assert_eq!(
            operation.remint_sign_in(
                "server",
                McpOAuthRedirectConfig::default(),
                Some("javascript:alert(1)"),
                None,
                false,
                |_| unreachable!(),
            ),
            Err(INVALID_SIGN_IN_PARAMS)
        );

        let no_link = operation
            .remint_sign_in(
                "server",
                McpOAuthRedirectConfig::default(),
                None,
                Some("https://gateway.example"),
                false,
                |_| {
                    Err(HermesError::Protocol(
                        "backend failed without exposing parameters".to_owned(),
                    ))
                },
            )
            .unwrap();
        assert_eq!(no_link, None);
        assert_eq!(operation.targets[0].state, ConnectorTargetState::Failed);
        assert_eq!(
            operation.targets[0].detail,
            "The sign-in could not be started."
        );

        operation.settled = true;
        assert_eq!(
            operation.remint_sign_in(
                "server",
                McpOAuthRedirectConfig::default(),
                None,
                Some("https://gateway.example"),
                false,
                |_| unreachable!(),
            ),
            Err(SIGN_IN_REFUSED)
        );
    }

    #[test]
    fn operation_deadlines_and_interrupts_preserve_mcp_reasons() {
        let mut operation = waiting_operation();
        operation.settle(ConnectorSettleReason::Deadline);
        assert_eq!(
            operation.targets[0].state,
            ConnectorTargetState::NotConnected
        );
        assert_eq!(operation.targets[0].detail, SIGN_IN_UNFINISHED);

        let mut interrupted = waiting_operation();
        interrupted.interrupt("Browser authorization failed.");
        assert_eq!(interrupted.targets[0].state, ConnectorTargetState::Failed);
        assert_eq!(
            interrupted.targets[0].detail,
            "Browser authorization failed."
        );
        assert_eq!(
            interrupted.settled_by,
            Some(ConnectorSettleReason::Interrupt)
        );

        interrupted.skip_sign_in("server");
        assert!(!interrupted.targets[0].work_present);
    }

    #[test]
    fn gateway_relay_encodes_code_and_state_after_validating_its_origin() {
        let url = mcp_gateway_callback_url(
            "http://127.0.0.1:8787/api",
            "server/name",
            McpGatewayCallbackParams {
                code: Some("code with spaces"),
                state: Some("state&value"),
                error: None,
                iss: Some("https://issuer.example"),
            },
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(url.path(), "/api/api/mcp/oauth/callback/server%2Fname");
        let pairs: std::collections::BTreeMap<String, String> = url
            .query_pairs()
            .map(|(key, value)| (key.into_owned(), value.into_owned()))
            .collect();
        assert_eq!(
            pairs.get("code").map(String::as_str),
            Some("code with spaces")
        );
        assert_eq!(pairs.get("state").map(String::as_str), Some("state&value"));
        assert_eq!(
            pairs.get("iss").map(String::as_str),
            Some("https://issuer.example")
        );
        assert!(
            mcp_gateway_callback_url(
                "https://gateway.example",
                "server",
                McpGatewayCallbackParams::default(),
                false,
            )
            .unwrap()
            .is_none()
        );
        assert!(should_relay_mcp_callback(Some("state"), false));
        assert!(!should_relay_mcp_callback(Some("state"), true));
        assert!(!should_relay_mcp_callback(None, false));
    }

    #[test]
    fn gateway_answers_skip_only_unknown_flow_responses() {
        let answers = [
            McpGatewayCallbackAnswer {
                status: 404,
                body: b"unknown".to_vec(),
                headers: CALLBACK_SECURITY_HEADERS,
            },
            McpGatewayCallbackAnswer {
                status: 200,
                body: b"complete".to_vec(),
                headers: CALLBACK_SECURITY_HEADERS,
            },
            McpGatewayCallbackAnswer {
                status: 500,
                body: b"later".to_vec(),
                headers: CALLBACK_SECURITY_HEADERS,
            },
        ];
        assert_eq!(select_gateway_callback_answer(answers).unwrap().status, 200);
        assert_eq!(
            select_gateway_callback_answer([McpGatewayCallbackAnswer {
                status: 404,
                body: Vec::new(),
                headers: CALLBACK_SECURITY_HEADERS,
            }]),
            None
        );
    }

    #[test]
    fn callback_security_headers_match_the_upstream_browser_hardening() {
        let headers = CALLBACK_SECURITY_HEADERS;
        assert!(headers.contains(&("X-Frame-Options", "DENY")));
        assert!(headers.contains(&("X-Content-Type-Options", "nosniff")));
        assert!(headers.contains(&("Referrer-Policy", "no-referrer")));
        assert!(headers.contains(&("Cache-Control", "no-store")));
        let (_, csp) = headers
            .iter()
            .find(|(name, _)| *name == "Content-Security-Policy")
            .unwrap();
        assert!(csp.contains("default-src 'none'"), "{csp}");
        assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
        assert!(csp.contains("base-uri 'none'"), "{csp}");
        assert!(csp.contains("form-action 'none'"), "{csp}");
    }

    #[test]
    fn server_names_reject_dot_segments_and_control_bytes() {
        for rejected in [
            ".",
            "..",
            " ./ ",
            "a\r\nb",
            "",
            " bad ",
            &"x".repeat(MAX_MCP_CALLBACK_SERVER_NAME_BYTES + 1),
        ] {
            assert!(
                mcp_public_callback_url("https://gateway.example", rejected, false).is_err(),
                "{rejected:?} must be refused"
            );
        }
    }

    #[test]
    fn relayed_browser_base_takes_precedence_and_has_no_trailing_slash() {
        let base = socket_browser_base(
            Some("https://relay.example/root/"),
            Some("https://local.example/other"),
            false,
        )
        .unwrap();
        assert_eq!(base.as_deref(), Some("https://relay.example/root"));
        assert_eq!(socket_browser_base(None, None, false).unwrap(), None);
        assert!(socket_browser_base(Some("javascript:alert(1)"), None, false).is_err());
    }
}
