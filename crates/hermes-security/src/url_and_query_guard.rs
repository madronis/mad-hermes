//! Host-and-scheme validation for Nous portal refresh URLs, query-credential
//! redaction, and constant-time sign-in text comparison.
//!
//! The portal guard gives every refresh URL one rule before a refresh token can
//! be sent: HTTPS only (loopback HTTP is the documented local-development
//! exception), an allowlisted host, no userinfo, no fragment, no private
//! address, and no lookalike spelling of an allowlisted host. The operator's
//! explicit override is trusted but still has to be a safe absolute URL.
//!
//! Query redaction masks credential-named parameters in URLs and arbitrary
//! text, including `key[]`, `key[0]`, percent-encoded names, and credentials
//! nested inside a public callback URL. Public parameters and the surrounding
//! text are preserved byte for byte.
//!
//! The comparison helpers never panic on odd Unicode or different lengths and
//! compare fixed-size HMAC tags in constant time.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use hmac::{Hmac, Mac};
use regex::Regex;
use sha2::Sha256;
use thiserror::Error;
use url::{Host, Url};

/// The default Nous portal origin.
pub const NOUS_DEFAULT_PORTAL_URL: &str = "https://portal.nousresearch.com";

/// Portal hosts a stored refresh URL may name.
pub const NOUS_PORTAL_ALLOWED_HOSTS: &[&str] =
    &["127.0.0.1", "localhost", "portal.nousresearch.com"];

/// Retired portal hosts that heal to [`NOUS_DEFAULT_PORTAL_URL`].
pub const NOUS_STALE_PORTAL_HOSTS: &[&str] = &["api.nousresearch.com"];

/// Replacement written for a redacted query value.
pub const REDACTED_QUERY_VALUE: &str = "***";

/// Why a portal refresh URL was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PortalUrlError {
    /// The URL was empty or only whitespace.
    #[error("portal URL is empty")]
    Empty,
    /// The value was not an absolute URL.
    #[error("portal URL is not an absolute URL: {0}")]
    Unparseable(String),
    /// The URL carried a username or password.
    #[error("portal URL must not carry userinfo")]
    UserInfo,
    /// The URL carried a fragment.
    #[error("portal URL must not carry a fragment")]
    Fragment,
    /// The URL had no readable host.
    #[error("portal URL has no host")]
    MissingHost,
    /// The scheme was not HTTPS (or loopback HTTP).
    #[error("portal URL scheme {0:?} is not allowed")]
    Scheme(String),
    /// The host was not on the allowlist.
    #[error("portal URL host {0:?} is not allowlisted")]
    HostNotAllowed(String),
    /// The host resembled an allowlisted host without being one.
    #[error("portal URL host {0:?} is a lookalike of an allowlisted host")]
    LookalikeHost(String),
    /// The host was an IP address other than the loopback exception, or any
    /// other non-public literal.
    #[error("portal URL host {0} is a private or non-public address")]
    ForbiddenAddress(String),
}

/// A parsed portal URL that has passed the host-and-scheme rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedPortalUrl {
    url: Url,
}

impl ValidatedPortalUrl {
    /// Parse a refresh URL with the default portal allowlist.
    pub fn parse(raw: &str) -> Result<Self, PortalUrlError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(PortalUrlError::Empty);
        }
        let url =
            Url::parse(trimmed).map_err(|error| PortalUrlError::Unparseable(error.to_string()))?;
        validate_url(&url, NOUS_PORTAL_ALLOWED_HOSTS, true)?;
        Ok(Self { url })
    }

    /// Parse a trusted operator override.
    ///
    /// The override bypasses the host allowlist, as an operator's staging or
    /// development deployment requires, but not the scheme, userinfo,
    /// fragment, private-address, or lookalike checks.
    pub fn parse_trusted(raw: &str) -> Result<Self, PortalUrlError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(PortalUrlError::Empty);
        }
        let url =
            Url::parse(trimmed).map_err(|error| PortalUrlError::Unparseable(error.to_string()))?;
        validate_url(&url, NOUS_PORTAL_ALLOWED_HOSTS, false)?;
        Ok(Self { url })
    }

    /// The parsed URL.
    #[must_use]
    pub fn as_url(&self) -> &Url {
        &self.url
    }

    /// The URL as serialized by the parser.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }

    /// The scheme, lowercased by the parser.
    #[must_use]
    pub fn scheme(&self) -> &str {
        self.url.scheme()
    }

    /// The host, if the parser retained one.
    #[must_use]
    pub fn host(&self) -> Option<&str> {
        self.url.host_str()
    }

    /// A canonical spelling for callers comparing stored values.
    ///
    /// A bare origin keeps no trailing slash; a URL with a query, fragment, or
    /// non-root path is returned exactly as parsed.
    #[must_use]
    pub fn canonical_string(&self) -> String {
        let mut text = self.url.as_str().to_owned();
        if self.url.query().is_none() && self.url.fragment().is_none() && self.url.path() == "/" {
            while text.ends_with('/') {
                text.pop();
            }
        }
        text
    }
}

/// Validate one portal URL against an allowlist.
fn validate_url(
    url: &Url,
    allowed_hosts: &[&str],
    enforce_allowlist: bool,
) -> Result<(), PortalUrlError> {
    if !url.username().is_empty() || url.password().is_some() {
        return Err(PortalUrlError::UserInfo);
    }
    if url.fragment().is_some() {
        return Err(PortalUrlError::Fragment);
    }
    let host = url.host_str().ok_or(PortalUrlError::MissingHost)?;
    let host_lower = host.to_ascii_lowercase();
    let loopback = host_lower == "localhost" || host_lower == "127.0.0.1";
    let scheme = url.scheme();
    let https = scheme == "https";
    if !(https || scheme == "http" && loopback) {
        return Err(PortalUrlError::Scheme(scheme.to_owned()));
    }

    match url.host() {
        Some(Host::Ipv4(address)) => {
            if address != std::net::Ipv4Addr::LOCALHOST {
                return Err(PortalUrlError::ForbiddenAddress(address.to_string()));
            }
        }
        Some(Host::Ipv6(address)) => {
            return Err(PortalUrlError::ForbiddenAddress(address.to_string()));
        }
        Some(Host::Domain(domain)) => {
            let domain_lower = domain.to_ascii_lowercase();
            if domain_lower.is_empty() {
                return Err(PortalUrlError::MissingHost);
            }
            if !domain_lower.is_ascii() {
                return Err(PortalUrlError::LookalikeHost(domain_lower));
            }
            if looks_like_allowed_host(&domain_lower, allowed_hosts) {
                return Err(PortalUrlError::LookalikeHost(domain_lower));
            }
            if enforce_allowlist && !allowed_hosts.contains(&domain_lower.as_str()) {
                return Err(PortalUrlError::HostNotAllowed(domain_lower));
            }
        }
        None => return Err(PortalUrlError::MissingHost),
    }

    if enforce_allowlist && !allowed_hosts.contains(&host_lower.as_str()) {
        return Err(PortalUrlError::HostNotAllowed(host_lower));
    }
    Ok(())
}

/// Return whether `host` resembles an allowlisted host without being one.
fn looks_like_allowed_host(host: &str, allowed_hosts: &[&str]) -> bool {
    let without_trailing_dot = host.trim_end_matches('.');
    let host_skeleton = skeleton(host);
    allowed_hosts.iter().any(|allowed| {
        let allowed_lower = allowed.to_ascii_lowercase();
        let allowed_without_trailing_dot = allowed_lower.trim_end_matches('.');
        host != allowed_lower.as_str()
            && (without_trailing_dot == allowed_without_trailing_dot
                || host.contains(allowed_lower.as_str())
                || host_skeleton == skeleton(allowed_lower.as_str()))
    })
}

/// Keep only ASCII letters and digits, for lookalike comparison.
fn skeleton(value: &str) -> String {
    value.chars().filter(char::is_ascii_alphanumeric).collect()
}

/// The single gate every Nous refresh URL passes before a token is sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NousPortalGuard {
    allowed_hosts: BTreeSet<String>,
    allow_loopback_http: bool,
}

impl Default for NousPortalGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl NousPortalGuard {
    /// Create the guard with the documented portal allowlist.
    #[must_use]
    pub fn new() -> Self {
        let mut allowed_hosts = BTreeSet::new();
        for host in NOUS_PORTAL_ALLOWED_HOSTS {
            allowed_hosts.insert((*host).to_ascii_lowercase());
        }
        Self {
            allowed_hosts,
            allow_loopback_http: true,
        }
    }

    /// Replace the allowlist. Hosts are folded to lowercase.
    #[must_use]
    pub fn with_allowed_hosts(mut self, hosts: &[&str]) -> Self {
        let mut allowed_hosts = BTreeSet::new();
        for host in hosts {
            let folded = host.trim().to_ascii_lowercase();
            if !folded.is_empty() {
                allowed_hosts.insert(folded);
            }
        }
        self.allowed_hosts = allowed_hosts;
        self
    }

    /// Allow or refuse plain-HTTP loopback development URLs.
    #[must_use]
    pub fn with_loopback_http(mut self, allow: bool) -> Self {
        self.allow_loopback_http = allow;
        self
    }

    /// Validate one possibly stored refresh URL.
    pub fn validate(&self, raw: &str) -> Result<ValidatedPortalUrl, PortalUrlError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(PortalUrlError::Empty);
        }
        let url =
            Url::parse(trimmed).map_err(|error| PortalUrlError::Unparseable(error.to_string()))?;
        let allowed: Vec<&str> = self.allowed_hosts.iter().map(String::as_str).collect();
        validate_url(&url, &allowed, true)?;
        if !self.allow_loopback_http && url.scheme() == "http" {
            return Err(PortalUrlError::Scheme(url.scheme().to_owned()));
        }
        Ok(ValidatedPortalUrl { url })
    }

    /// Resolve a stored URL, healing an invalid value to the default portal.
    ///
    /// A blank value and the retired production address both read as the
    /// default. A bad host never receives the refresh token: the returned
    /// string is always the default portal in that case.
    #[must_use]
    pub fn resolve_stored(&self, stored: Option<&str>) -> String {
        let Some(raw) = stored.map(str::trim).filter(|value| !value.is_empty()) else {
            return NOUS_DEFAULT_PORTAL_URL.to_owned();
        };
        if is_stale_portal_url(raw) {
            return NOUS_DEFAULT_PORTAL_URL.to_owned();
        }
        match self.validate(raw) {
            Ok(validated) => validated.canonical_string(),
            Err(_) => NOUS_DEFAULT_PORTAL_URL.to_owned(),
        }
    }

    /// Resolve the refresh URL, giving a non-empty operator override priority.
    ///
    /// An override that fails the safety rule is returned as an error rather
    /// than silently downgraded: an operator who configured a bad URL should
    /// see the refusal. A bad stored value heals to the default portal.
    pub fn resolve_refresh_url(
        &self,
        stored: Option<&str>,
        operator_override: Option<&str>,
    ) -> Result<ValidatedPortalUrl, PortalUrlError> {
        if let Some(raw) = operator_override
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            let validated = ValidatedPortalUrl::parse_trusted(raw)?;
            if !self.allow_loopback_http && validated.scheme() == "http" {
                return Err(PortalUrlError::Scheme(validated.scheme().to_owned()));
            }
            return Ok(validated);
        }
        let Some(raw) = stored.map(str::trim).filter(|value| !value.is_empty()) else {
            return ValidatedPortalUrl::parse(NOUS_DEFAULT_PORTAL_URL);
        };
        if is_stale_portal_url(raw) {
            return ValidatedPortalUrl::parse(NOUS_DEFAULT_PORTAL_URL);
        }
        self.validate(raw)
            .or_else(|_| ValidatedPortalUrl::parse(NOUS_DEFAULT_PORTAL_URL))
    }
}

/// Return whether `host` is a retired portal address that heals to the default.
#[must_use]
pub fn is_stale_portal_host(host: &str) -> bool {
    let folded = host.trim_end_matches('.').to_ascii_lowercase();
    NOUS_STALE_PORTAL_HOSTS.contains(&folded.as_str())
}

/// Return whether `raw` is a parseable URL on a retired portal host.
fn is_stale_portal_url(raw: &str) -> bool {
    Url::parse(raw)
        .ok()
        .and_then(|url| url.host_str().map(is_stale_portal_host))
        .unwrap_or(false)
}

/// Return whether a query parameter name holds a credential.
#[must_use]
pub fn is_sensitive_query_parameter(name: &str) -> bool {
    let decoded = decode_query_name(name);
    let stripped = strip_array_suffix(&decoded);
    let folded = stripped.to_ascii_lowercase();
    if SENSITIVE_QUERY_PARAMS.contains(&folded.as_str()) {
        return true;
    }
    let normalized = folded.replace('-', "_");
    if SENSITIVE_QUERY_PARAMS.contains(&normalized.as_str()) {
        return true;
    }
    let without_value = strip_value_suffix(stripped);
    if without_value != stripped {
        let folded_without_value = without_value.to_ascii_lowercase();
        if SENSITIVE_QUERY_PARAMS.contains(&folded_without_value.as_str()) {
            return true;
        }
        let normalized_without_value = folded_without_value.replace('-', "_");
        if SENSITIVE_QUERY_PARAMS.contains(&normalized_without_value.as_str())
            || has_credential_suffix(&normalized_without_value)
            || is_qualified_key_name(without_value)
        {
            return true;
        }
    }
    if has_credential_suffix(&normalized) {
        return true;
    }
    is_qualified_key_name(stripped)
}

/// Decode a query parameter name for classification, dropping a trailing array
/// suffix but keeping named bracket segments.
///
/// Percent escapes are decoded up to three times, matching the upstream
/// redactor, so a double-encoded `client%252Dsecret` is still classified.
#[must_use]
pub fn canonical_query_parameter_name(name: &str) -> String {
    let decoded = decode_query_name(name);
    strip_array_suffix(&decoded).to_ascii_lowercase()
}

/// Redact credential-named query parameters in arbitrary text.
///
/// Scalar parameters are recognized after `?`, `#`, `&`, and `;`; array
/// parameters after `?`, `#`, and `&` (including HTML-escaped ampersands). A
/// literal numeric bracket suffix is recognized only in URL context, so
/// program text such as `ready?token[0]=1` stays unchanged.
#[must_use]
pub fn redact_url_credentials(text: &str) -> String {
    let scalar = redact_pass(text, true, false, false, is_sensitive_query_parameter);
    let arrays = redact_pass(&scalar, false, true, false, is_sensitive_query_parameter);
    redact_userinfo(&arrays)
}

/// Redact credential-named parameters in a bare query string.
///
/// The whole input is treated as a query, so `access_token[0]=...` is masked
/// even without a scheme or a leading `?`.
#[must_use]
pub fn redact_query_string(query: &str) -> String {
    let mut wrapped = String::with_capacity(query.len() + 1);
    wrapped.push('?');
    wrapped.push_str(query);
    let scalar = redact_pass(&wrapped, true, false, true, is_sensitive_query_parameter);
    let arrays = redact_pass(&scalar, false, true, true, is_sensitive_query_parameter);
    let masked = redact_userinfo(&arrays);
    masked
        .strip_prefix('?')
        .map_or_else(|| masked.clone(), str::to_owned)
}

/// `scheme://user:password@` with only the password masked, the username kept.
///
/// Matches the upstream `_URL_PASSWORD_RE`: another scheme's password is
/// hidden while a bare `ssh://git@host` username stays readable.
static URL_PASSWORD_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#"(://[^/\s?#@:"]*:)[^/\s?#"]+@"#).ok());

/// Any http(s) userinfo masked whole.
///
/// Matches the upstream `_HTTP_USERINFO_RE`: a bare token reads as a username
/// there, so the whole userinfo is hidden.
static HTTP_USERINFO_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#"(?i)(https?://)[^/\s?#"]+@"#).ok());

/// Return whether a query parameter name holds a credential for display masking.
///
/// Adds Dropbox's shared-link `rlkey` to the general credential classification,
/// matching the upstream `_holds_credential`.
fn holds_url_credential(name: &str) -> bool {
    is_sensitive_query_parameter(name) || name.eq_ignore_ascii_case("rlkey")
}

/// Mask only the credentials a URL can carry, for display.
///
/// Any http(s) userinfo (a bare token reads as a username there), another
/// scheme's password (`ssh://git@host` stays), and credential-named query
/// parameters are masked. The caller keeps the real URL for fetching. Text
/// without a scheme is returned unchanged, so an ordinary `owner/repo/skill`
/// identifier or a `git@github.com:owner/repo.git` scp-style address is shown
/// as written.
#[must_use]
pub fn mask_url_credentials(text: &str) -> String {
    if !text.contains("://") {
        return text.to_owned();
    }
    let mut masked = text.to_owned();
    if let Some(pattern) = URL_PASSWORD_RE.as_ref() {
        masked = pattern.replace_all(&masked, "$1***@").into_owned();
    }
    if let Some(pattern) = HTTP_USERINFO_RE.as_ref() {
        masked = pattern.replace_all(&masked, "$1***@").into_owned();
    }
    let scalar = redact_pass(&masked, true, false, false, holds_url_credential);
    redact_pass(&scalar, false, true, false, holds_url_credential)
}

/// A source for a command the user is told to run.
///
/// A masked link cannot work there, so a source whose credentials were masked
/// is named as `<your original link>` instead; an ordinary source is returned
/// unchanged.
#[must_use]
pub fn reusable_source(source: &str) -> String {
    if mask_url_credentials(source) == source {
        source.to_owned()
    } else {
        "<your original link>".to_owned()
    }
}

/// Compare two credential strings with a double-HMAC constant-time comparison.
#[must_use]
pub fn constant_time_eq(expected: &str, presented: &str) -> bool {
    constant_time_bytes_eq(expected.as_bytes(), presented.as_bytes())
}

/// Compare two credentials exactly and in constant time.
#[must_use]
pub fn constant_time_credential_eq(expected: &str, presented: &str) -> bool {
    constant_time_eq(expected, presented)
}

/// Compare two human-facing sign-in texts after NFC normalization.
///
/// Use this for display text where a composed and a decomposed spelling are
/// the same words. Do not use it for a CSRF state or a secret: the exact
/// comparison in [`constant_time_eq`] is the credential rule.
#[must_use]
pub fn constant_time_normalized_text_eq(expected: &str, presented: &str) -> bool {
    let normalizer = icu_normalizer::ComposingNormalizer::new_nfc();
    let expected = normalizer.normalize(expected);
    let presented = normalizer.normalize(presented);
    constant_time_bytes_eq(expected.as_bytes(), presented.as_bytes())
}

/// Compare a sign-in callback state in constant time.
///
/// A missing or empty expected state never matches: an unauthenticated
/// callback must not be accepted because both sides happen to be absent.
#[must_use]
pub fn constant_time_sign_in_state_matches(
    expected: Option<&str>,
    presented: Option<&str>,
) -> bool {
    match (expected, presented) {
        (Some(expected), Some(presented)) if !expected.is_empty() => {
            constant_time_eq(expected, presented)
        }
        _ => false,
    }
}

/// Constant-time comparison through a fixed-size HMAC tag.
///
/// The tag commits to the full byte length as well as the content, so a length
/// mismatch never takes a separate early-return path.
fn constant_time_bytes_eq(expected: &[u8], presented: &[u8]) -> bool {
    let Ok(mut expected_mac) = HmacSha256::new_from_slice(CONSTANT_TIME_EQ_KEY) else {
        return false;
    };
    expected_mac.update(expected);
    let tag = expected_mac.finalize().into_bytes();

    let Ok(mut presented_mac) = HmacSha256::new_from_slice(CONSTANT_TIME_EQ_KEY) else {
        return false;
    };
    presented_mac.update(presented);
    presented_mac.verify_slice(tag.as_slice()).is_ok()
}

/// HMAC-SHA256 type used for the double-HMAC equality comparison.
type HmacSha256 = Hmac<Sha256>;

/// Domain-separation key for the comparison tag.
const CONSTANT_TIME_EQ_KEY: &[u8] = b"hermes-url-query-guard-constant-time-eq-v1";

/// Query parameter names that hold a credential, before affixed-name policy.
const SENSITIVE_QUERY_PARAMS: &[&str] = &[
    "access_token",
    "api_key",
    "apikey",
    "auth",
    "auth_token",
    "bearer",
    "client_secret",
    "code",
    "credential",
    "credentials",
    "id_token",
    "jwt",
    "key",
    "key_material",
    "mysql_pwd",
    "passwd",
    "password",
    "pgpassword",
    "private_key",
    "raw_secret",
    "refresh_token",
    "secret",
    "secret_input",
    "secret_value",
    "session",
    "sig",
    "signature",
    "sshpass",
    "token",
    "usertoken",
    "x-amz-signature",
    "x-goog-signature",
];

/// Credential words that make a qualified `...key` name a secret.
const SECRET_KEY_QUALIFIERS: &[&str] = &[
    "access",
    "encrypt",
    "encryption",
    "hmac",
    "master",
    "private",
    "secret",
    "signing",
    "symmetric",
];

/// Credential suffixes that make a mixed-case or affixed name a secret.
const CREDENTIAL_SUFFIXES: &[&str] = &[
    "apikey",
    "api_key",
    "credential",
    "credentials",
    "passwd",
    "password",
    "secret",
    "token",
];

/// One redaction pass over `text`, masking values whose name satisfies `sensitive`.
fn redact_pass<S>(
    text: &str,
    allow_semicolon: bool,
    array_pass: bool,
    force_url_context: bool,
    sensitive: S,
) -> String
where
    S: Fn(&str) -> bool,
{
    let mut edits = Vec::new();
    let mut search_from = 0;
    let mut scan_pos = 0;
    let mut token_start = 0;
    let mut token_has_scheme = false;
    let starts_with_slash_or_q = text.starts_with('/') || text.starts_with('?');
    while let Some((delimiter_start, name_start)) =
        find_delimiter(text, search_from, allow_semicolon)
    {
        if !force_url_context && delimiter_start > scan_pos {
            let mut last_boundary = None;
            for (rel, ch) in text[scan_pos..delimiter_start].char_indices() {
                if ch.is_whitespace() || matches!(ch, '"' | '\'' | '(' | '<' | ',' | ';') {
                    last_boundary = Some(scan_pos + rel + ch.len_utf8());
                }
            }
            if let Some(new_start) = last_boundary {
                token_start = new_start;
                token_has_scheme = text[token_start..delimiter_start].contains("://");
            } else if !token_has_scheme {
                let check_from = scan_pos.saturating_sub(2).max(token_start);
                if text[check_from..delimiter_start].contains("://") {
                    token_has_scheme = true;
                }
            }
            scan_pos = delimiter_start;
        }
        let url_context = force_url_context
            || delimiter_start == 0
            || token_has_scheme
            || starts_with_slash_or_q
            || text[token_start..delimiter_start].starts_with('/')
            || text[token_start..delimiter_start].starts_with('?');
        let parsed = if array_pass {
            parse_array_param(text, name_start)
        } else {
            parse_scalar_param(text, name_start, url_context)
        };
        let Some((name_end, value_start)) = parsed else {
            search_from = name_start;
            continue;
        };
        let raw_name = &text[name_start..name_end];
        if sensitive(raw_name) {
            let end = value_end(text, value_start);
            edits.push((value_start, end));
            search_from = end;
        } else {
            search_from = value_start;
        }
    }
    apply_edits(text, &edits)
}

/// Apply value-span edits from left to right.
fn apply_edits(text: &str, edits: &[(usize, usize)]) -> String {
    let mut output = String::with_capacity(text.len());
    let mut last = 0;
    for &(start, end) in edits {
        if start < last || start > end || end > text.len() {
            continue;
        }
        output.push_str(&text[last..start]);
        output.push_str(REDACTED_QUERY_VALUE);
        last = end;
    }
    output.push_str(&text[last..]);
    output
}

/// Find the next parameter delimiter and the byte just after it.
fn find_delimiter(text: &str, from: usize, allow_semicolon: bool) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut index = from;
    while index < bytes.len() {
        match bytes[index] {
            b'?' | b'#' => return Some((index, index + 1)),
            b'&' => {
                let name_start =
                    html_ampersand_len(text, index).map_or(index + 1, |len| index + len);
                return Some((index, name_start));
            }
            b';' if allow_semicolon => return Some((index, index + 1)),
            _ => {
                let Some(character) = text[index..].chars().next() else {
                    break;
                };
                index += character.len_utf8();
            }
        }
    }
    None
}

/// Recognized lengths of an HTML-escaped ampersand at `at`.
fn html_ampersand_len(text: &str, at: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    if bytes.get(at) != Some(&b'&') {
        return None;
    }
    if bytes.len() >= at + 5
        && bytes[at + 1].eq_ignore_ascii_case(&b'a')
        && bytes[at + 2].eq_ignore_ascii_case(&b'm')
        && bytes[at + 3].eq_ignore_ascii_case(&b'p')
        && bytes[at + 4] == b';'
    {
        return Some(5);
    }
    if bytes.len() >= at + 5
        && bytes[at + 1] == b'#'
        && bytes[at + 2] == b'3'
        && bytes[at + 3] == b'8'
        && bytes[at + 4] == b';'
    {
        return Some(5);
    }
    if bytes.len() >= at + 6
        && bytes[at + 1] == b'#'
        && bytes[at + 2] == b'0'
        && bytes[at + 3] == b'3'
        && bytes[at + 4] == b'8'
        && bytes[at + 5] == b';'
    {
        return Some(6);
    }
    if bytes.len() >= at + 6
        && bytes[at + 1] == b'#'
        && (bytes[at + 2] == b'x' || bytes[at + 2] == b'X')
        && bytes[at + 3] == b'2'
        && bytes[at + 4] == b'6'
        && bytes[at + 5] == b';'
    {
        return Some(6);
    }
    None
}

/// Parse a scalar parameter beginning at `name_start`.
fn parse_scalar_param(text: &str, name_start: usize, url_context: bool) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut index = name_start;
    while index < bytes.len() && is_scalar_name_byte(bytes[index]) {
        index += 1;
    }
    if index == name_start {
        return None;
    }
    if bytes.get(index) == Some(&b'=') {
        return Some((index, index + 1));
    }
    if url_context {
        let suffix_end = indexed_suffix_end(bytes, index)?;
        if bytes.get(suffix_end) == Some(&b'=') {
            return Some((suffix_end, suffix_end + 1));
        }
    }
    None
}

/// Parse an array parameter whose name ends in one or more literal `[]` pairs.
fn parse_array_param(text: &str, name_start: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut index = name_start;
    while index < bytes.len() && is_scalar_name_byte(bytes[index]) {
        index += 1;
    }
    if index == name_start {
        return None;
    }
    let mut pairs = 0;
    while bytes.get(index) == Some(&b'[') && bytes.get(index + 1) == Some(&b']') {
        index += 2;
        pairs += 1;
    }
    if pairs == 0 {
        return None;
    }
    (bytes.get(index) == Some(&b'=')).then_some((index, index + 1))
}

/// End of a run of literal `[]` or `[digits]` suffixes, if there is one.
fn indexed_suffix_end(bytes: &[u8], start: usize) -> Option<usize> {
    let mut index = start;
    let mut pairs = 0;
    while bytes.get(index) == Some(&b'[') {
        let mut cursor = index + 1;
        while bytes.get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }
        if bytes.get(cursor) != Some(&b']') {
            break;
        }
        index = cursor + 1;
        pairs += 1;
    }
    (pairs != 0).then_some(index)
}

/// Byte end of a parameter value.
fn value_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut index = start;
    while index < bytes.len() {
        let byte = bytes[index];
        match byte {
            b'#' | b'&' | b';' | b'"' | b'\'' | b'<' | b'>' => {
                if byte == b'\'' {
                    let next = index + 1;
                    let Some(next_character) =
                        text.get(next..).and_then(|rest| rest.chars().next())
                    else {
                        break;
                    };
                    if is_value_token_character(next_character) {
                        index = next;
                        continue;
                    }
                }
                break;
            }
            _ if byte.is_ascii_whitespace() => break,
            _ => {
                let Some(character) = text[index..].chars().next() else {
                    break;
                };
                index += character.len_utf8();
            }
        }
    }
    index
}

/// Return whether `character` is a scalar-name byte.
fn is_scalar_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'~' | b'+' | b'%' | b'-')
}

/// Return whether `character` continues a value after an apostrophe.
fn is_value_token_character(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '_' | '~' | '+' | '%' | '-')
}

/// Decode percent escapes and plus signs up to three rounds.
fn decode_query_name(name: &str) -> String {
    let mut decoded = name.to_owned();
    for _ in 0..3 {
        let next = percent_decode(&decoded.replace('+', " "));
        if next == decoded {
            break;
        }
        decoded = next;
    }
    decoded
}

/// Decode one round of percent escapes, preserving invalid escapes.
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
        {
            output.push((high << 4) | low);
            index += 3;
            continue;
        }
        output.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&output).into_owned()
}

/// Hex digit value.
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Drop a run of empty or numeric array suffixes from the end of `name`.
fn strip_array_suffix(name: &str) -> &str {
    let mut end = name.len();
    loop {
        if end == 0 || !name[..end].ends_with(']') {
            break;
        }
        let Some(open) = name[..end].rfind('[') else {
            break;
        };
        let inside = &name[open + 1..end - 1];
        if !inside.chars().all(|character| character.is_ascii_digit()) {
            break;
        }
        end = open;
    }
    &name[..end]
}

/// Drop a trailing `_value`, `Value`, or `VALUE` segment.
fn strip_value_suffix(name: &str) -> &str {
    name.strip_suffix("_value")
        .or_else(|| name.strip_suffix("Value"))
        .or_else(|| name.strip_suffix("VALUE"))
        .unwrap_or(name)
}

/// Return whether a normalized name ends with a credential word.
fn has_credential_suffix(name: &str) -> bool {
    CREDENTIAL_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(*suffix))
}

/// Return whether a `...key` name has a qualifier that makes it a secret.
fn is_qualified_key_name(name: &str) -> bool {
    let words = key_name_words(name);
    let Some((last, qualifiers)) = words.split_last() else {
        return false;
    };
    if last.as_str() != "key" || qualifiers.is_empty() {
        return false;
    }
    qualifiers
        .iter()
        .any(|word| SECRET_KEY_QUALIFIERS.contains(&word.as_str()))
}

/// Split a field name into lowercase words, including camelCase boundaries.
fn key_name_words(name: &str) -> Vec<String> {
    let spaced = split_camel_case(name);
    spaced
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Insert spaces at camelCase and letter/digit boundaries.
fn split_camel_case(value: &str) -> String {
    let characters: Vec<char> = value.chars().collect();
    let mut output = String::with_capacity(value.len() + 8);
    for (index, character) in characters.iter().enumerate() {
        if index > 0 {
            let previous = characters[index - 1];
            let next = characters.get(index + 1).copied();
            let boundary = ((previous.is_ascii_lowercase() || previous.is_ascii_digit())
                && character.is_ascii_uppercase())
                || (previous.is_ascii_uppercase()
                    && character.is_ascii_uppercase()
                    && next.is_some_and(|value| value.is_ascii_lowercase()))
                || (previous.is_ascii_alphabetic() && character.is_ascii_digit());
            if boundary {
                output.push(' ');
            }
        }
        output.push(*character);
    }
    output
}

/// Redact `//user:password@` userinfo in absolute and network-path references.
fn redact_userinfo(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut output = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index + 1 < bytes.len() {
        if bytes[index] == b'/' && bytes[index + 1] == b'/' {
            let mut scan = index + 2;
            while scan < bytes.len() {
                let byte = bytes[scan];
                if matches!(byte, b'/' | b'?' | b'#' | b'@' | b'"') || byte.is_ascii_whitespace() {
                    break;
                }
                scan += 1;
            }
            if scan < bytes.len() && bytes[scan] == b'@' && scan > index + 2 {
                output.push_str(&text[last..index + 2]);
                output.push_str("***:***");
                last = scan;
                index = scan + 1;
                continue;
            }
            index += 2;
            continue;
        }
        index += 1;
    }
    output.push_str(&text[last..]);
    output
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    #[test]
    fn portal_accepts_the_documented_hosts_and_loopback_http() {
        for raw in [
            NOUS_DEFAULT_PORTAL_URL,
            "https://portal.nousresearch.com:443",
            "https://PORTAL.NOUSRESEARCH.COM",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "https://portal.nousresearch.com/",
        ] {
            assert!(NousPortalGuard::new().validate(raw).is_ok(), "{raw}");
        }
    }

    #[test]
    fn portal_refuses_plain_http_for_non_loopback_hosts() {
        for raw in [
            "http://portal.nousresearch.com",
            "https://portal.example.net",
            "https://portal.staging-nousresearch.com",
            "portal.nousresearch.com",
            "//portal.nousresearch.com",
            "https://[portal.nousresearch.com",
        ] {
            assert!(NousPortalGuard::new().validate(raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn portal_refuses_userinfo_fragments_private_addresses_and_lookalikes() {
        for raw in [
            "https://user:pass@portal.nousresearch.com",
            "https://portal.nousresearch.com#fragment",
            "https://portal.nousresearch.com.evil.test",
            "https://evil.portal.nousresearch.com",
            "https://portal-nousresearch.com",
            "https://portal.nousresearch.com.",
            "https://10.0.0.1",
            "https://127.0.0.2",
            "https://[::1]",
        ] {
            assert!(NousPortalGuard::new().validate(raw).is_err(), "{raw}");
        }
        assert_eq!(
            NousPortalGuard::new()
                .validate("https://user:pass@portal.nousresearch.com")
                .unwrap_err(),
            PortalUrlError::UserInfo
        );
        assert_eq!(
            NousPortalGuard::new()
                .validate("https://portal.nousresearch.com#fragment")
                .unwrap_err(),
            PortalUrlError::Fragment
        );
    }

    #[test]
    fn stored_bad_values_heal_to_the_default_portal() {
        let guard = NousPortalGuard::new();
        for stored in [
            None,
            Some(""),
            Some("   "),
            Some("portal.nousresearch.com"),
            Some("//portal.nousresearch.com"),
            Some("http://portal.nousresearch.com"),
            Some("https://portal.example.net"),
            Some("https://api.nousresearch.com"),
            Some("https://[portal.nousresearch.com"),
        ] {
            assert_eq!(
                guard.resolve_stored(stored),
                NOUS_DEFAULT_PORTAL_URL,
                "{stored:?}"
            );
        }
        assert_eq!(
            guard.resolve_stored(Some("https://portal.nousresearch.com/")),
            NOUS_DEFAULT_PORTAL_URL
        );
    }

    #[test]
    fn operator_override_is_safe_but_bypasses_the_host_allowlist() {
        let guard = NousPortalGuard::new();
        let staging = "https://portal.staging-nousresearch.com";
        let resolved = guard
            .resolve_refresh_url(Some("https://portal.nousresearch.com"), Some(staging))
            .unwrap();
        assert_eq!(resolved.host(), Some("portal.staging-nousresearch.com"));
        assert!(
            guard
                .resolve_refresh_url(None, Some("http://evil.example"))
                .is_err()
        );
        assert!(
            guard
                .resolve_refresh_url(None, Some("https://user:pass@evil.example"))
                .is_err()
        );
    }

    #[test]
    fn refresh_url_resolution_uses_a_valid_stored_value() {
        let guard = NousPortalGuard::new();
        let resolved = guard
            .resolve_refresh_url(Some("https://portal.nousresearch.com:443"), None)
            .unwrap();
        assert_eq!(resolved.host(), Some("portal.nousresearch.com"));
        assert_eq!(resolved.scheme(), "https");
    }

    #[test]
    fn scalar_query_credentials_are_masked_and_public_parameters_survive() {
        assert_eq!(
            redact_url_credentials("https://x.test/cb?token=SECRET&view=public"),
            "https://x.test/cb?token=***&view=public"
        );
        assert_eq!(
            redact_url_credentials("/metrics?token_count=17&session_id=public"),
            "/metrics?token_count=17&session_id=public"
        );
        assert_eq!(
            redact_url_credentials("?client%2Dsecret=CLIENT_SECRET&view=public"),
            "?client%2Dsecret=***&view=public"
        );
    }

    #[test]
    fn array_query_credentials_are_masked() {
        assert_eq!(
            redact_url_credentials("https://x.test/cb?access_token[]=BRACKET_SECRET&view=public"),
            "https://x.test/cb?access_token[]=***&view=public"
        );
        assert_eq!(
            redact_url_credentials("https://x.test/cb?access_token%5B%5D=ENC_BRACKET&view=public"),
            "https://x.test/cb?access_token%5B%5D=***&view=public"
        );
        assert_eq!(
            redact_url_credentials(
                "https://x.test/cb?access_token%5B0%5D=ENC_INDEX_SECRET&view=public"
            ),
            "https://x.test/cb?access_token%5B0%5D=***&view=public"
        );
        assert_eq!(
            redact_query_string("access_token[0]=SECRET&view=public"),
            "access_token[0]=***&view=public"
        );
    }

    #[test]
    fn mask_url_credentials_hides_http_userinfo_and_keeps_the_path() {
        assert_eq!(
            mask_url_credentials("https://user:pass@github.com/owner/repo"),
            "https://***@github.com/owner/repo"
        );
        assert_eq!(
            mask_url_credentials("https://token@github.com/owner/repo"),
            "https://***@github.com/owner/repo"
        );
        assert_eq!(
            mask_url_credentials("http://user:pass@127.0.0.1:8080/x?token=SECRET"),
            "http://***@127.0.0.1:8080/x?token=***"
        );
    }

    #[test]
    fn mask_url_credentials_keeps_a_non_http_username_and_masks_its_password() {
        assert_eq!(
            mask_url_credentials("ssh://git@github.com/owner/repo.git"),
            "ssh://git@github.com/owner/repo.git"
        );
        assert_eq!(
            mask_url_credentials("ssh://git:pass@github.com/owner/repo.git"),
            "ssh://git:***@github.com/owner/repo.git"
        );
    }

    #[test]
    fn mask_url_credentials_masks_less_common_credential_parameters() {
        assert_eq!(
            mask_url_credentials("https://x.test/cb?rlkey=SECRET&dl=1"),
            "https://x.test/cb?rlkey=***&dl=1"
        );
        assert_eq!(
            mask_url_credentials("https://x.test/cb?RLKEY=SECRET&dl=1"),
            "https://x.test/cb?RLKEY=***&dl=1"
        );
        assert_eq!(
            mask_url_credentials("https://x.test/cb?token[]=SECRET&view=public"),
            "https://x.test/cb?token[]=***&view=public"
        );
        assert_eq!(
            mask_url_credentials("https://x.test/cb?access_token[]=SECRET&view=public"),
            "https://x.test/cb?access_token[]=***&view=public"
        );
    }

    #[test]
    fn mask_url_credentials_shows_ordinary_sources_as_written() {
        for source in [
            "owner/repo/skill",
            "git@github.com:owner/repo.git",
            "ssh://git@github.com/owner/repo.git",
            "https://github.com/@scope/pkg?ref=main#readme",
            "https://example.org/a?raw=1&dl=0",
            "mail me at a@b.com",
        ] {
            assert_eq!(mask_url_credentials(source), source, "{source}");
        }
    }

    #[test]
    fn reusable_source_names_the_original_link_only_when_credentials_were_masked() {
        assert_eq!(reusable_source("owner/repo/skill"), "owner/repo/skill");
        assert_eq!(
            reusable_source("ssh://git@github.com/owner/repo.git"),
            "ssh://git@github.com/owner/repo.git"
        );
        assert_eq!(
            reusable_source("https://user:pass@github.com/owner/repo"),
            "<your original link>"
        );
        assert_eq!(
            reusable_source("https://x.test/cb?token=SECRET"),
            "<your original link>"
        );
    }

    #[test]
    fn similarly_named_public_array_parameters_remain_unchanged() {
        let text = "/metrics?token_count=17&session_id=public&token_count[]=23&access_tokenized[]=public&token%5B_count=17&token%5B%5D_count=17";
        assert_eq!(redact_url_credentials(text), text);
    }

    #[test]
    fn program_text_is_not_mistaken_for_a_query_string() {
        for source in [
            "const token=[];token[0]===42&&next();",
            "const y=ready?token[0]=1:2;",
            "if(ok){password[i]=input[i];secret[key]=value}",
            "function reset!(token);token[]=0;end",
            "void main(){int[4] token;token[]=42;}",
        ] {
            assert_eq!(redact_url_credentials(source), source, "{source}");
        }
    }

    #[test]
    fn nested_callback_credentials_are_masked_without_masking_public_values() {
        assert_eq!(
            redact_url_credentials(
                "https://x.test/?urls[]=https://y.test/cb?access_token=NESTED_SECRET&view=public"
            ),
            "https://x.test/?urls[]=https://y.test/cb?access_token=***&view=public"
        );
        assert_eq!(
            redact_url_credentials(
                "https://x.test/?urls[]=https://y.test/cb?access_token[]=SECRET&view=public"
            ),
            "https://x.test/?urls[]=https://y.test/cb?access_token[]=***&view=public"
        );
        assert_eq!(
            redact_url_credentials("?items[]=/a?urls[]=/b?token[]=SECRET#frag"),
            "?items[]=/a?urls[]=/b?token[]=***#frag"
        );
        assert_eq!(
            redact_url_credentials("?access_token[]=ab?view[]=SECRET&view[]=public"),
            "?access_token[]=***&view[]=public"
        );
    }

    #[test]
    fn named_bracket_segments_keep_their_classification() {
        for key in [
            "user%5Bprivate_key%5D",
            "aws%5Bsecret_access_key%5D",
            "user%5Bprivate%5D%5Bkey%5D",
            "user%5Bprivate_key%5D%5B%5D",
            "user%5Bprivate_key%5D%5B0%5D",
        ] {
            assert_eq!(
                redact_url_credentials(&format!(
                    "https://x.test/cb?{key}=NESTED_KEY_SECRET&view=public"
                )),
                format!("https://x.test/cb?{key}=***&view=public")
            );
        }
    }

    #[test]
    fn array_values_follow_the_scalar_apostrophe_rule() {
        assert_eq!(
            redact_url_credentials("/cb?access_token[]=abc'tailSECRET&view=public"),
            "/cb?access_token[]=***&view=public"
        );
        assert_eq!(
            redact_url_credentials("/cb?access_token[]='abcSECRET&view=public"),
            "/cb?access_token[]=***&view=public"
        );
        assert_eq!(
            redact_url_credentials("open('/cb?access_token[]=abc').strip()"),
            "open('/cb?access_token[]=***').strip()"
        );
    }

    #[test]
    fn html_escaped_ampersands_separate_array_parameters() {
        for ampersand in ["&amp;", "&AMP;", "&#38;", "&#038;", "&#x26;", "&#X26;"] {
            let text = format!(
                "<a href=\"https://x.test/cb?urls[]=/b?a=1{ampersand}token[]=SECRET{ampersand}view[]=public\">;token[]=0;"
            );
            assert_eq!(redact_url_credentials(&text), text.replace("SECRET", "***"));
        }
    }

    #[test]
    fn long_public_chains_and_bracket_runs_stay_linear_and_unchanged() {
        let chain = format!("/m{}&token[]=SECRET", "?a[]=b".repeat(20_000));
        assert_eq!(
            redact_url_credentials(&chain),
            format!("/m{}&token[]=***", "?a[]=b".repeat(20_000))
        );
        let encoded = format!("/m?a{}x=1", "%5B%5D".repeat(20_000));
        assert_eq!(redact_url_credentials(&encoded), encoded.as_str());
    }

    #[test]
    fn url_userinfo_credentials_are_masked() {
        assert_eq!(
            redact_url_credentials("//user:NET_SECRET@x.test/path"),
            "//***:***@x.test/path"
        );
    }

    #[test]
    fn constant_time_comparisons_handle_unicode_and_length_differences() {
        assert!(constant_time_eq("pairing", "pairing"));
        assert!(!constant_time_eq("pairing", "pairinG"));
        assert!(!constant_time_eq("pairing", "pairing2"));
        assert!(!constant_time_eq("", "x"));
        assert!(constant_time_credential_eq("pässword🔐", "pässword🔐"));
        assert!(!constant_time_credential_eq("pässword🔐", "password🔐"));
    }

    #[test]
    fn normalized_sign_in_text_matches_canonical_compositions() {
        assert!(constant_time_normalized_text_eq("café", "cafe\u{301}"));
        assert!(!constant_time_normalized_text_eq("café", "cafe"));
        assert!(constant_time_normalized_text_eq("🔐 sign-in", "🔐 sign-in"));
    }

    #[test]
    fn sign_in_state_requires_a_present_non_empty_expectation() {
        assert!(constant_time_sign_in_state_matches(
            Some("state"),
            Some("state")
        ));
        assert!(!constant_time_sign_in_state_matches(
            Some("state"),
            Some("STATE")
        ));
        assert!(!constant_time_sign_in_state_matches(None, Some("state")));
        assert!(!constant_time_sign_in_state_matches(Some("state"), None));
        assert!(!constant_time_sign_in_state_matches(Some(""), Some("")));
        assert!(!constant_time_sign_in_state_matches(
            Some("state"),
            Some("state\0")
        ));
    }

    #[test]
    fn portal_host_helpers_recognize_stale_and_lookalike_names() {
        assert!(is_stale_portal_host("api.nousresearch.com"));
        assert!(is_stale_portal_host("API.NOUSRESEARCH.COM."));
        assert!(!is_stale_portal_host("portal.nousresearch.com"));
        assert!(looks_like_allowed_host(
            "portal.nousresearch.com.evil.test",
            NOUS_PORTAL_ALLOWED_HOSTS
        ));
        assert!(!looks_like_allowed_host(
            "portal.nousresearch.com",
            NOUS_PORTAL_ALLOWED_HOSTS
        ));
    }

    #[test]
    fn canonical_query_parameter_names_drop_only_array_suffixes() {
        assert_eq!(
            canonical_query_parameter_name("access_token[]"),
            "access_token"
        );
        assert_eq!(
            canonical_query_parameter_name("access_token[0]"),
            "access_token"
        );
        assert_eq!(
            canonical_query_parameter_name("user[private_key][]"),
            "user[private_key]"
        );
        assert!(is_sensitive_query_parameter("client%2Dsecret"));
        assert!(is_sensitive_query_parameter("api_key_value"));
        assert!(is_sensitive_query_parameter("passwordValue"));
        assert!(!is_sensitive_query_parameter("token_count"));
        assert!(!is_sensitive_query_parameter("access_tokenized"));
    }
}
