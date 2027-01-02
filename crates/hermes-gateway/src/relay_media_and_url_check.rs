//! Relay pass-through media address policy, proxy environment handling, and off-loop URL checks.
//!
//! Rust port of upstream PRs #176246 (`gateway/relay/media.py`,
//! `gateway/relay/adapter.py`, `gateway/relay/adapter_inbound_media.py`,
//! `agent/vision_message_prep.py`) and #176256 (`utils/url_safety.py`,
//! `gateway/platforms/base.py`, `gateway/platforms/event.py`,
//! `plugins/platforms/*/adapter*.py`, `plugins/web/firecrawl/provider.py`).
//!
//! Pass-through attachments (a CDN URL the platform forwarded) are fetched from
//! public addresses only unless the routed caller profile explicitly opts into
//! private addresses. A profile that cannot be read loses only its private-address
//! opt-out and fails closed to public-only. A refused URL is dropped from the turn
//! with a content-free note, while a public URL that merely failed stays a URL. One
//! attachment's error never discards the others.
//!
//! `socks://` proxies and bracketed `NO_PROXY` entries are understood; an invalid
//! `NO_PROXY` host is skipped rather than fatal to every download, and a proxy
//! setting that cannot be used costs only the downloads it applies to. The proxy
//! environment is never rewritten in place.
//!
//! URL safety validation performs blocking DNS resolution and therefore runs off
//! the async event loop through `spawn_blocking`. Every adapter rechecks its
//! connection state after the awaited check, and the resolved peer address is
//! validated again before a connection is dialed.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::net::{IpAddr, SocketAddr, ToSocketAddrs as _};
use std::sync::Arc;

use hermes_security::SsrfPolicy;
use hermes_security::ssrf::sanitize_url_for_error;
use serde_json::Value;
use thiserror::Error;

/// Content-free note appended when an inbound attachment cannot be retrieved.
pub const ATTACHMENT_MISSING_NOTE: &str =
    "[The user sent an attachment (file) that could not be retrieved.]";

/// Maximum redirects followed for one public pass-through download.
pub const MAX_PUBLIC_REDIRECTS: usize = 5;

/// Maximum bytes fetched for one pass-through attachment.
pub const MAX_PUBLIC_MEDIA_BYTES: usize = 128 * 1024 * 1024;

/// How a profile answered the `security.allow_private_urls` question.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrivateAddressSetting {
    /// The profile explicitly opted into private addresses.
    Allow,
    /// The profile denies private addresses.
    #[default]
    Deny,
    /// The profile could not be read now; treated as public-only.
    Unavailable,
}

impl PrivateAddressSetting {
    /// Whether private addresses may be dialed under `public_only` and this setting.
    ///
    /// `Unavailable` fails closed to public-only.
    #[must_use]
    pub const fn allows_private(self, public_only: bool) -> bool {
        !public_only && matches!(self, Self::Allow)
    }
}

/// Verdict of one URL safety check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UrlVerdict {
    /// The URL is safe to fetch.
    Safe,
    /// DNS did not answer for a hostname: not fetched, but not proven internal.
    Unresolved,
    /// The URL is malformed, on a refused scheme, or resolves to a blocked address.
    Blocked,
}

/// Why a DNS lookup failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("DNS lookup failed")]
pub struct DnsFailure;

/// Blocking DNS resolver used by URL safety checks.
pub trait UrlResolver: Send + Sync {
    /// Resolve `host` on `port` to IP addresses.
    fn resolve(&self, host: &str, port: u16) -> Result<Vec<IpAddr>, DnsFailure>;
}

/// Closure-backed resolver for tests and injected host resolvers.
pub struct ResolverFn<F>(pub F);

impl<F> UrlResolver for ResolverFn<F>
where
    F: Fn(&str, u16) -> Result<Vec<IpAddr>, DnsFailure> + Send + Sync,
{
    fn resolve(&self, host: &str, port: u16) -> Result<Vec<IpAddr>, DnsFailure> {
        (self.0)(host, port)
    }
}

/// Resolver backed by the operating system's blocking `getaddrinfo`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemResolver;

impl UrlResolver for SystemResolver {
    fn resolve(&self, host: &str, port: u16) -> Result<Vec<IpAddr>, DnsFailure> {
        let addresses = (host, port).to_socket_addrs().map_err(|_| DnsFailure)?;
        let mut ips = Vec::new();
        for address in addresses {
            let ip = address.ip();
            if !ips.contains(&ip) {
                ips.push(ip);
            }
        }
        Ok(ips)
    }
}

/// Inputs to one URL safety verdict.
pub struct UrlSafetyContext<'a> {
    /// Ignore profile opt-outs and require public addresses.
    pub public_only: bool,
    /// The routed caller profile's private-address setting.
    pub setting: PrivateAddressSetting,
    /// Whether a proxy is configured. Only a caller that explicitly allows
    /// private addresses hands the resolution of an unresolvable host to it.
    pub proxy_configured: bool,
    /// Blocking resolver used for host lookup.
    pub resolver: &'a dyn UrlResolver,
}

fn raw_authority_is_ambiguous(raw: &str) -> bool {
    let trimmed = raw.trim_matches(|character: char| character.is_ascii_whitespace());
    let Some((scheme, remainder)) = trimmed.split_once("://") else {
        return true;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return true;
    }
    let end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let authority = &remainder[..end];
    authority.is_empty()
        || authority.contains('@')
        || authority.contains('\\')
        || authority.contains('%')
        || authority
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
}

/// Verdict for a host whose addresses could not be resolved here.
///
/// Only a caller that explicitly allows private addresses hands the resolution to
/// its proxy. Every other policy fails closed: nothing proves the host is public,
/// so an unconditional public-only policy is never relaxed by a proxy setting.
fn unresolved_verdict(context: &UrlSafetyContext<'_>) -> UrlVerdict {
    if context.proxy_configured && context.setting.allows_private(context.public_only) {
        return UrlVerdict::Safe;
    }
    UrlVerdict::Unresolved
}

/// Check one URL against the SSRF policy, returning a three-way verdict.
///
/// Literal host syntax and unconditional metadata blocks are enforced even with
/// `allow_private_urls`. DNS is resolved and every answer validated unless the
/// caller opted into private addresses (and `public_only` is false). A hostname
/// that does not resolve is `Unresolved`; a literal private address is `Blocked`.
#[must_use]
pub fn check_url(raw: &str, context: &UrlSafetyContext<'_>) -> UrlVerdict {
    if raw_authority_is_ambiguous(raw) {
        return UrlVerdict::Blocked;
    }
    let allow_private = context.setting.allows_private(context.public_only);
    let Ok(url) = reqwest::Url::parse(raw) else {
        return UrlVerdict::Blocked;
    };
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return UrlVerdict::Blocked;
    }
    if SsrfPolicy::validate_url(raw, allow_private).is_err() {
        return UrlVerdict::Blocked;
    }
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return UrlVerdict::Blocked;
    };
    let literal_host = host.trim_start_matches('[').trim_end_matches(']');
    if literal_host.parse::<IpAddr>().is_ok() {
        return UrlVerdict::Safe;
    }
    let port = url
        .port_or_known_default()
        .unwrap_or(if scheme == "https" { 443 } else { 80 });
    let Ok(addresses) = context.resolver.resolve(host, port) else {
        return unresolved_verdict(context);
    };
    if addresses.is_empty() {
        return unresolved_verdict(context);
    }
    let socket_addresses: Vec<SocketAddr> = addresses
        .iter()
        .map(|ip| SocketAddr::new(*ip, port))
        .collect();
    if SsrfPolicy::validate_resolved_addrs(&socket_addresses, allow_private).is_err() {
        return UrlVerdict::Blocked;
    }
    UrlVerdict::Safe
}

/// Whether `raw` is safe to fetch (`Safe` only; unresolved fails closed).
#[must_use]
pub fn is_safe_url(raw: &str, context: &UrlSafetyContext<'_>) -> bool {
    check_url(raw, context) == UrlVerdict::Safe
}

/// Why a pass-through attachment URL or connection was refused or failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MediaUrlError {
    /// The URL, a redirect, or the address dialed is not public.
    #[error("not an http(s) URL on a public address: {url}")]
    Refused {
        /// Sanitized URL origin.
        url: String,
    },
    /// The host did not resolve.
    #[error("host did not resolve: {url}")]
    Unresolved {
        /// Sanitized URL origin.
        url: String,
    },
}

impl MediaUrlError {
    /// Whether this error refused the URL (it must not stay in the turn) rather than
    /// merely failing a download (a public URL may stay a URL).
    #[must_use]
    pub const fn is_refused(&self) -> bool {
        matches!(self, Self::Refused { .. })
    }
}

fn refuse_or_unresolved(raw: &str, verdict: UrlVerdict) -> Result<(), MediaUrlError> {
    let safe_url = sanitize_url_for_error(raw);
    match verdict {
        UrlVerdict::Safe => Ok(()),
        UrlVerdict::Blocked => Err(MediaUrlError::Refused { url: safe_url }),
        UrlVerdict::Unresolved => Err(MediaUrlError::Unresolved { url: safe_url }),
    }
}

/// Require `raw` to be an http(s) URL on a public address.
pub fn require_public_url(raw: &str, context: &UrlSafetyContext<'_>) -> Result<(), MediaUrlError> {
    refuse_or_unresolved(raw, check_url(raw, context))
}

/// Extract a redirect target from HTTP headers, case-insensitively.
#[must_use]
pub fn redirect_location_from_headers(headers: &[(String, String)]) -> Option<String> {
    headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("location"))
        .map(|(_, value)| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Resolve a redirect `location` against `base`, returning the absolute target.
#[must_use]
pub fn resolve_redirect_target(base: &str, location: Option<&str>) -> Option<String> {
    let location = location?.trim();
    if location.is_empty() {
        return None;
    }
    let base = reqwest::Url::parse(base).ok()?;
    base.join(location).ok().map(|url| url.to_string())
}

/// Validate one redirect target against the policy.
///
/// Returns `Ok(Some(target))` for an approved redirect, `Ok(None)` when there is no
/// redirect, and the refusal/failure error otherwise.
pub fn check_redirect_target(
    base: &str,
    location: Option<&str>,
    context: &UrlSafetyContext<'_>,
) -> Result<Option<String>, MediaUrlError> {
    let Some(location) = location else {
        return Ok(None);
    };
    let Some(target) = resolve_redirect_target(base, Some(location)) else {
        return Err(MediaUrlError::Unresolved {
            url: sanitize_url_for_error(base),
        });
    };
    require_public_url(&target, context)?;
    Ok(Some(target))
}

/// Resolve and validate the addresses a connection to `raw` would dial.
///
/// This is the connect-time recheck after the URL safety verdict: a hostname can
/// answer differently between the pre-flight lookup and the connection.
pub fn planned_dial_addresses(
    raw: &str,
    context: &UrlSafetyContext<'_>,
) -> Result<Vec<IpAddr>, MediaUrlError> {
    let allow_private = context.setting.allows_private(context.public_only);
    let url = reqwest::Url::parse(raw).map_err(|_| MediaUrlError::Refused {
        url: sanitize_url_for_error(raw),
    })?;
    let scheme = url.scheme();
    if scheme != "http" && scheme != "https" {
        return Err(MediaUrlError::Refused {
            url: sanitize_url_for_error(raw),
        });
    }
    if SsrfPolicy::validate_url(raw, allow_private).is_err() {
        return Err(MediaUrlError::Refused {
            url: sanitize_url_for_error(raw),
        });
    }
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return Err(MediaUrlError::Refused {
            url: sanitize_url_for_error(raw),
        });
    };
    let literal = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = literal.parse::<IpAddr>() {
        let port = url
            .port_or_known_default()
            .unwrap_or(if scheme == "https" { 443 } else { 80 });
        let socket = SocketAddr::new(ip, port);
        SsrfPolicy::validate_resolved_addrs(&[socket], allow_private).map_err(|_| {
            MediaUrlError::Refused {
                url: sanitize_url_for_error(raw),
            }
        })?;
        return Ok(vec![ip]);
    }
    let port = url
        .port_or_known_default()
        .unwrap_or(if scheme == "https" { 443 } else { 80 });
    let addresses =
        context
            .resolver
            .resolve(host, port)
            .map_err(|_| MediaUrlError::Unresolved {
                url: sanitize_url_for_error(raw),
            })?;
    if addresses.is_empty() {
        return Err(MediaUrlError::Unresolved {
            url: sanitize_url_for_error(raw),
        });
    }
    let sockets: Vec<SocketAddr> = addresses
        .iter()
        .map(|ip| SocketAddr::new(*ip, port))
        .collect();
    SsrfPolicy::validate_resolved_addrs(&sockets, allow_private).map_err(|_| {
        MediaUrlError::Refused {
            url: sanitize_url_for_error(raw),
        }
    })?;
    Ok(addresses)
}

/// Declared `Content-Length` state for a public download response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentLength {
    /// No header was present.
    Missing,
    /// A positive or zero integer length.
    Valid(u64),
    /// The header existed but was not a valid integer.
    Invalid,
}

/// Result of one simulated pass-through HTTP request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchOutcome {
    /// A 3xx redirect with its `Location` header.
    Redirect(Option<String>),
    /// A 2xx body with declared length and content headers.
    Body {
        /// Declared content length.
        declared_length: ContentLength,
        /// Raw body bytes.
        body: Vec<u8>,
        /// `Content-Type` header, when present.
        content_type: Option<String>,
        /// `Content-Disposition` header, when present.
        content_disposition: Option<String>,
    },
    /// The request failed (network error, 404, 5xx).
    Failed,
}

/// Downloaded public attachment bytes and headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadedBytes {
    /// Raw bytes.
    pub bytes: Vec<u8>,
    /// `Content-Type` header, when present.
    pub content_type: Option<String>,
    /// `Content-Disposition` header, when present.
    pub content_disposition: Option<String>,
}

/// Result of one public pass-through download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicDownloadOutcome {
    /// The download completed within the size cap.
    Success(DownloadedBytes),
    /// A public URL failed (network, status, malformed body, size cap).
    Failed,
    /// The URL, redirect, or dialed address was refused: it must not stay in the turn.
    Refused(MediaUrlError),
}

fn outcome_from_media_error(error: MediaUrlError) -> PublicDownloadOutcome {
    if error.is_refused() {
        PublicDownloadOutcome::Refused(error)
    } else {
        PublicDownloadOutcome::Failed
    }
}

/// Download a public pass-through attachment with redirect, proxy, size, and
/// connect-time address checks.
///
/// `fetch` stands in for the HTTP transport and receives the URL, the selected
/// proxy route, and the vetted `dial_addresses`. The URL is checked before each
/// fetch, redirects are resolved and checked again, and the addresses are resolved
/// and validated immediately before the request. The transport must connect to one
/// of `dial_addresses` (or hand exactly those addresses to its proxy) instead of
/// resolving the hostname again, so a name that answers differently at connect
/// time cannot redirect the download.
pub fn perform_public_download<F>(
    url: &str,
    context: &UrlSafetyContext<'_>,
    proxy_plan: Option<&ProxyPlan>,
    max_bytes: usize,
    max_redirects: usize,
    mut fetch: F,
) -> PublicDownloadOutcome
where
    F: FnMut(&str, &ProxyRoute, &[IpAddr]) -> FetchOutcome,
{
    if let Err(error) = require_public_url(url, context) {
        return outcome_from_media_error(error);
    }
    let mut current = url.to_owned();
    let mut redirects = 0_usize;
    loop {
        let dial_addresses = match planned_dial_addresses(&current, context) {
            Ok(addresses) => addresses,
            Err(error) => return outcome_from_media_error(error),
        };
        let route = proxy_plan.map_or(ProxyRoute::Direct, |plan| plan.route_for_url(&current));
        if route == ProxyRoute::Reject {
            return PublicDownloadOutcome::Failed;
        }
        match fetch(&current, &route, &dial_addresses) {
            FetchOutcome::Failed => return PublicDownloadOutcome::Failed,
            FetchOutcome::Redirect(location) => {
                if redirects >= max_redirects {
                    return PublicDownloadOutcome::Failed;
                }
                redirects = redirects.saturating_add(1);
                let Some(target) = resolve_redirect_target(&current, location.as_deref()) else {
                    return PublicDownloadOutcome::Failed;
                };
                if let Err(error) = require_public_url(&target, context) {
                    return outcome_from_media_error(error);
                }
                current = target;
            }
            FetchOutcome::Body {
                declared_length,
                body,
                content_type,
                content_disposition,
            } => {
                if body.len() > max_bytes {
                    return PublicDownloadOutcome::Failed;
                }
                match declared_length {
                    ContentLength::Invalid => return PublicDownloadOutcome::Failed,
                    ContentLength::Valid(declared) => {
                        if declared > max_bytes as u64 || declared != body.len() as u64 {
                            return PublicDownloadOutcome::Failed;
                        }
                    }
                    ContentLength::Missing => {}
                }
                return PublicDownloadOutcome::Success(DownloadedBytes {
                    bytes: body,
                    content_type,
                    content_disposition,
                });
            }
        }
    }
}

/// Selected route for one URL under a [`ProxyPlan`].
#[derive(Clone, PartialEq, Eq)]
pub enum ProxyRoute {
    /// Dial directly, no proxy.
    Direct,
    /// Dial through a normalized proxy URL. The URL may carry credentials and its
    /// `Debug` form never prints them.
    Proxy(String),
    /// A proxy setting applies to this scheme but cannot be used, so the download
    /// fails rather than going around it.
    Reject,
}

impl fmt::Debug for ProxyRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Direct => formatter.write_str("Direct"),
            Self::Proxy(_) => formatter.write_str("Proxy(<redacted>)"),
            Self::Reject => formatter.write_str("Reject"),
        }
    }
}

impl fmt::Display for ProxyRoute {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Direct => formatter.write_str("direct"),
            Self::Proxy(_) => formatter.write_str("proxy(<redacted>)"),
            Self::Reject => formatter.write_str("reject"),
        }
    }
}

/// Proxy routes and exclusions derived from the process environment.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ProxyPlan {
    /// Scheme routes keyed `http://`, `https://`, or `all://`.
    pub routes: BTreeMap<String, ProxyRoute>,
    /// Validated `NO_PROXY` exclusions.
    pub exclusions: Vec<String>,
    /// Wildcard `NO_PROXY=*` disables every proxy route.
    pub disabled: bool,
    /// Debug notes that name only the affected scheme, never a proxy value.
    pub warnings: Vec<String>,
}

/// Case-insensitive proxy environment map keyed by uppercase variable name.
///
/// The `Debug` form never shows proxy credentials: every value is printed with
/// its `user:password@` part replaced.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProxyEnvironment {
    values: BTreeMap<String, String>,
}

/// `value` with any `user:password@` part before the host replaced.
///
/// Both the `scheme://user:password@host` spelling and a bare `user:password@host`
/// are covered; a value without credentials is returned unchanged.
#[must_use]
pub fn redact_proxy_credentials(value: &str) -> String {
    let (prefix, rest) = match value.split_once("://") {
        Some((scheme, rest)) => (format!("{scheme}://"), rest),
        None => (String::new(), value),
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(authority_end);
    match authority.rfind('@') {
        Some(at) => format!("{prefix}<redacted>@{}{}", &authority[at + 1..], tail),
        None => value.to_owned(),
    }
}

impl fmt::Debug for ProxyEnvironment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = formatter.debug_map();
        for (key, value) in &self.values {
            map.entry(key, &redact_proxy_credentials(value));
        }
        map.finish()
    }
}

impl ProxyEnvironment {
    /// Capture the current process proxy environment without mutating it.
    #[must_use]
    pub fn from_process() -> Self {
        let mut values = BTreeMap::new();
        for key in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
        ] {
            if let Ok(value) = std::env::var(key) {
                values.insert(key.to_owned(), value);
            }
        }
        Self { values }
    }

    /// Construct from explicit variable entries.
    #[must_use]
    pub fn from_entries<I, K, V>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        Self {
            values: entries
                .into_iter()
                .map(|(key, value)| (key.into(), value.into()))
                .collect(),
        }
    }

    fn get(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.values
            .get(&lower)
            .filter(|value| !value.is_empty())
            .or_else(|| self.values.get(name).filter(|value| !value.is_empty()))
            .map(String::as_str)
    }

    /// Raw proxy value for `http`, `https`, `all`, or `no`.
    #[must_use]
    pub fn proxy_value(&self, scheme: &str) -> Option<&str> {
        let key = match scheme {
            "http" => "HTTP_PROXY",
            "https" => "HTTPS_PROXY",
            "all" => "ALL_PROXY",
            "no" => "NO_PROXY",
            _ => return None,
        };
        self.get(key)
    }
}

/// Trim and join `NO_PROXY` entries, dropping blank ones.
#[must_use]
pub fn sanitize_no_proxy_entries(raw: &str) -> String {
    raw.split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .collect::<Vec<_>>()
        .join(",")
}

fn normalize_proxy_url(raw: Option<&str>) -> Option<String> {
    let raw = raw?.trim();
    if raw.is_empty() {
        return None;
    }
    let (scheme, rest) = raw.split_once("://")?;
    if scheme.is_empty()
        || !scheme.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || byte == b'+' || byte == b'-' || byte == b'.'
        })
    {
        return None;
    }
    let scheme_lower = scheme.to_ascii_lowercase();
    if scheme_lower == "socks" {
        return Some(format!("socks5://{rest}"));
    }
    Some(raw.to_owned())
}

fn proxy_url_usable(proxy: &str) -> bool {
    let Some((scheme, rest)) = proxy.split_once("://") else {
        return false;
    };
    if !matches!(
        scheme.to_ascii_lowercase().as_str(),
        "http" | "https" | "socks5" | "socks5h"
    ) {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_port)| host_port);
    if host_port.is_empty() {
        return false;
    }
    if let Some(stripped) = host_port.strip_prefix('[') {
        let Some((host, tail)) = stripped.split_once(']') else {
            return false;
        };
        if host.is_empty() {
            return false;
        }
        return tail.is_empty()
            || tail
                .strip_prefix(':')
                .is_some_and(|port| port.parse::<u16>().is_ok() && !port.is_empty());
    }
    if let Some((host, port)) = host_port.rsplit_once(':') {
        return !host.is_empty()
            && !port.is_empty()
            && port.parse::<u16>().is_ok()
            && !host.chars().any(char::is_whitespace);
    }
    !host_port.chars().any(char::is_whitespace)
}

fn normalize_idna_host(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim()
        .trim_matches(|character| character == '[' || character == ']');
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return None;
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return Some(ip.to_string());
    }
    let parsed = reqwest::Url::parse(&format!("http://{trimmed}")).ok()?;
    let host = parsed
        .host_str()?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() {
        return None;
    }
    for label in host.split('.') {
        if label.is_empty() || label.len() > 63 {
            return None;
        }
        if let Some(punycode) = label.strip_prefix("xn--")
            && punycode.len() < 3
        {
            return None;
        }
        if !label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        {
            return None;
        }
    }
    Some(host)
}

fn cidr_contains(network: &str, ip: IpAddr) -> Option<bool> {
    let (address, prefix) = network.split_once('/')?;
    let base: IpAddr = address.trim().parse().ok()?;
    let prefix: u8 = prefix.trim().parse().ok()?;
    match (base, ip) {
        (IpAddr::V4(base), IpAddr::V4(ip)) => {
            if prefix > 32 {
                return None;
            }
            let mask = if prefix == 0 {
                0
            } else {
                u32::MAX << (32 - u32::from(prefix))
            };
            Some((u32::from(base) & mask) == (u32::from(ip) & mask))
        }
        (IpAddr::V6(base), IpAddr::V6(ip)) => {
            if prefix > 128 {
                return None;
            }
            let mask = if prefix == 0 {
                0
            } else {
                u128::MAX << (128 - u32::from(prefix))
            };
            Some((u128::from(base) & mask) == (u128::from(ip) & mask))
        }
        _ => Some(false),
    }
}

fn validate_no_proxy_entry(entry: &str) -> Option<String> {
    let entry = entry.trim();
    if entry.is_empty() {
        return None;
    }
    if entry == "*" {
        return Some(entry.to_owned());
    }
    let stripped = entry
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(entry);
    if let Ok(ip) = stripped.parse::<IpAddr>() {
        return Some(ip.to_string());
    }
    if stripped.contains('/')
        && cidr_contains(stripped, IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)).is_some()
    {
        return Some(stripped.to_owned());
    }
    if entry.contains("://") {
        let parsed = reqwest::Url::parse(entry).ok()?;
        let host = parsed.host_str()?;
        if host.is_empty() {
            return None;
        }
        if let Some(label) = host.split('.').find(|label| label.starts_with("xn--"))
            && label.len() < 7
        {
            return None;
        }
        return Some(entry.to_owned());
    }
    if stripped.contains(':') && stripped.parse::<IpAddr>().is_err() {
        // A non-IPv6 host with a port or a wildcard port (``example:*``) excludes
        // nothing usable in this client and is skipped rather than fatal.
        if let Some((host, port)) = stripped.rsplit_once(':') {
            if port.parse::<u16>().is_err() {
                return None;
            }
            let host = normalize_idna_host(host)?;
            return Some(format!("{host}:{port}"));
        }
        return None;
    }
    normalize_idna_host(stripped)
}

/// Build proxy routes and exclusions from the proxy environment.
///
/// `socks://` and `socks5://` proxies are accepted. An unusable proxy setting
/// affects only the scheme it applies to; `ALL_PROXY` unusable is ignored just as
/// urllib ignores it. Invalid `NO_PROXY` hosts are skipped. The environment map is
/// never modified.
#[must_use]
pub fn environment_proxy_mounts(environment: &ProxyEnvironment) -> ProxyPlan {
    let no_proxy = environment.proxy_value("no").unwrap_or("");
    let cleaned_no_proxy = sanitize_no_proxy_entries(no_proxy);
    let mut exclusions = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in cleaned_no_proxy.split(',') {
        if let Some(valid) = validate_no_proxy_entry(entry) {
            if valid == "*" {
                return ProxyPlan {
                    routes: BTreeMap::new(),
                    exclusions: vec!["*".to_owned()],
                    disabled: true,
                    warnings: Vec::new(),
                };
            }
            // One membership check per entry; the first spelling of a host is kept.
            if seen.insert(valid.clone()) {
                exclusions.push(valid);
            }
        }
    }
    let mut routes = BTreeMap::new();
    let mut warnings = Vec::new();
    for scheme in ["http", "https", "all"] {
        let Some(raw) = environment.proxy_value(scheme) else {
            continue;
        };
        let normalized = normalize_proxy_url(Some(raw));
        let usable = normalized.as_deref().is_some_and(proxy_url_usable);
        if usable {
            if let Some(proxy) = normalized {
                routes.insert(format!("{scheme}://"), ProxyRoute::Proxy(proxy));
            }
        } else if scheme != "all" {
            // Never log the value: it can carry credentials.
            warnings.push(format!(
                "relay media: the {scheme} proxy setting is not one this client can use"
            ));
            routes.insert(format!("{scheme}://"), ProxyRoute::Reject);
        }
    }
    ProxyPlan {
        routes,
        exclusions,
        disabled: false,
        warnings,
    }
}

impl ProxyPlan {
    /// Whether `host` is excluded from the proxy.
    #[must_use]
    pub fn is_host_excluded(&self, host: &str) -> bool {
        if self.disabled {
            return true;
        }
        let Some(normalized_host) = normalize_idna_host(host) else {
            return false;
        };
        let host_ip = normalized_host.parse::<IpAddr>().ok();
        for entry in &self.exclusions {
            if entry == "*" {
                return true;
            }
            let entry_stripped = entry
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
                .unwrap_or(entry);
            if let Some(ip) = host_ip
                && let Some(matches) = cidr_contains(entry_stripped, ip)
                && matches
            {
                return true;
            }
            if entry.contains("://") {
                if let Ok(parsed) = reqwest::Url::parse(entry)
                    && parsed
                        .host_str()
                        .and_then(normalize_idna_host)
                        .is_some_and(|entry_host| entry_host == normalized_host)
                {
                    return true;
                }
                continue;
            }
            if let Some(ip) = host_ip
                && entry_stripped
                    .parse::<IpAddr>()
                    .is_ok_and(|entry_ip| entry_ip == ip)
            {
                return true;
            }
            let entry_host = match entry.rsplit_once(':') {
                Some((host_part, port_part))
                    if host_part.parse::<IpAddr>().is_err() && port_part.parse::<u16>().is_ok() =>
                {
                    host_part
                }
                _ => entry.as_str(),
            };
            let Some(entry_host) = normalize_idna_host(entry_host) else {
                continue;
            };
            let entry_domain = entry_host
                .trim_start_matches("*.")
                .trim_start_matches('.')
                .trim_start_matches('*');
            if !entry_domain.is_empty()
                && (normalized_host == entry_domain
                    || normalized_host.ends_with(&format!(".{entry_domain}")))
            {
                return true;
            }
        }
        false
    }

    /// Route for an explicit scheme and hostname.
    #[must_use]
    pub fn route_for(&self, scheme: &str, host: &str) -> ProxyRoute {
        if self.disabled || self.is_host_excluded(host) {
            return ProxyRoute::Direct;
        }
        let scheme_key = format!("{scheme}://");
        if let Some(route) = self.routes.get(&scheme_key) {
            return route.clone();
        }
        if let Some(route) = self.routes.get("all://") {
            return route.clone();
        }
        ProxyRoute::Direct
    }

    /// Route for a full URL, falling back to direct for unparseable URLs.
    #[must_use]
    pub fn route_for_url(&self, url: &str) -> ProxyRoute {
        let Ok(parsed) = reqwest::Url::parse(url) else {
            return ProxyRoute::Direct;
        };
        let Some(host) = parsed.host_str() else {
            return ProxyRoute::Direct;
        };
        self.route_for(parsed.scheme(), host)
    }
}

/// Whether `url` is an http(s) URL by scheme spelling.
#[must_use]
pub fn is_web_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// One downloaded attachment returned by a media client contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadedMedia {
    /// Local path of the downloaded file.
    pub path: String,
    /// Original filename beside the random local name.
    pub name: String,
}

/// Why a media client could not return a downloaded file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientDownloadError {
    /// The URL or dialed address was refused: the turn must not keep it.
    Refused,
    /// The profile config backend was unavailable; retry public-only.
    ConfigUnavailable,
    /// Any other failure costs this attachment only.
    Other,
}

/// Client contract used by inbound relay localization.
pub trait RelayMediaClientContract {
    /// Whether `url` is one of the connector's own re-host URLs.
    fn is_relay_media_url(&self, url: &str) -> bool;
    /// Download `url` to a local file. `public_only` ignores private-address opt-outs.
    fn download_with_name(
        &self,
        url: &str,
        suggested_name: Option<&str>,
        public_only: bool,
    ) -> Result<Option<DownloadedMedia>, ClientDownloadError>;
}

/// Inbound relay message event carrying parallel media metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RelayMessageEvent {
    /// Message text, including wordless attachment notes.
    pub text: String,
    /// Attachment URLs or local paths received on the wire.
    pub media_urls: Vec<String>,
    /// Parallel MIME types.
    pub media_types: Vec<String>,
    /// Parallel original filenames.
    pub media_filenames: Vec<String>,
    /// Parallel per-file text-inline flags; `None`/empty is the legacy unflagged form.
    pub media_text_inlined: Option<Vec<bool>>,
}

impl RelayMessageEvent {
    /// Construct an event with equal-length media arrays.
    #[must_use]
    pub fn new(text: impl Into<String>, media_urls: Vec<String>, media_types: Vec<String>) -> Self {
        let media_urls_len = media_urls.len();
        Self {
            text: text.into(),
            media_urls,
            media_types,
            media_filenames: vec![String::new(); media_urls_len],
            media_text_inlined: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct KeptMedia {
    url: String,
    mime: String,
    name: String,
    inlined: bool,
}

fn keep_media(event: &mut RelayMessageEvent, kept: &[KeptMedia], legacy_unflagged: bool) {
    let missing = event.media_urls.len().saturating_sub(kept.len());
    event.media_urls = kept.iter().map(|entry| entry.url.clone()).collect();
    event.media_types = kept.iter().map(|entry| entry.mime.clone()).collect();
    event.media_filenames = kept.iter().map(|entry| entry.name.clone()).collect();
    if legacy_unflagged {
        // Keep [] so a retry of a delivery committed before per-file flags matches.
        event.media_text_inlined = Some(Vec::new());
    } else {
        event.media_text_inlined = Some(kept.iter().map(|entry| entry.inlined).collect());
    }
    if missing > 0 {
        let mut lines = Vec::new();
        if !event.text.is_empty() {
            lines.push(event.text.clone());
        }
        for _ in 0..missing {
            lines.push(ATTACHMENT_MISSING_NOTE.to_owned());
        }
        event.text = lines.join("\n");
    }
}

fn may_stay_a_url(url: &str, policy: &RelayUrlPolicy<'_>) -> bool {
    if !is_web_url(url) {
        return false;
    }
    let context = policy.safety_context();
    check_url(url, &context) != UrlVerdict::Blocked
}

fn download_for_policy(
    client: &dyn RelayMediaClientContract,
    url: &str,
    suggested_name: Option<&str>,
    policy: &RelayUrlPolicy<'_>,
) -> Result<Option<DownloadedMedia>, ClientDownloadError> {
    let public_only = policy.public_only || policy.setting == PrivateAddressSetting::Unavailable;
    match client.download_with_name(url, suggested_name, public_only) {
        Err(ClientDownloadError::ConfigUnavailable) => {
            client.download_with_name(url, suggested_name, true)
        }
        other => other,
    }
}

/// Policy used while localizing one inbound relay event.
pub struct RelayUrlPolicy<'a> {
    /// Ignore profile opt-outs and require public addresses.
    pub public_only: bool,
    /// Routed caller profile private-address setting.
    pub setting: PrivateAddressSetting,
    /// Whether a proxy is configured for DNS delegation.
    pub proxy_configured: bool,
    /// Blocking resolver.
    pub resolver: &'a dyn UrlResolver,
}

impl RelayUrlPolicy<'_> {
    fn safety_context(&self) -> UrlSafetyContext<'_> {
        UrlSafetyContext {
            public_only: self.public_only,
            setting: self.setting,
            proxy_configured: self.proxy_configured,
            resolver: self.resolver,
        }
    }
}

/// Localize one inbound relay event's attachments.
///
/// Non-http(s) URLs (bare paths, `file:`) are dropped with a note even without a
/// client. A refused pass-through URL is dropped; a public URL that merely failed
/// stays as a URL; one attachment's failure never discards its siblings.
pub fn localize_inbound_media(
    event: &mut RelayMessageEvent,
    client: Option<&dyn RelayMediaClientContract>,
    policy: &RelayUrlPolicy<'_>,
) {
    let urls = event.media_urls.clone();
    if urls.is_empty() {
        return;
    }
    let types = event.media_types.clone();
    let names = event.media_filenames.clone();
    let legacy_unflagged = event.media_text_inlined.as_ref().is_none_or(Vec::is_empty);
    let flags = event.media_text_inlined.clone().unwrap_or_default();
    let mut localized = Vec::new();
    for (index, url) in urls.iter().enumerate() {
        if url.is_empty() || !is_web_url(url) {
            continue;
        }
        let mime = types.get(index).cloned().unwrap_or_default();
        let name = names.get(index).cloned().unwrap_or_default();
        let inlined = flags.get(index).copied().unwrap_or(false);
        let suggested_name = (!name.is_empty()).then_some(name.as_str());
        let Some(client) = client else {
            if !url.contains("/relay/media/") && may_stay_a_url(url, policy) {
                localized.push(KeptMedia {
                    url: url.clone(),
                    mime,
                    name,
                    inlined,
                });
            }
            continue;
        };
        match download_for_policy(client, url, suggested_name, policy) {
            Ok(Some(media)) => localized.push(KeptMedia {
                url: media.path,
                mime,
                name: media.name,
                inlined,
            }),
            Ok(None) => {
                if !client.is_relay_media_url(url) {
                    localized.push(KeptMedia {
                        url: url.clone(),
                        mime,
                        name,
                        inlined,
                    });
                }
            }
            Err(_) => {}
        }
    }
    keep_media(event, &localized, legacy_unflagged);
}

/// Outcome of entering and leaving the routed profile's scope around localization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteScopeLifecycle {
    /// No source or no scope callback: localize under the base policy.
    Unbound,
    /// Scope bound with the routed profile's setting (possibly unreadable).
    Bound(PrivateAddressSetting),
    /// Profile route was rejected before binding: drop every attachment.
    Rejected,
    /// Scope failed before binding: retry public-only.
    EnterFailed,
    /// Scope failed while leaving after localization: keep downloaded results.
    LeaveFailed(PrivateAddressSetting),
}

/// Localize inbound media under the routed caller profile's scope lifecycle.
///
/// A rejected profile route fetches nothing and drops every attachment with notes.
/// An unreadable profile costs only its private-address opt-out, failing closed to
/// public-only while connector re-host downloads still run. A teardown error after
/// binding keeps what was already downloaded. A base policy that requires public
/// addresses stays in force for every bound profile, whatever it allows.
pub fn localize_for_route(
    event: &mut RelayMessageEvent,
    client: Option<&dyn RelayMediaClientContract>,
    lifecycle: RouteScopeLifecycle,
    base_policy: &RelayUrlPolicy<'_>,
) {
    if event.media_urls.is_empty() {
        return;
    }
    match lifecycle {
        RouteScopeLifecycle::Rejected => {
            let legacy_unflagged = event.media_text_inlined.as_ref().is_none_or(Vec::is_empty);
            keep_media(event, &[], legacy_unflagged);
        }
        RouteScopeLifecycle::EnterFailed => {
            let public_policy = RelayUrlPolicy {
                public_only: true,
                setting: PrivateAddressSetting::Unavailable,
                proxy_configured: base_policy.proxy_configured,
                resolver: base_policy.resolver,
            };
            localize_inbound_media(event, client, &public_policy);
        }
        RouteScopeLifecycle::Bound(setting) | RouteScopeLifecycle::LeaveFailed(setting) => {
            // The base policy's `public_only` is unconditional: a profile that
            // allows private addresses opts out only for a caller that may opt out.
            let scoped_policy = RelayUrlPolicy {
                public_only: base_policy.public_only,
                setting,
                proxy_configured: base_policy.proxy_configured,
                resolver: base_policy.resolver,
            };
            localize_inbound_media(event, client, &scoped_policy);
        }
        RouteScopeLifecycle::Unbound => {
            localize_inbound_media(event, client, base_policy);
        }
    }
}

/// Checker closure invoked on a blocking worker thread.
#[derive(Clone)]
pub struct BlockingUrlChecker {
    check: Arc<dyn Fn(&str) -> bool + Send + Sync>,
}

impl fmt::Debug for BlockingUrlChecker {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BlockingUrlChecker(..)")
    }
}

impl BlockingUrlChecker {
    /// Wrap a blocking URL safety predicate.
    #[must_use]
    pub fn new<F>(check: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        Self {
            check: Arc::new(check),
        }
    }

    /// Run the blocking predicate off the async event loop.
    ///
    /// A worker panic fails closed (`false`).
    pub async fn check_off_loop(&self, url: &str) -> bool {
        let url = url.to_owned();
        let check = Arc::clone(&self.check);
        tokio::task::spawn_blocking(move || check(&url))
            .await
            .unwrap_or_default()
    }
}

/// Run an arbitrary blocking URL check off the async event loop.
///
/// A worker panic yields `None`, which callers must treat as unsafe.
pub async fn run_blocking_url_check<T, F>(check: F) -> Option<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    tokio::task::spawn_blocking(check).await.ok()
}

/// Run a full URL safety check (including blocking DNS) off the async event loop.
///
/// A worker failure fails closed to `Blocked`.
pub async fn check_url_off_loop(
    raw: &str,
    public_only: bool,
    setting: PrivateAddressSetting,
    proxy_configured: bool,
    resolver: Arc<dyn UrlResolver>,
) -> UrlVerdict {
    let raw = raw.to_owned();
    let context_owned = (raw, public_only, setting, proxy_configured, resolver);
    let result = tokio::task::spawn_blocking(move || {
        let (raw, public_only, setting, proxy_configured, resolver) = context_owned;
        let context = UrlSafetyContext {
            public_only,
            setting,
            proxy_configured,
            resolver: resolver.as_ref(),
        };
        check_url(&raw, &context)
    })
    .await;
    result.unwrap_or(UrlVerdict::Blocked)
}

/// Async boolean URL safety check whose blocking DNS work runs off the loop.
pub async fn async_is_safe_url(
    raw: &str,
    public_only: bool,
    setting: PrivateAddressSetting,
    proxy_configured: bool,
    resolver: Arc<dyn UrlResolver>,
) -> bool {
    check_url_off_loop(raw, public_only, setting, proxy_configured, resolver).await
        == UrlVerdict::Safe
}

/// Recheck the resolved peer address off the loop after the URL check.
///
/// Performs the pre-flight verdict and the connect-time address recheck, both on
/// blocking worker threads. A name that resolves publicly once and privately at
/// connect time is refused; a name that stops resolving at connect time fails as
/// unresolved rather than being refused.
pub async fn check_url_then_peer_off_loop(
    raw: &str,
    public_only: bool,
    setting: PrivateAddressSetting,
    proxy_configured: bool,
    resolver: Arc<dyn UrlResolver>,
) -> Result<Vec<IpAddr>, MediaUrlError> {
    let raw = raw.to_owned();
    let resolver_for_check = Arc::clone(&resolver);
    let verdict = check_url_off_loop(
        &raw,
        public_only,
        setting,
        proxy_configured,
        resolver_for_check,
    )
    .await;
    refuse_or_unresolved(&raw, verdict)?;
    let raw_for_dial = raw;
    tokio::task::spawn_blocking(move || {
        let context = UrlSafetyContext {
            public_only,
            setting,
            proxy_configured,
            resolver: resolver.as_ref(),
        };
        planned_dial_addresses(&raw_for_dial, &context)
    })
    .await
    .map_err(|_| MediaUrlError::Refused {
        url: "<worker unavailable>".to_owned(),
    })?
}

/// One adapter media path whose URL checks must stay off the loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterUrlPath {
    /// Shared `cache_media_from_url` downloader.
    CacheMediaFromUrl,
    /// Discord URL image read with redirect guard.
    DiscordReadImage,
    /// Discord document attachment fetch.
    DiscordDocument,
    /// Discord batch image send.
    DiscordBatchImage,
    /// Discord URL media send.
    DiscordUrlMedia,
    /// Matrix `send_image`.
    MatrixSendImage,
    /// Matrix external media download.
    MatrixDownloadMedia,
    /// Mattermost URL file send.
    MattermostSendFile,
    /// Mattermost batch image load.
    MattermostBatchImage,
    /// Slack `send_image`.
    SlackSendImage,
    /// Slack file download.
    SlackDownloadFile,
    /// Slack batch image upload.
    SlackBatchImage,
    /// Teams attachment fetch.
    TeamsAttachment,
    /// Telegram `send_image`.
    TelegramSendImage,
    /// Firecrawl scrape redirect check.
    FirecrawlScrape,
}

impl AdapterUrlPath {
    /// Stable label for diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CacheMediaFromUrl => "cache_media_from_url",
            Self::DiscordReadImage => "discord_read_image",
            Self::DiscordDocument => "discord_document",
            Self::DiscordBatchImage => "discord_batch_image",
            Self::DiscordUrlMedia => "discord_url_media",
            Self::MatrixSendImage => "matrix_send_image",
            Self::MatrixDownloadMedia => "matrix_download_media",
            Self::MattermostSendFile => "mattermost_send_file",
            Self::MattermostBatchImage => "mattermost_batch_image",
            Self::SlackSendImage => "slack_send_image",
            Self::SlackDownloadFile => "slack_download_file",
            Self::SlackBatchImage => "slack_batch_image",
            Self::TeamsAttachment => "teams_attachment",
            Self::TelegramSendImage => "telegram_send_image",
            Self::FirecrawlScrape => "firecrawl_scrape",
        }
    }

    /// Number of checks the path performs up to and including the first redirect hop.
    #[must_use]
    pub const fn checks_up_to_first_redirect(self) -> usize {
        match self {
            Self::CacheMediaFromUrl
            | Self::DiscordReadImage
            | Self::MatrixDownloadMedia
            | Self::SlackSendImage
            | Self::SlackBatchImage
            | Self::TeamsAttachment => 2,
            Self::SlackDownloadFile => 3,
            Self::DiscordDocument
            | Self::DiscordBatchImage
            | Self::DiscordUrlMedia
            | Self::MatrixSendImage
            | Self::MattermostSendFile
            | Self::MattermostBatchImage
            | Self::TelegramSendImage
            | Self::FirecrawlScrape => 1,
        }
    }
}

/// Outcome of one adapter URL+safety+connection guard sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterUrlDecision {
    /// Connection stayed up and every checked URL was safe.
    Proceed,
    /// The adapter disconnected before or during an awaited URL check.
    NotConnected,
    /// A URL or redirect was unsafe. Callers use their platform fallback (base text
    /// send or warning), never a download.
    Blocked,
}

impl AdapterUrlDecision {
    /// Whether a blocked result may fall back to a text send.
    #[must_use]
    pub const fn allows_link_fallback(self) -> bool {
        matches!(self, Self::Blocked)
    }
}

/// Inputs to one adapter URL guard contract invocation.
pub struct AdapterUrlRequest<'a> {
    /// Adapter media path being exercised.
    pub path: AdapterUrlPath,
    /// Initial URL.
    pub url: &'a str,
    /// Redirect target URLs in hop order for paths that follow redirects.
    pub redirect_targets: &'a [&'a str],
    /// Whether the adapter was connected before the first check.
    pub connected_before: bool,
    /// Probe invoked after every awaited URL check to recheck the connection.
    pub probe_connection: &'a dyn Fn() -> bool,
}

/// Result of an adapter URL guard invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdapterUrlOutcome {
    /// Final decision.
    pub decision: AdapterUrlDecision,
    /// Number of URL checks that ran.
    pub checks_run: usize,
}

/// Run an adapter's URL checks off the event loop and recheck the connection after
/// every awaited check.
///
/// Mattermost, Discord, Slack, Telegram, Teams, and Firecrawl all share this
/// contract: no URL check blocks the loop, a disconnect that lands during the
/// check reports `NotConnected` before any download or fallback, and a blocked URL
/// reports `Blocked`.
pub async fn run_adapter_url_contract(
    request: AdapterUrlRequest<'_>,
    checker: &BlockingUrlChecker,
) -> AdapterUrlOutcome {
    if !request.connected_before {
        return AdapterUrlOutcome {
            decision: AdapterUrlDecision::NotConnected,
            checks_run: 0,
        };
    }
    let expected_checks = request.path.checks_up_to_first_redirect();
    let mut checks_run = 0_usize;
    for index in 0..expected_checks {
        let target = if index == 0 {
            request.url
        } else {
            request
                .redirect_targets
                .get(index - 1)
                .copied()
                .unwrap_or(request.url)
        };
        let safe = checker.check_off_loop(target).await;
        checks_run = checks_run.saturating_add(1);
        if !(request.probe_connection)() {
            return AdapterUrlOutcome {
                decision: AdapterUrlDecision::NotConnected,
                checks_run,
            };
        }
        if !safe {
            return AdapterUrlOutcome {
                decision: AdapterUrlDecision::Blocked,
                checks_run,
            };
        }
    }
    AdapterUrlOutcome {
        decision: AdapterUrlDecision::Proceed,
        checks_run,
    }
}

/// Connection state gate after an awaited URL safety check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionGate {
    /// Still connected.
    Connected,
    /// A disconnect landed before or during the check.
    Disconnected,
}

/// Decide an adapter send after checking one URL off-loop.
///
/// A disconnect that lands during the check always reports `NotConnected`, even
/// when the URL was also unsafe, so no download or text fallback runs against a
/// closed connection.
#[must_use]
pub const fn decide_after_url_check(
    connected_before: ConnectionGate,
    connected_after: ConnectionGate,
    safe: bool,
) -> AdapterUrlDecision {
    if matches!(connected_before, ConnectionGate::Disconnected)
        || matches!(connected_after, ConnectionGate::Disconnected)
    {
        AdapterUrlDecision::NotConnected
    } else if safe {
        AdapterUrlDecision::Proceed
    } else {
        AdapterUrlDecision::Blocked
    }
}

/// Default maximum message length for an unusable relay descriptor.
const DEFAULT_RELAY_MAX_MESSAGE_LENGTH: usize = 4096;

/// Degraded relay capability descriptor parsed defensively from a hello frame.
///
/// Every field falls back to a neutral default when the frame is malformed or
/// names a wrong type, so one unreadable handshake frame can never panic or
/// abort the relay before the handshake completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DegradedRelayDescriptor {
    /// Declared contract version; `1` when absent or not a positive `u32`.
    pub contract_version: u32,
    /// Platform the frame describes; empty when unnamed or wrong-typed.
    pub platform: String,
    /// Human-readable relay label; empty when absent or wrong-typed.
    pub label: String,
    /// Maximum message length; `4096` when absent, `<= 0`, or overflowing.
    pub max_message_length: usize,
    /// Whether draft streaming is supported.
    pub supports_draft_streaming: bool,
    /// Whether message editing is supported.
    pub supports_edit: bool,
    /// Whether threads are supported.
    pub supports_threads: bool,
    /// Markdown dialect name; `plain` when absent or wrong-typed.
    pub markdown_dialect: String,
    /// Length unit name; `chars` when absent or wrong-typed.
    pub len_unit: String,
    /// Non-empty operation names kept from a string array; else empty.
    pub supported_ops: Vec<String>,
}

impl Default for DegradedRelayDescriptor {
    fn default() -> Self {
        Self {
            contract_version: 1,
            platform: String::new(),
            label: String::new(),
            max_message_length: DEFAULT_RELAY_MAX_MESSAGE_LENGTH,
            supports_draft_streaming: false,
            supports_edit: false,
            supports_threads: false,
            markdown_dialect: "plain".to_owned(),
            len_unit: "chars".to_owned(),
            supported_ops: Vec::new(),
        }
    }
}

/// A positive `u32` integer field; other values default to `1`.
fn descriptor_u32(value: Option<&Value>) -> u32 {
    value
        .and_then(Value::as_u64)
        .and_then(|number| u32::try_from(number).ok())
        .filter(|number| *number > 0)
        .unwrap_or(1)
}

/// A `usize` field that defaults when absent, `<= 0`, or overflowing.
fn descriptor_max_message_length(value: Option<&Value>) -> usize {
    let Some(Value::Number(number)) = value else {
        return DEFAULT_RELAY_MAX_MESSAGE_LENGTH;
    };
    if let Some(length) = number
        .as_u64()
        .and_then(|number| usize::try_from(number).ok())
        .filter(|length| *length > 0)
    {
        return length;
    }
    if number.as_i64().is_some() {
        return DEFAULT_RELAY_MAX_MESSAGE_LENGTH;
    }
    number
        .as_f64()
        .filter(|number| {
            number.is_finite()
                && *number >= 1.0
                && number.fract().abs() <= f64::EPSILON
                && *number <= 1_000_000_000.0
        })
        .and_then(|number| format!("{number:.0}").parse::<usize>().ok())
        .filter(|length| *length > 0)
        .unwrap_or(DEFAULT_RELAY_MAX_MESSAGE_LENGTH)
}

/// A string field; any non-string value defaults to empty.
fn descriptor_string_field(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or_default().to_owned()
}

/// A boolean field; any non-boolean value defaults to `false`.
fn descriptor_bool_field(value: Option<&Value>) -> bool {
    value.and_then(Value::as_bool).unwrap_or(false)
}

/// Non-empty string entries of a `supported_ops` array; else empty.
fn descriptor_supported_ops(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .filter(|op| !op.is_empty())
        .collect()
}

/// Parse one relay capability descriptor without ever panicking or erroring.
///
/// Malformed JSON, `null`, `[]`, `3`, `true` in integer fields (a `bool` is
/// not an integer), `<= 0` or overflowing `1e309` floats in
/// `max_message_length`, wrong-typed strings and booleans, and malformed
/// `supported_ops` all degrade to defaults instead of failing the handshake.
#[must_use]
pub fn parse_relay_capability_descriptor(raw_json: &str) -> DegradedRelayDescriptor {
    let Ok(value) = serde_json::from_str::<Value>(raw_json) else {
        return DegradedRelayDescriptor::default();
    };
    let Some(object) = value.as_object() else {
        return DegradedRelayDescriptor::default();
    };
    DegradedRelayDescriptor {
        contract_version: descriptor_u32(object.get("contract_version")),
        platform: descriptor_string_field(object.get("platform")),
        label: descriptor_string_field(object.get("label")),
        max_message_length: descriptor_max_message_length(object.get("max_message_length")),
        supports_draft_streaming: descriptor_bool_field(object.get("supports_draft_streaming")),
        supports_edit: descriptor_bool_field(object.get("supports_edit")),
        supports_threads: descriptor_bool_field(object.get("supports_threads")),
        markdown_dialect: object
            .get("markdown_dialect")
            .and_then(Value::as_str)
            .unwrap_or("plain")
            .to_owned(),
        len_unit: object
            .get("len_unit")
            .and_then(Value::as_str)
            .unwrap_or("chars")
            .to_owned(),
        supported_ops: descriptor_supported_ops(object.get("supported_ops")),
    }
}

/// What to do with one relay frame that could not be read as a descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelayMalformedFrameDecision {
    /// Close the connection before the handshake completes: buffered inbound
    /// messages for an undescribed platform must not drain onto the
    /// connection, be refused `permission_denied`, and be acked away.
    AbortPreHandshake,
    /// Drop the frame and keep the connection: every expected platform has
    /// already negotiated.
    DropAndContinue,
}

/// Decide whether an unreadable relay frame aborts the pre-handshake dial.
///
/// Any expected platform that is not yet in `described_platforms` forces
/// [`RelayMalformedFrameDecision::AbortPreHandshake`]; once every expected
/// platform has negotiated, the frame is dropped and the connection continues.
#[must_use]
pub fn decide_relay_unusable_frame(
    expected_platforms: &[&str],
    described_platforms: &[&str],
) -> RelayMalformedFrameDecision {
    if expected_platforms
        .iter()
        .any(|expected| !described_platforms.contains(expected))
    {
        RelayMalformedFrameDecision::AbortPreHandshake
    } else {
        RelayMalformedFrameDecision::DropAndContinue
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::pedantic)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread::ThreadId;

    const PUBLIC: IpAddr = IpAddr::V4(std::net::Ipv4Addr::new(93, 184, 216, 34));
    const LOOPBACK: IpAddr = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

    fn resolver_with(
        addresses: Vec<IpAddr>,
    ) -> ResolverFn<impl Fn(&str, u16) -> Result<Vec<IpAddr>, DnsFailure>> {
        ResolverFn(move |_host: &str, _port: u16| Ok(addresses.clone()))
    }

    fn deny_context(resolver: &dyn UrlResolver) -> UrlSafetyContext<'_> {
        UrlSafetyContext {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver,
        }
    }

    fn proxy_env(entries: &[(&str, &str)]) -> ProxyEnvironment {
        ProxyEnvironment::from_entries(entries.iter().copied())
    }

    #[test]
    fn public_only_blocks_private_literals_and_metadata() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        assert_eq!(
            check_url("http://127.0.0.1/x.png", &deny),
            UrlVerdict::Blocked
        );
        assert_eq!(
            check_url("http://10.0.0.1/x.png", &deny),
            UrlVerdict::Blocked
        );
        assert_eq!(
            check_url("http://169.254.169.254/latest/meta-data/", &deny),
            UrlVerdict::Blocked
        );
        assert_eq!(
            check_url("file:///host/notes.txt", &deny),
            UrlVerdict::Blocked
        );
        assert_eq!(
            check_url("https://cdn.example/a.png", &deny),
            UrlVerdict::Safe
        );

        let public_only = UrlSafetyContext {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &resolver,
        };
        assert_eq!(
            check_url("http://127.0.0.1/x.png", &public_only),
            UrlVerdict::Blocked
        );
        assert_eq!(
            check_url("http://169.254.169.254/", &public_only),
            UrlVerdict::Blocked
        );
    }

    #[test]
    fn private_opt_out_is_profile_setting_and_unreadable_fails_closed() {
        let resolver = resolver_with(vec![PUBLIC]);
        let private = UrlSafetyContext {
            public_only: false,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &resolver,
        };
        assert_eq!(
            check_url("http://127.0.0.1/x.png", &private),
            UrlVerdict::Safe
        );
        let unavailable = UrlSafetyContext {
            public_only: false,
            setting: PrivateAddressSetting::Unavailable,
            proxy_configured: false,
            resolver: &resolver,
        };
        assert_eq!(
            check_url("http://127.0.0.1/x.png", &unavailable),
            UrlVerdict::Blocked
        );
        assert!(!PrivateAddressSetting::Unavailable.allows_private(false));
        assert!(PrivateAddressSetting::Allow.allows_private(false));
        assert!(!PrivateAddressSetting::Allow.allows_private(true));
    }

    #[test]
    fn unresolved_host_is_failure_not_refusal() {
        let resolver = ResolverFn(|_host: &str, _port: u16| Err(DnsFailure));
        let deny = deny_context(&resolver);
        assert_eq!(
            check_url("https://cdn.example/a.png", &deny),
            UrlVerdict::Unresolved
        );
        assert_eq!(
            check_url("http://10.0.0.1/b.png", &deny),
            UrlVerdict::Blocked
        );
        let error = require_public_url("https://cdn.example/a.png", &deny).expect_err("unresolved");
        assert!(!error.is_refused());
        assert!(
            require_public_url("http://10.0.0.1/b.png", &deny)
                .expect_err("refused")
                .is_refused()
        );
    }

    #[test]
    fn connection_address_is_rechecked_after_url_check() {
        let answers = Mutex::new(vec![PUBLIC, LOOPBACK]);
        let resolver = ResolverFn(move |_host: &str, _port: u16| {
            let mut guard = answers.lock().expect("lock");
            if guard.is_empty() {
                Ok(vec![LOOKBACK_FALLBACK])
            } else {
                let answer = guard.remove(0);
                Ok(vec![answer])
            }
        });
        let deny = deny_context(&resolver);
        let outcome = perform_public_download(
            "http://cdn.example:8080/x.png",
            &deny,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| {
                panic!("refused dial must never fetch");
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Refused(_)));

        let calls = Mutex::new(0_u32);
        let failing_after_first = ResolverFn(move |_host: &str, _port: u16| {
            let mut count = calls.lock().map_err(|_| DnsFailure)?;
            *count = count.saturating_add(1);
            if *count == 1 {
                Ok(vec![PUBLIC])
            } else {
                Err(DnsFailure)
            }
        });
        let deny_fail = deny_context(&failing_after_first);
        let outcome = perform_public_download(
            "http://cdn.example/a.png",
            &deny_fail,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| FetchOutcome::Body {
                declared_length: ContentLength::Missing,
                body: vec![1],
                content_type: None,
                content_disposition: None,
            },
        );
        assert_eq!(outcome, PublicDownloadOutcome::Failed);
    }

    const LOOKBACK_FALLBACK: IpAddr = IpAddr::V4(std::net::Ipv4Addr::new(127, 0, 0, 1));

    #[test]
    fn fetch_receives_the_vetted_dial_addresses() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        let seen = std::cell::RefCell::new(Vec::new());
        let outcome = perform_public_download(
            "http://cdn.example:8080/a.png",
            &deny,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |url, _route, dial| {
                seen.borrow_mut().push((url.to_owned(), dial.to_vec()));
                FetchOutcome::Body {
                    declared_length: ContentLength::Missing,
                    body: vec![1],
                    content_type: None,
                    content_disposition: None,
                }
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Success(_)));
        assert_eq!(
            seen.borrow().as_slice(),
            [("http://cdn.example:8080/a.png".to_owned(), vec![PUBLIC])]
        );

        // Every hop of a redirect chain is dialed on the addresses vetted for it.
        let seen = std::cell::RefCell::new(Vec::new());
        let outcome = perform_public_download(
            "http://cdn.example/a",
            &deny,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |url, _route, dial| {
                seen.borrow_mut().push((url.to_owned(), dial.to_vec()));
                if url == "http://cdn.example/a" {
                    FetchOutcome::Redirect(Some("http://cdn2.example/b".to_owned()))
                } else {
                    FetchOutcome::Body {
                        declared_length: ContentLength::Missing,
                        body: vec![1],
                        content_type: None,
                        content_disposition: None,
                    }
                }
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Success(_)));
        assert_eq!(
            seen.borrow().as_slice(),
            [
                ("http://cdn.example/a".to_owned(), vec![PUBLIC]),
                ("http://cdn2.example/b".to_owned(), vec![PUBLIC]),
            ]
        );
    }

    #[test]
    fn redirect_to_internal_is_refused_before_fetching_target() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        let fetched = std::cell::RefCell::new(Vec::new());
        let outcome = perform_public_download(
            "http://cdn.example/a.png",
            &deny,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |url, _route, _dial| {
                fetched.borrow_mut().push(url.to_owned());
                FetchOutcome::Redirect(Some("http://127.0.0.1:9/internal".to_owned()))
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Refused(_)));
        assert_eq!(fetched.borrow().as_slice(), ["http://cdn.example/a.png"]);
    }

    #[test]
    fn public_redirect_is_followed_and_download_succeeds() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        let fetched = std::cell::RefCell::new(Vec::new());
        let png = b"\x89PNG-body".to_vec();
        let outcome = perform_public_download(
            "http://cdn.example/a",
            &deny,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |url, _route, _dial| {
                fetched.borrow_mut().push(url.to_owned());
                if url == "http://cdn.example/a" {
                    FetchOutcome::Redirect(Some("http://cdn2.example/b".to_owned()))
                } else {
                    FetchOutcome::Body {
                        declared_length: ContentLength::Valid(png.len() as u64),
                        body: png.clone(),
                        content_type: Some("image/png".to_owned()),
                        content_disposition: Some("attachment; filename=\"cat.png\"".to_owned()),
                    }
                }
            },
        );
        let PublicDownloadOutcome::Success(downloaded) = outcome else {
            panic!("expected success");
        };
        assert_eq!(downloaded.bytes, png);
        assert_eq!(
            fetched.borrow().as_slice(),
            ["http://cdn.example/a", "http://cdn2.example/b"]
        );
    }

    #[test]
    fn failed_public_downloads_are_not_refusals() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        for outcome in [
            FetchOutcome::Failed,
            FetchOutcome::Body {
                declared_length: ContentLength::Valid(999),
                body: vec![1, 2],
                content_type: None,
                content_disposition: None,
            },
            FetchOutcome::Body {
                declared_length: ContentLength::Invalid,
                body: vec![1],
                content_type: None,
                content_disposition: None,
            },
        ] {
            let result = perform_public_download(
                "http://cdn.example/a.png",
                &deny,
                None,
                1024,
                MAX_PUBLIC_REDIRECTS,
                |_url, _route, _dial| outcome.clone(),
            );
            assert_eq!(result, PublicDownloadOutcome::Failed);
        }
        let oversized = perform_public_download(
            "http://cdn.example/a.png",
            &deny,
            None,
            4,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| FetchOutcome::Body {
                declared_length: ContentLength::Missing,
                body: vec![1, 2, 3, 4, 5],
                content_type: None,
                content_disposition: None,
            },
        );
        assert_eq!(oversized, PublicDownloadOutcome::Failed);
    }

    #[test]
    fn public_only_ignores_the_opt_out_at_every_check() {
        let resolver = resolver_with(vec![PUBLIC, LOOPBACK]);
        let public_only = UrlSafetyContext {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &resolver,
        };
        let outcome = perform_public_download(
            "http://127.0.0.1/x.png",
            &public_only,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| FetchOutcome::Failed,
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Refused(_)));

        let redirect_resolver = resolver_with(vec![PUBLIC]);
        let public_only_redirect = UrlSafetyContext {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &redirect_resolver,
        };
        let outcome = perform_public_download(
            "http://cdn.example/a.png",
            &public_only_redirect,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| {
                FetchOutcome::Redirect(Some("http://127.0.0.1:9/internal".to_owned()))
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Refused(_)));

        let dial_resolver = ResolverFn({
            let answers = Mutex::new(vec![PUBLIC, LOOPBACK]);
            move |_host: &str, _port: u16| {
                let mut guard = answers.lock().map_err(|_| DnsFailure)?;
                if guard.is_empty() {
                    Ok(vec![LOOKBACK_FALLBACK])
                } else {
                    Ok(vec![guard.remove(0)])
                }
            }
        });
        let public_only_dial = UrlSafetyContext {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &dial_resolver,
        };
        let outcome = perform_public_download(
            "http://cdn.example/a.png",
            &public_only_dial,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| FetchOutcome::Failed,
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Refused(_)));
    }

    #[test]
    fn socks_proxy_spellings_and_bracketed_no_proxy_are_supported() {
        for scheme in ["socks", "socks5"] {
            let proxy = format!("{scheme}://127.0.0.1:1080");
            let env = proxy_env(&[
                ("ALL_PROXY", proxy.as_str()),
                ("NO_PROXY", "localhost,[::1]"),
            ]);
            let plan = environment_proxy_mounts(&env);
            assert_eq!(
                plan.route_for("http", "cdn.example"),
                ProxyRoute::Proxy("socks5://127.0.0.1:1080".to_owned())
            );
            assert!(plan.is_host_excluded("localhost"));
            assert!(plan.is_host_excluded("::1"));
            assert!(plan.is_host_excluded("[::1]"));
            assert_eq!(env.proxy_value("no"), Some("localhost,[::1]"));
        }
        let env = proxy_env(&[("HTTP_PROXY", "http://127.0.0.1:9"), ("NO_PROXY", "*")]);
        let plan = environment_proxy_mounts(&env);
        assert!(plan.disabled);
        assert_eq!(plan.route_for("http", "cdn.example"), ProxyRoute::Direct);
        for excluded in ["127.0.0.1", "127.0.0.1,[::1]"] {
            let env = proxy_env(&[("HTTP_PROXY", "http://127.0.0.1:9"), ("NO_PROXY", excluded)]);
            let plan = environment_proxy_mounts(&env);
            assert_eq!(plan.route_for("http", "127.0.0.1"), ProxyRoute::Direct);
            assert_eq!(
                plan.route_for("http", "cdn.example"),
                ProxyRoute::Proxy("http://127.0.0.1:9".to_owned())
            );
        }
    }

    #[test]
    fn invalid_no_proxy_host_is_skipped_not_fatal() {
        for value in [
            "bücher.de",
            "other.example:*",
            "http://xn--a",
            "https://xn--zz.example",
        ] {
            let env = proxy_env(&[("HTTP_PROXY", "http://127.0.0.1:9"), ("NO_PROXY", value)]);
            let plan = environment_proxy_mounts(&env);
            assert_eq!(
                plan.route_for("http", "cdn.example"),
                ProxyRoute::Proxy("http://127.0.0.1:9".to_owned()),
                "no_proxy={value}"
            );
        }
        let env = proxy_env(&[
            ("HTTP_PROXY", "http://127.0.0.1:9"),
            ("NO_PROXY", "bücher.example"),
        ]);
        let plan = environment_proxy_mounts(&env);
        assert!(plan.is_host_excluded("bücher.example"));
        assert!(plan.is_host_excluded("xn--bcher-kva.example"));
    }

    #[test]
    fn unusable_proxy_costs_only_downloads_it_applies_to() {
        let env = proxy_env(&[("ALL_PROXY", "socks4://127.0.0.1:1")]);
        let plan = environment_proxy_mounts(&env);
        assert_eq!(plan.route_for("http", "cdn.example"), ProxyRoute::Direct);

        let env = proxy_env(&[
            ("HTTP_PROXY", "socks4://127.0.0.1:1"),
            ("NO_PROXY", "127.0.0.1"),
        ]);
        let plan = environment_proxy_mounts(&env);
        assert_eq!(plan.route_for("http", "127.0.0.1"), ProxyRoute::Direct);

        let env = proxy_env(&[("HTTP_PROXY", "socks4://127.0.0.1:1")]);
        let plan = environment_proxy_mounts(&env);
        assert_eq!(plan.route_for("http", "127.0.0.1"), ProxyRoute::Reject);
        assert_eq!(plan.route_for("https", "cdn.example"), ProxyRoute::Direct);
    }

    #[test]
    fn proxy_credentials_are_never_exposed_in_debug_or_warnings() {
        let credential = ["not", "a", "real", "credential"].join("-");
        let http_proxy = format!("http://user:{credential}@127.0.0.1:9");
        let socks_proxy = format!("socks4://user:{credential}@127.0.0.1:1");
        let env = proxy_env(&[
            ("HTTP_PROXY", http_proxy.as_str()),
            ("ALL_PROXY", socks_proxy.as_str()),
        ]);
        let plan = environment_proxy_mounts(&env);
        let debug = format!("{plan:?}");
        assert!(!debug.contains(&credential));
        for warning in &plan.warnings {
            assert!(!warning.contains(&credential));
        }
        let route_debug = format!("{:?}", ProxyRoute::Proxy(http_proxy));
        assert!(!route_debug.contains(&credential));
    }

    #[test]
    fn proxy_environment_debug_redacts_credentials() {
        let credential = ["not", "a", "real", "credential"].join("-");
        let http_proxy = format!("http://user:{credential}@127.0.0.1:9");
        let socks_proxy = format!("socks5h://user:{credential}@[::1]:1080");
        let bare = format!("user:{credential}@127.0.0.1:9");
        let env = proxy_env(&[
            ("HTTP_PROXY", http_proxy.as_str()),
            ("ALL_PROXY", socks_proxy.as_str()),
            ("NO_PROXY", bare.as_str()),
        ]);
        let debug = format!("{env:?}");
        assert!(!debug.contains(&credential), "{debug}");
        assert!(
            debug.contains("\"HTTP_PROXY\": \"http://<redacted>@127.0.0.1:9\""),
            "{debug}"
        );
        assert!(
            debug.contains("\"ALL_PROXY\": \"socks5h://<redacted>@[::1]:1080\""),
            "{debug}"
        );
        assert!(
            debug.contains("\"NO_PROXY\": \"<redacted>@127.0.0.1:9\""),
            "{debug}"
        );
        // The stored value itself is untouched; only the `Debug` form is redacted.
        assert_eq!(env.proxy_value("http"), Some(http_proxy.as_str()));
        assert_eq!(
            redact_proxy_credentials("http://127.0.0.1:9"),
            "http://127.0.0.1:9"
        );
        assert_eq!(
            redact_proxy_credentials("http://user:pw@127.0.0.1:9/a/b"),
            "http://<redacted>@127.0.0.1:9/a/b"
        );
        // An `@` after the authority is query text, not a credential.
        assert_eq!(
            redact_proxy_credentials("http://127.0.0.1:9/?a=b@c"),
            "http://127.0.0.1:9/?a=b@c"
        );
    }

    #[test]
    fn no_proxy_duplicates_are_kept_once_in_order() {
        let env = proxy_env(&[
            ("HTTP_PROXY", "http://127.0.0.1:9"),
            (
                "NO_PROXY",
                "a.example,b.example,a.example,127.0.0.1,b.example,a.example",
            ),
        ]);
        let plan = environment_proxy_mounts(&env);
        assert_eq!(plan.exclusions, ["a.example", "b.example", "127.0.0.1"]);
    }

    #[test]
    fn proxy_delegation_never_relaxes_a_public_only_policy() {
        let failing = ResolverFn(|_host: &str, _port: u16| Err(DnsFailure));
        let empty = ResolverFn(|_host: &str, _port: u16| Ok::<Vec<IpAddr>, DnsFailure>(Vec::new()));
        for proxy_configured in [false, true] {
            let public_only = UrlSafetyContext {
                public_only: true,
                setting: PrivateAddressSetting::Allow,
                proxy_configured,
                resolver: &failing,
            };
            assert_eq!(
                check_url("https://cdn.example/a.png", &public_only),
                UrlVerdict::Unresolved
            );
            let deny = UrlSafetyContext {
                public_only: false,
                setting: PrivateAddressSetting::Deny,
                proxy_configured,
                resolver: &failing,
            };
            assert_eq!(
                check_url("https://cdn.example/a.png", &deny),
                UrlVerdict::Unresolved
            );
            let unavailable = UrlSafetyContext {
                public_only: false,
                setting: PrivateAddressSetting::Unavailable,
                proxy_configured,
                resolver: &empty,
            };
            assert_eq!(
                check_url("https://cdn.example/a.png", &unavailable),
                UrlVerdict::Unresolved
            );
            let public_only_empty = UrlSafetyContext {
                public_only: true,
                setting: PrivateAddressSetting::Allow,
                proxy_configured,
                resolver: &empty,
            };
            assert_eq!(
                check_url("https://cdn.example/a.png", &public_only_empty),
                UrlVerdict::Unresolved
            );
        }
        // Only an explicit private-address opt-out hands resolution to the proxy.
        let allow = UrlSafetyContext {
            public_only: false,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: true,
            resolver: &failing,
        };
        assert_eq!(
            check_url("https://cdn.example/a.png", &allow),
            UrlVerdict::Safe
        );
        let allow_without_proxy = UrlSafetyContext {
            proxy_configured: false,
            ..allow
        };
        assert_eq!(
            check_url("https://cdn.example/a.png", &allow_without_proxy),
            UrlVerdict::Unresolved
        );

        let deny_proxy = UrlSafetyContext {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: true,
            resolver: &failing,
        };
        assert!(!is_safe_url("https://cdn.example/a.png", &deny_proxy));
        let outcome = perform_public_download(
            "https://cdn.example/a.png",
            &deny_proxy,
            None,
            1024,
            MAX_PUBLIC_REDIRECTS,
            |_url, _route, _dial| panic!("an unresolvable host must never be fetched"),
        );
        assert_eq!(outcome, PublicDownloadOutcome::Failed);
    }

    #[test]
    fn socks_proxy_carries_public_download_and_invalid_proxy_does_not_stop_other_route() {
        let resolver = resolver_with(vec![PUBLIC]);
        let deny = deny_context(&resolver);
        let env = proxy_env(&[
            ("ALL_PROXY", "socks://127.0.0.1:1080"),
            ("NO_PROXY", "localhost,[::1]"),
        ]);
        let plan = environment_proxy_mounts(&env);
        let routed = std::cell::RefCell::new(Vec::new());
        let outcome = perform_public_download(
            "http://cdn.example/a.png",
            &deny,
            Some(&plan),
            1024,
            MAX_PUBLIC_REDIRECTS,
            |url, route, _dial| {
                routed.borrow_mut().push((url.to_owned(), route.clone()));
                FetchOutcome::Body {
                    declared_length: ContentLength::Missing,
                    body: vec![1, 2, 3],
                    content_type: Some("image/png".to_owned()),
                    content_disposition: None,
                }
            },
        );
        assert!(matches!(outcome, PublicDownloadOutcome::Success(_)));
        assert_eq!(routed.borrow().len(), 1);
        assert_eq!(
            routed.borrow()[0].1,
            ProxyRoute::Proxy("socks5://127.0.0.1:1080".to_owned())
        );
    }

    #[test]
    fn localize_drops_wire_paths_and_keeps_public_url_on_failure() {
        let resolver = resolver_with(vec![PUBLIC]);
        let policy = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let mut event = RelayMessageEvent::new(
            "look",
            vec![
                "/host/notes.txt".to_owned(),
                "file:///host/notes.txt".to_owned(),
            ],
            vec!["text/plain".to_owned(), "text/plain".to_owned()],
        );
        localize_inbound_media(&mut event, None, &policy);
        assert!(event.media_urls.is_empty());
        assert_eq!(
            event.text,
            format!("look\n{ATTACHMENT_MISSING_NOTE}\n{ATTACHMENT_MISSING_NOTE}")
        );

        struct FailingClient;
        impl RelayMediaClientContract for FailingClient {
            fn is_relay_media_url(&self, url: &str) -> bool {
                url.contains("/relay/media/")
            }
            fn download_with_name(
                &self,
                _url: &str,
                _suggested_name: Option<&str>,
                _public_only: bool,
            ) -> Result<Option<DownloadedMedia>, ClientDownloadError> {
                Ok(None)
            }
        }
        let mut event = RelayMessageEvent::new(
            "look",
            vec!["http://cdn.example/a.png".to_owned()],
            vec!["image/png".to_owned()],
        );
        localize_inbound_media(&mut event, Some(&FailingClient), &policy);
        assert_eq!(event.media_urls, ["http://cdn.example/a.png"]);
        assert_eq!(event.text, "look");
    }

    fn fake_client_for(
        resolver: &dyn UrlResolver,
        setting: PrivateAddressSetting,
    ) -> TestClient<'_> {
        TestClient {
            resolver,
            setting,
            calls: Mutex::new(Vec::new()),
        }
    }

    struct TestClient<'a> {
        resolver: &'a dyn UrlResolver,
        setting: PrivateAddressSetting,
        calls: Mutex<Vec<(String, bool)>>,
    }

    impl RelayMediaClientContract for TestClient<'_> {
        fn is_relay_media_url(&self, url: &str) -> bool {
            url.contains("/relay/media/")
        }
        fn download_with_name(
            &self,
            url: &str,
            suggested_name: Option<&str>,
            public_only: bool,
        ) -> Result<Option<DownloadedMedia>, ClientDownloadError> {
            self.calls
                .lock()
                .expect("lock")
                .push((url.to_owned(), public_only));
            if url.contains("bad.example") {
                return Err(ClientDownloadError::Other);
            }
            if self.is_relay_media_url(url) {
                return Ok(Some(DownloadedMedia {
                    path: format!("/tmp/rehost_{}", suggested_name.unwrap_or("file")),
                    name: suggested_name.unwrap_or("file").to_owned(),
                }));
            }
            let context = UrlSafetyContext {
                public_only: public_only || self.setting == PrivateAddressSetting::Unavailable,
                setting: self.setting,
                proxy_configured: false,
                resolver: self.resolver,
            };
            match perform_public_download(
                url,
                &context,
                None,
                1024,
                MAX_PUBLIC_REDIRECTS,
                |_url, _route, _dial| FetchOutcome::Body {
                    declared_length: ContentLength::Missing,
                    body: b"\x89PNG-body".to_vec(),
                    content_type: Some("image/png".to_owned()),
                    content_disposition: None,
                },
            ) {
                PublicDownloadOutcome::Success(_) => Ok(Some(DownloadedMedia {
                    path: format!("/tmp/saved_{}", self.calls.lock().expect("lock").len()),
                    name: suggested_name.unwrap_or("file").to_owned(),
                })),
                PublicDownloadOutcome::Failed => Ok(None),
                PublicDownloadOutcome::Refused(_) => Err(ClientDownloadError::Refused),
            }
        }
    }

    #[test]
    fn refused_url_leaves_turn_with_note_and_error_costs_one_entry() {
        let resolver = resolver_with(vec![PUBLIC]);
        let client = fake_client_for(&resolver, PrivateAddressSetting::Deny);
        let policy = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let mut event = RelayMessageEvent::new(
            "look",
            vec![
                "http://bad.example/?sig=opaque".to_owned(),
                "http://127.0.0.1/x.png".to_owned(),
                "http://cdn.example/a.png".to_owned(),
            ],
            vec!["image/png".to_owned(); 3],
        );
        localize_inbound_media(&mut event, Some(&client), &policy);
        assert_eq!(event.media_urls.len(), 1);
        assert!(event.media_urls[0].starts_with("/tmp/saved_"));
        assert_eq!(
            event.text,
            format!("look\n{ATTACHMENT_MISSING_NOTE}\n{ATTACHMENT_MISSING_NOTE}")
        );

        let mut refused = RelayMessageEvent::new(
            "look",
            vec!["http://127.0.0.1/x.png".to_owned()],
            vec!["image/png".to_owned()],
        );
        localize_inbound_media(&mut refused, Some(&client), &policy);
        assert!(refused.media_urls.is_empty());
        assert!(refused.media_types.is_empty());
        assert_eq!(refused.text, format!("look\n{ATTACHMENT_MISSING_NOTE}"));
    }

    #[test]
    fn localize_with_no_client_checks_public_urls_but_not_paths() {
        let resolver = resolver_with(vec![PUBLIC]);
        let policy = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let mut event = RelayMessageEvent::new(
            "look",
            vec![
                "https://cdn.example/a.png".to_owned(),
                "http://10.0.0.1/b.png".to_owned(),
                "http://127.0.0.1/relay/media/m1".to_owned(),
            ],
            vec!["image/png".to_owned(); 3],
        );
        localize_inbound_media(&mut event, None, &policy);
        assert_eq!(event.media_urls, ["https://cdn.example/a.png"]);
        assert_eq!(
            event.text,
            format!("look\n{ATTACHMENT_MISSING_NOTE}\n{ATTACHMENT_MISSING_NOTE}")
        );
    }

    #[test]
    fn profile_lifecycle_controls_private_opt_out_and_rejection() {
        let resolver = resolver_with(vec![PUBLIC]);
        let base = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let private = "http://127.0.0.1/x.png";
        let rehost = "http://127.0.0.1/relay/media/m1";
        let public = "http://cdn.example/a.png";

        let client_allow = fake_client_for(&resolver, PrivateAddressSetting::Allow);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![private.to_owned(), rehost.to_owned(), public.to_owned()],
            vec!["image/png".to_owned(); 3],
        );
        localize_for_route(
            &mut event,
            Some(&client_allow),
            RouteScopeLifecycle::Bound(PrivateAddressSetting::Allow),
            &base,
        );
        assert_eq!(event.media_urls.len(), 3);
        assert_eq!(event.text, "look");

        let client_enter_failed = fake_client_for(&resolver, PrivateAddressSetting::Unavailable);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![private.to_owned(), rehost.to_owned(), public.to_owned()],
            vec!["image/png".to_owned(); 3],
        );
        localize_for_route(
            &mut event,
            Some(&client_enter_failed),
            RouteScopeLifecycle::EnterFailed,
            &base,
        );
        assert_eq!(event.media_urls.len(), 2);
        assert!(event.media_urls.iter().all(|path| !path.contains("/x.png")));
        assert_eq!(event.text, format!("look\n{ATTACHMENT_MISSING_NOTE}"));

        let client_unavailable = fake_client_for(&resolver, PrivateAddressSetting::Unavailable);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![private.to_owned(), rehost.to_owned(), public.to_owned()],
            vec!["image/png".to_owned(); 3],
        );
        localize_for_route(
            &mut event,
            Some(&client_unavailable),
            RouteScopeLifecycle::Bound(PrivateAddressSetting::Unavailable),
            &base,
        );
        assert_eq!(event.media_urls.len(), 2);
        assert!(event.media_urls.iter().all(|path| !path.contains("/x.png")));
        assert_eq!(event.text, format!("look\n{ATTACHMENT_MISSING_NOTE}"));
        assert!(
            client_unavailable
                .calls
                .lock()
                .expect("lock")
                .iter()
                .any(|(url, public_only)| url.as_str() == rehost && *public_only)
        );

        let client_rejected = fake_client_for(&resolver, PrivateAddressSetting::Allow);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![private.to_owned(), rehost.to_owned()],
            vec!["image/png".to_owned(); 2],
        );
        localize_for_route(
            &mut event,
            Some(&client_rejected),
            RouteScopeLifecycle::Rejected,
            &base,
        );
        assert!(event.media_urls.is_empty());
        assert_eq!(
            event.text,
            format!("look\n{ATTACHMENT_MISSING_NOTE}\n{ATTACHMENT_MISSING_NOTE}")
        );
        assert!(client_rejected.calls.lock().expect("lock").is_empty());

        let client_leave = fake_client_for(&resolver, PrivateAddressSetting::Deny);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![rehost.to_owned()],
            vec!["image/png".to_owned()],
        );
        localize_for_route(
            &mut event,
            Some(&client_leave),
            RouteScopeLifecycle::LeaveFailed(PrivateAddressSetting::Deny),
            &base,
        );
        assert_eq!(event.media_urls.len(), 1);
        assert_eq!(event.text, "look");
    }

    #[test]
    fn routed_profile_never_overrides_an_unconditional_public_only_policy() {
        let resolver = resolver_with(vec![PUBLIC]);
        let base = RelayUrlPolicy {
            public_only: true,
            setting: PrivateAddressSetting::Allow,
            proxy_configured: false,
            resolver: &resolver,
        };
        let private = "http://127.0.0.1/x.png";
        let rehost = "http://127.0.0.1/relay/media/m1";
        let public = "http://cdn.example/a.png";
        for lifecycle in [
            RouteScopeLifecycle::Bound(PrivateAddressSetting::Allow),
            RouteScopeLifecycle::LeaveFailed(PrivateAddressSetting::Allow),
        ] {
            let client = fake_client_for(&resolver, PrivateAddressSetting::Allow);
            let mut event = RelayMessageEvent::new(
                "look",
                vec![private.to_owned(), rehost.to_owned(), public.to_owned()],
                vec!["image/png".to_owned(); 3],
            );
            localize_for_route(&mut event, Some(&client), lifecycle, &base);
            assert_eq!(event.media_urls.len(), 2, "{lifecycle:?}");
            assert!(
                event.media_urls.iter().all(|path| !path.contains("/x.png")),
                "{lifecycle:?}"
            );
            assert_eq!(event.text, format!("look\n{ATTACHMENT_MISSING_NOTE}"));
            let calls = client.calls.lock().expect("lock");
            assert!(
                calls
                    .iter()
                    .any(|(url, public_only)| url == rehost && *public_only),
                "the re-host download runs under the base policy: {lifecycle:?}"
            );
        }

        // A base policy that allows opt-outs still lets the bound profile opt in.
        let permissive = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let client = fake_client_for(&resolver, PrivateAddressSetting::Allow);
        let mut event = RelayMessageEvent::new(
            "look",
            vec![private.to_owned()],
            vec!["image/png".to_owned()],
        );
        localize_for_route(
            &mut event,
            Some(&client),
            RouteScopeLifecycle::Bound(PrivateAddressSetting::Allow),
            &permissive,
        );
        assert_eq!(event.media_urls.len(), 1);
        assert_eq!(event.text, "look");
    }

    #[test]
    fn one_attachment_error_does_not_keep_refused_entries() {
        struct ErrorClient;
        impl RelayMediaClientContract for ErrorClient {
            fn is_relay_media_url(&self, url: &str) -> bool {
                url.contains("/relay/media/")
            }
            fn download_with_name(
                &self,
                url: &str,
                _suggested_name: Option<&str>,
                _public_only: bool,
            ) -> Result<Option<DownloadedMedia>, ClientDownloadError> {
                if url.contains("error") {
                    return Err(ClientDownloadError::Other);
                }
                if url.contains("refuse") {
                    return Err(ClientDownloadError::Refused);
                }
                Ok(Some(DownloadedMedia {
                    path: "/tmp/ok".to_owned(),
                    name: "ok".to_owned(),
                }))
            }
        }
        let resolver = resolver_with(vec![PUBLIC]);
        let policy = RelayUrlPolicy {
            public_only: false,
            setting: PrivateAddressSetting::Deny,
            proxy_configured: false,
            resolver: &resolver,
        };
        let mut event = RelayMessageEvent::new(
            "look",
            vec![
                "http://cdn.example/error".to_owned(),
                "http://cdn.example/refuse".to_owned(),
                "http://cdn.example/ok".to_owned(),
            ],
            vec!["image/png".to_owned(); 3],
        );
        localize_inbound_media(&mut event, Some(&ErrorClient), &policy);
        assert_eq!(event.media_urls, ["/tmp/ok"]);
        assert_eq!(
            event.text,
            format!("look\n{ATTACHMENT_MISSING_NOTE}\n{ATTACHMENT_MISSING_NOTE}")
        );
    }

    #[tokio::test]
    async fn url_check_never_runs_on_the_event_loop() {
        let loop_thread = std::thread::current().id();
        let ran_on = Arc::new(Mutex::new(Vec::<ThreadId>::new()));
        let recorder = Arc::clone(&ran_on);
        let checker = BlockingUrlChecker::new(move |_url| {
            if let Ok(mut guard) = recorder.lock() {
                guard.push(std::thread::current().id());
            }
            true
        });
        let paths = [
            AdapterUrlPath::CacheMediaFromUrl,
            AdapterUrlPath::DiscordReadImage,
            AdapterUrlPath::DiscordDocument,
            AdapterUrlPath::DiscordBatchImage,
            AdapterUrlPath::DiscordUrlMedia,
            AdapterUrlPath::MatrixSendImage,
            AdapterUrlPath::MatrixDownloadMedia,
            AdapterUrlPath::MattermostSendFile,
            AdapterUrlPath::MattermostBatchImage,
            AdapterUrlPath::SlackSendImage,
            AdapterUrlPath::SlackDownloadFile,
            AdapterUrlPath::SlackBatchImage,
            AdapterUrlPath::TeamsAttachment,
            AdapterUrlPath::TelegramSendImage,
            AdapterUrlPath::FirecrawlScrape,
        ];
        let redirects = [
            "https://files.example/next.png",
            "https://files.example/again.png",
        ];
        for path in paths {
            let probe = || true;
            let outcome = run_adapter_url_contract(
                AdapterUrlRequest {
                    path,
                    url: "https://files.example/a.png",
                    redirect_targets: &redirects,
                    connected_before: true,
                    probe_connection: &probe,
                },
                &checker,
            )
            .await;
            assert_eq!(
                outcome.decision,
                AdapterUrlDecision::Proceed,
                "{}",
                path.label()
            );
            assert_eq!(outcome.checks_run, path.checks_up_to_first_redirect());
        }
        let guard = ran_on.lock().expect("lock");
        assert!(!guard.is_empty());
        assert!(guard.iter().all(|thread| *thread != loop_thread));
    }

    #[tokio::test]
    async fn disconnect_around_url_check_reports_not_connected_for_all_adapters() {
        let connected = Arc::new(AtomicBool::new(true));
        let checks = Arc::new(AtomicUsize::new(0));
        let connected_in_check = Arc::clone(&connected);
        let checks_in_check = Arc::clone(&checks);
        let checker = BlockingUrlChecker::new(move |_url| {
            checks_in_check.fetch_add(1, Ordering::SeqCst);
            connected_in_check.store(false, Ordering::SeqCst);
            true
        });
        let paths = [
            AdapterUrlPath::MattermostSendFile,
            AdapterUrlPath::MattermostBatchImage,
            AdapterUrlPath::DiscordReadImage,
            AdapterUrlPath::DiscordDocument,
            AdapterUrlPath::DiscordBatchImage,
            AdapterUrlPath::DiscordUrlMedia,
            AdapterUrlPath::SlackSendImage,
            AdapterUrlPath::SlackDownloadFile,
            AdapterUrlPath::SlackBatchImage,
            AdapterUrlPath::TelegramSendImage,
            AdapterUrlPath::TeamsAttachment,
            AdapterUrlPath::FirecrawlScrape,
        ];
        for path in paths {
            connected.store(true, Ordering::SeqCst);
            checks.store(0, Ordering::SeqCst);
            let probe = || connected.load(Ordering::SeqCst);
            let outcome = run_adapter_url_contract(
                AdapterUrlRequest {
                    path,
                    url: "https://files.example/a.png",
                    redirect_targets: &["https://files.example/b.png"],
                    connected_before: true,
                    probe_connection: &probe,
                },
                &checker,
            )
            .await;
            assert_eq!(
                outcome.decision,
                AdapterUrlDecision::NotConnected,
                "{}",
                path.label()
            );
            assert_eq!(outcome.checks_run, 1);
            assert!(!outcome.decision.allows_link_fallback());
        }
        let decision = decide_after_url_check(
            ConnectionGate::Connected,
            ConnectionGate::Disconnected,
            false,
        );
        assert_eq!(decision, AdapterUrlDecision::NotConnected);
        assert_eq!(
            decide_after_url_check(
                ConnectionGate::Disconnected,
                ConnectionGate::Connected,
                true
            ),
            AdapterUrlDecision::NotConnected
        );
        assert_eq!(
            decide_after_url_check(ConnectionGate::Connected, ConnectionGate::Connected, false),
            AdapterUrlDecision::Blocked
        );
        assert!(AdapterUrlDecision::Blocked.allows_link_fallback());
    }

    #[tokio::test]
    async fn url_check_and_peer_recheck_run_off_loop() {
        let loop_thread = std::thread::current().id();
        let seen = Arc::new(Mutex::new(Vec::<ThreadId>::new()));
        let seen_clone = Arc::clone(&seen);
        let answers = Arc::new(Mutex::new(vec![PUBLIC, LOOPBACK]));
        let resolver = Arc::new(ResolverFn(move |_host: &str, _port: u16| {
            if let Ok(mut guard) = seen_clone.lock() {
                guard.push(std::thread::current().id());
            }
            let mut guard = answers.lock().map_err(|_| DnsFailure)?;
            let answer = guard.first().copied().unwrap_or(LOOKBACK_FALLBACK);
            if !guard.is_empty() {
                guard.remove(0);
            }
            Ok(vec![answer])
        }));
        let result = check_url_then_peer_off_loop(
            "http://cdn.example:8080/x.png",
            false,
            PrivateAddressSetting::Deny,
            false,
            resolver,
        )
        .await;
        assert!(result.is_err());
        assert!(result.err().is_some_and(|error| error.is_refused()));
        let guard = seen.lock().expect("lock");
        assert!(guard.len() >= 2);
        assert!(guard.iter().all(|thread| *thread != loop_thread));
    }

    #[tokio::test]
    async fn async_check_fails_closed_on_worker_failure() {
        let value = run_blocking_url_check(|| 7_u32).await;
        assert_eq!(value, Some(7));
        let resolver = Arc::new(resolver_with(vec![PUBLIC]));
        assert!(
            async_is_safe_url(
                "https://cdn.example/a.png",
                false,
                PrivateAddressSetting::Deny,
                false,
                resolver,
            )
            .await
        );
        let unresolved = Arc::new(ResolverFn(|_host: &str, _port: u16| Err(DnsFailure)));
        assert!(
            !async_is_safe_url(
                "https://cdn.example/a.png",
                false,
                PrivateAddressSetting::Deny,
                false,
                unresolved,
            )
            .await
        );
    }

    #[test]
    fn degraded_descriptors_never_panic_on_malformed_frames() {
        let default = DegradedRelayDescriptor::default();
        for raw in ["", "{oops", "null", "[]", "3", "\"text\"", "true"] {
            assert_eq!(parse_relay_capability_descriptor(raw), default, "{raw}");
        }

        // A `bool` is not an integer and wrong-typed strings degrade.
        let wrong_types = parse_relay_capability_descriptor(
            r#"{"contract_version": true, "max_message_length": true, "platform": 7, "label": [], "supports_edit": "yes", "markdown_dialect": 3, "len_unit": false}"#,
        );
        assert_eq!(wrong_types.contract_version, 1);
        assert_eq!(wrong_types.max_message_length, 4096);
        assert_eq!(wrong_types.platform, "");
        assert_eq!(wrong_types.label, "");
        assert!(!wrong_types.supports_edit);
        assert_eq!(wrong_types.markdown_dialect, "plain");
        assert_eq!(wrong_types.len_unit, "chars");

        for raw in [
            r#"{"contract_version": 0}"#,
            r#"{"contract_version": -1}"#,
            r#"{"contract_version": 1.5}"#,
            r#"{"contract_version": 4294967296}"#,
            r#"{"contract_version": null}"#,
        ] {
            assert_eq!(
                parse_relay_capability_descriptor(raw).contract_version,
                1,
                "{raw}"
            );
        }

        // `<= 0`, fractional, and overflowing floats default instead of panicking.
        for raw in [
            r#"{"max_message_length": 1e309}"#,
            r#"{"max_message_length": 0}"#,
            r#"{"max_message_length": -1}"#,
            r#"{"max_message_length": 0.0}"#,
            r#"{"max_message_length": 0.5}"#,
        ] {
            assert_eq!(
                parse_relay_capability_descriptor(raw).max_message_length,
                4096,
                "{raw}"
            );
        }
        assert_eq!(
            parse_relay_capability_descriptor(r#"{"max_message_length": 2000.0}"#)
                .max_message_length,
            2000
        );

        // A well-formed descriptor keeps every usable field.
        let valid = parse_relay_capability_descriptor(
            r#"{"contract_version": 2, "platform": "discord", "label": "Relay", "max_message_length": 2000, "supports_draft_streaming": true, "supports_edit": true, "supports_threads": false, "markdown_dialect": "discord", "len_unit": "chars", "supported_ops": ["send", "", 7, "edit"]}"#,
        );
        assert_eq!(valid.contract_version, 2);
        assert_eq!(valid.platform, "discord");
        assert_eq!(valid.label, "Relay");
        assert_eq!(valid.max_message_length, 2000);
        assert!(valid.supports_draft_streaming);
        assert!(valid.supports_edit);
        assert!(!valid.supports_threads);
        assert_eq!(valid.markdown_dialect, "discord");
        assert_eq!(valid.len_unit, "chars");
        assert_eq!(
            valid.supported_ops,
            vec!["send".to_owned(), "edit".to_owned()]
        );

        // A malformed `supported_ops` value degrades to an empty list.
        for raw in [
            r#"{"supported_ops": "send"}"#,
            r#"{"supported_ops": [3, null]}"#,
            r#"{"supported_ops": ["", ""]}"#,
        ] {
            assert!(
                parse_relay_capability_descriptor(raw)
                    .supported_ops
                    .is_empty(),
                "{raw}"
            );
        }
    }

    #[test]
    fn unnamed_platform_frames_abort_before_and_continue_after_negotiation() {
        // Before any platform negotiated: an unreadable frame aborts.
        assert_eq!(
            decide_relay_unusable_frame(&["discord", "slack"], &[]),
            RelayMalformedFrameDecision::AbortPreHandshake
        );
        assert_eq!(
            decide_relay_unusable_frame(&["discord"], &["discord"]),
            RelayMalformedFrameDecision::DropAndContinue
        );

        // Multi-platform negotiation: one described platform is not enough
        // while another expected platform is still unnamed.
        assert_eq!(
            decide_relay_unusable_frame(&["discord", "slack"], &["discord"]),
            RelayMalformedFrameDecision::AbortPreHandshake
        );
        assert_eq!(
            decide_relay_unusable_frame(&["discord", "slack"], &["slack", "discord"]),
            RelayMalformedFrameDecision::DropAndContinue
        );
        assert_eq!(
            decide_relay_unusable_frame(&[], &["discord"]),
            RelayMalformedFrameDecision::DropAndContinue
        );
    }

    #[test]
    fn pre_handshake_unreadable_frame_aborts_the_dial() {
        // An unreadable hello degrades to an unnamed platform, which no
        // expected platform can match, so the dial aborts pre-handshake.
        let unreadable = parse_relay_capability_descriptor("{oops");
        assert_eq!(unreadable.platform, "");
        assert_eq!(
            decide_relay_unusable_frame(&["discord"], &[unreadable.platform.as_str()]),
            RelayMalformedFrameDecision::AbortPreHandshake
        );

        // Once the relay hello'd the expected platform the same dropped frame
        // only costs the frame itself.
        let hello = parse_relay_capability_descriptor(r#"{"platform": "discord"}"#);
        assert_eq!(hello.platform, "discord");
        assert_eq!(
            decide_relay_unusable_frame(&["discord"], &[hello.platform.as_str()]),
            RelayMalformedFrameDecision::DropAndContinue
        );
    }
}
