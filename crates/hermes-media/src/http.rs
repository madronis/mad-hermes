//! Hardened HTTP plumbing shared by the media transports.
//!
//! Every outbound request is built through [`build_pinned_client`], which resolves
//! the destination host off the async runtime, checks every resolved address with
//! [`hermes_security::SsrfPolicy`], and pins those validated socket addresses on the
//! `reqwest` client. Redirects, ambient proxies, and late DNS re-resolution are all
//! disabled, so a name cannot pass validation and then resolve somewhere private at
//! connect time. Response payloads are always streamed through
//! [`read_bounded_response`] so a hostile or buggy upstream cannot force unbounded
//! allocation. Error bodies pass through [`sanitize_secret_text`] before they become
//! part of a [`hermes_core::HermesError`], which keeps provider keys out of logs and
//! model-visible messages.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::{Client, Response, StatusCode};
use url::{Host, Url};

/// Largest error payload retained from a failed HTTP response.
pub(crate) const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Maximum number of characters of an error body folded into an error message.
const MAX_ERROR_TEXT_CHARS: usize = 2_048;

/// Connect deadline applied to every media HTTP client.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum concurrent blocking DNS lookups across media transports.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Longest one request waits for a DNS lookup slot before failing fast.
///
/// A resolver that is parked in `getaddrinfo` cannot be cancelled, so callers
/// must not queue behind a full table of stuck lookups: they get a clear
/// capacity error they can retry instead of an unbounded wait.
const DNS_SLOT_WAIT: Duration = Duration::from_millis(500);

/// Timeout applied to awaiting DNS resolution.
///
/// The same deadline bounds how long a caller supervises a stalled blocking
/// resolver before abandoning it.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// Global cap on live blocking DNS resolver threads.
static DNS_SEMAPHORE: std::sync::LazyLock<std::sync::Arc<tokio::sync::Semaphore>> =
    std::sync::LazyLock::new(|| {
        std::sync::Arc::new(tokio::sync::Semaphore::new(DNS_LOOKUP_CONCURRENCY))
    });

/// Take one DNS slot, failing fast instead of queueing behind a full table.
async fn acquire_dns_slot(
    semaphore: &std::sync::Arc<tokio::sync::Semaphore>,
    wait: Duration,
) -> HermesResult<tokio::sync::OwnedSemaphorePermit> {
    tokio::time::timeout(wait, std::sync::Arc::clone(semaphore).acquire_owned())
        .await
        .map_err(|_| {
            HermesError::Provider(
                "media DNS lookup capacity is exhausted; retry the request".to_owned(),
            )
        })?
        .map_err(|error| {
            HermesError::Provider(format!("media DNS lookup semaphore failed: {error}"))
        })
}

/// Run one blocking DNS lookup under the global cap on live resolver threads.
///
/// The slot is acquired with a bounded, fail-fast wait and then moves into the
/// blocking closure, which drops it only once the resolver has returned. A slot
/// therefore stands for one resolver thread that is actually running, whether
/// its caller is still waiting or abandoned it at `supervision`: repeated
/// timeouts cannot park more threads than [`DNS_LOOKUP_CONCURRENCY`], and a
/// lookup that finds every slot held by stalled resolvers fails closed with the
/// capacity error until one of them returns.
async fn run_bounded_dns_lookup<F, T>(
    semaphore: &std::sync::Arc<tokio::sync::Semaphore>,
    wait: Duration,
    supervision: Duration,
    lookup: F,
) -> HermesResult<T>
where
    F: FnOnce() -> HermesResult<T> + Send + 'static,
    T: Send + 'static,
{
    let slot = acquire_dns_slot(semaphore, wait).await?;
    let task = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        lookup()
    });
    let Ok(joined) = tokio::time::timeout(supervision, task).await else {
        // The resolver is still running and still holds its slot. Its caller
        // gives up here, so a stalled resolver cannot hold the request past the
        // supervision deadline.
        return Err(HermesError::Timeout(
            "media DNS lookup timed out".to_owned(),
        ));
    };
    joined.map_err(|error| {
        HermesError::Provider(format!(
            "media endpoint resolution task failed: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?
}

/// Resolve, validate, and pin a media endpoint for one hardened HTTP client.
///
/// DNS resolution is blocking, so the whole
/// [`SsrfPolicy::resolve_and_validate_url`] check runs on the blocking pool. The
/// returned URL and client are paired deliberately: callers must send the request to
/// the returned URL (the host key used for pinning) and must never reuse the client
/// for a different host.
pub(crate) async fn build_pinned_client(
    raw_url: &str,
    allow_loopback: bool,
    timeout: Duration,
) -> HermesResult<(Url, Client)> {
    let (url, addrs) = resolve_media_endpoint(raw_url, allow_loopback).await?;
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout);
    if let Some(Host::Domain(domain)) = url.host() {
        let port = url.port_or_known_default().ok_or_else(|| {
            HermesError::Security(
                "media endpoint has no usable default port for IP pinning".to_owned(),
            )
        })?;
        let pinned = addrs
            .iter()
            .copied()
            .filter(|address| address.port() == port)
            .collect::<Vec<_>>();
        if pinned.is_empty() {
            return Err(HermesError::Security(
                "media endpoint resolved to no address matching its effective port".to_owned(),
            ));
        }
        builder = builder.resolve_to_addrs(domain, &pinned);
    }
    let client = builder.build().map_err(|error| {
        HermesError::Provider(format!(
            "failed to build media HTTP client: {}",
            Redactor::redact_text(&error.without_url().to_string(), None)
        ))
    })?;
    Ok((url, client))
}

/// Resolve and validate a media endpoint, checking every DNS answer.
///
/// `allow_loopback` is intentionally narrower than the SSRF policy's
/// `allow_private` flag: it only re-enables loopback hosts, and the resolved
/// addresses are re-checked to guarantee they are loopback. Private, link-local,
/// cloud-metadata, and all other non-public ranges stay refused in either mode.
pub(crate) async fn resolve_media_endpoint(
    raw_url: &str,
    allow_loopback: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let parsed = validate_media_endpoint(raw_url, allow_loopback)?;
    let allow_loopback = allow_loopback && host_is_loopback(&parsed);
    let owned = raw_url.to_owned();
    let (url, addrs) = resolve_and_validate_url_bounded(owned, allow_loopback).await?;
    if allow_loopback && !addrs.iter().all(|address| address.ip().is_loopback()) {
        return Err(HermesError::Security(
            "media endpoint resolved outside the loopback interface".to_owned(),
        ));
    }
    Ok((url, addrs))
}

/// Resolve and validate one endpoint under the global DNS slot cap.
async fn resolve_and_validate_url_bounded(
    raw_url: String,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    run_bounded_dns_lookup(
        &DNS_SEMAPHORE,
        DNS_SLOT_WAIT,
        DNS_LOOKUP_TIMEOUT,
        move || {
            SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private)
                .map_err(|error| sanitize_endpoint_error(error, &raw_url))
        },
    )
    .await
}

/// Validate the static shape and literal address of an outbound media endpoint.
///
/// This is the synchronous gate used by constructors and server-supplied URL
/// parsing; every request additionally passes through `build_pinned_client`, which
/// performs DNS resolution on the blocking pool, checks every resolved address, and
/// pins the result. The check here is strict by default. All non-loopback endpoints
/// must use `https://`. Passing `allow_loopback` permits only loopback destinations
/// (`127.0.0.0/8`, `::1`, `localhost`, or `*.localhost`), including plaintext
/// `http://`, so local mock servers and on-device gateways can be exercised;
/// private, link-local, and cloud metadata addresses remain blocked.
pub fn validate_media_endpoint(raw_url: &str, allow_loopback: bool) -> HermesResult<Url> {
    let parsed = Url::parse(raw_url).map_err(|error| {
        HermesError::Validation(format!(
            "media endpoint is not a valid URL: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?;
    let validated = match SsrfPolicy::validate_url(raw_url, false) {
        Ok(url) => url,
        Err(_) if allow_loopback && host_is_loopback(&parsed) => {
            SsrfPolicy::validate_url(raw_url, true)
                .map_err(|error| sanitize_endpoint_error(error, raw_url))?
        }
        Err(error) => return Err(sanitize_endpoint_error(error, raw_url)),
    };
    if validated.scheme() == "http" && !(allow_loopback && host_is_loopback(&validated)) {
        return Err(HermesError::Security(
            "media endpoint must use https:// for non-loopback hosts".to_owned(),
        ));
    }
    Ok(validated)
}

fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    if !raw_url.is_empty() {
        let trimmed = raw_url.trim();
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, "[REDACTED]");
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, "[REDACTED]");
            }
            if !url.username().is_empty() || url.password().is_some() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
                if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                    sanitized = sanitized.replace(password, "[REDACTED]");
                }
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

/// Wrap the SSRF rejection so no credential-bearing URL is echoed verbatim.
fn sanitize_endpoint_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(reason) => HermesError::Security(format!(
            "media endpoint rejected by SSRF policy: {}",
            sanitize_url_message(&reason, raw_url)
        )),
        HermesError::Validation(reason) => {
            HermesError::Validation(sanitize_url_message(&reason, raw_url))
        }
        HermesError::Provider(reason) => {
            HermesError::Provider(sanitize_url_message(&reason, raw_url))
        }
        other => other,
    }
}

/// Whether a parsed URL targets only the local loopback interface.
fn host_is_loopback(url: &Url) -> bool {
    match url.host() {
        Some(Host::Ipv4(address)) => address.is_loopback(),
        Some(Host::Ipv6(address)) => address.is_loopback(),
        Some(Host::Domain(domain)) => {
            let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
            normalized == "localhost" || normalized.ends_with(".localhost")
        }
        None => false,
    }
}

/// Whether one media-proxy host matches the domain-name allowlist.
///
/// The allowlist compares domain suffixes, and an IPv6 zone ID is free text, so
/// the match is fail-closed before any suffix comparison: a host containing
/// `%` is refused outright (an address literal such as `[::1%.fal.media]`
/// must not be accepted as a `fal.media` subdomain), and bracketed or bare IP
/// literals never match a domain entry. An entry `*.example.com` matches
/// `example.com` and every `.example.com` subdomain; an exact entry matches
/// only itself. Hosts are compared after trimming, lowercasing, and removing
/// trailing root dots.
#[must_use]
pub fn media_proxy_host_allowed(host: &str, allowed: &[&str]) -> bool {
    let normalized = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if normalized.is_empty()
        || normalized.contains('%')
        || normalized.starts_with('[')
        || normalized.contains(']')
        || normalized.parse::<IpAddr>().is_ok()
    {
        return false;
    }
    allowed.iter().any(|entry| {
        let entry = entry.trim().trim_end_matches('.').to_ascii_lowercase();
        if let Some(suffix) = entry.strip_prefix("*.") {
            return normalized == suffix
                || normalized
                    .strip_suffix(suffix)
                    .is_some_and(|subdomain| subdomain.ends_with('.'));
        }
        normalized == entry.trim_start_matches(['*', '.'])
    })
}

/// Whether a media-proxy URL may be fetched under the domain-name allowlist.
///
/// The URL must parse, use `http`/`https`, carry no embedded credentials, and
/// its host must pass [`media_proxy_host_allowed`]. This check applies to the
/// first URL and to every redirect target; anything unparsable fails closed.
#[must_use]
pub fn media_proxy_url_allowed(raw_url: &str, allowed: &[&str]) -> bool {
    let Ok(url) = Url::parse(raw_url.trim()) else {
        return false;
    };
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return false;
    }
    match url.host() {
        Some(Host::Domain(domain)) => media_proxy_host_allowed(domain, allowed),
        Some(Host::Ipv4(_) | Host::Ipv6(_)) | None => false,
    }
}

/// Whether two URLs share an exact origin (scheme, host, and effective port).
///
/// Host comparison is case-insensitive and uses the parsed [`Host`] value so IPv4,
/// IPv6, and domain forms are compared canonically. Default ports (`80`/`443`) are
/// normalized before comparison.
pub(crate) fn same_origin(base: &Url, candidate: &Url) -> bool {
    if !base.scheme().eq_ignore_ascii_case(candidate.scheme()) {
        return false;
    }
    let hosts_match = match (base.host(), candidate.host()) {
        (Some(Host::Domain(left)), Some(Host::Domain(right))) => left.eq_ignore_ascii_case(right),
        (Some(Host::Ipv4(left)), Some(Host::Ipv4(right))) => left == right,
        (Some(Host::Ipv6(left)), Some(Host::Ipv6(right))) => left == right,
        _ => false,
    };
    hosts_match && base.port_or_known_default() == candidate.port_or_known_default()
}

/// Refuse a credential-bearing request whose URL is not on the configured origin.
///
/// The diagnostic only names schemes, hosts, and effective ports; it never echoes a
/// query string, path, or credential-bearing component.
pub(crate) fn ensure_same_origin(base: &Url, candidate: &Url, label: &str) -> HermesResult<()> {
    if same_origin(base, candidate) {
        return Ok(());
    }
    Err(HermesError::Security(format!(
        "{label} origin '{}' does not match the provider origin '{}'; refusing to send credentials",
        origin_scope(candidate),
        origin_scope(base)
    )))
}

/// Compact `scheme://host:port` description used in security diagnostics.
fn origin_scope(url: &Url) -> String {
    let scheme = url.scheme();
    let host = url.host_str().unwrap_or("<missing>");
    match url.port_or_known_default() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    }
}

/// Append an API suffix to an already validated base URL.
///
/// The base may be an origin (`https://api.openai.com`) or already include `/v1`;
/// a leading `v1/` in `suffix` is de-duplicated. Query and fragment components from
/// the base are discarded so credentials cannot ride along in a query string.
pub(crate) fn join_endpoint(base: &Url, suffix: &str) -> HermesResult<Url> {
    let mut suffix = suffix.trim_matches('/');
    if suffix.is_empty() {
        return Err(HermesError::Validation(
            "API endpoint suffix must not be empty".to_owned(),
        ));
    }
    if suffix
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(HermesError::Validation(format!(
            "API endpoint suffix '{suffix}' contains an unsafe path segment"
        )));
    }
    let mut base_path = base.path().trim_end_matches('/').to_owned();
    if base_path.ends_with("/v1")
        && let Some(rest) = suffix.strip_prefix("v1/")
    {
        suffix = rest;
    }
    base_path.push('/');
    base_path.push_str(suffix);
    let mut url = base.clone();
    url.set_path(&base_path);
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

/// Resolve a server-provided absolute or relative job URL, validate it, and
/// confine it to the polling origin.
///
/// The resolved URL must share the base origin (scheme, host, and effective
/// port), so a server-returned absolute or scheme-relative polling URL cannot
/// pivot to a foreign host or another loopback port.
pub(crate) fn resolve_server_url(base: &Url, raw: &str, allow_loopback: bool) -> HermesResult<Url> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "server returned an empty polling URL".to_owned(),
        ));
    }
    let candidate = if Url::parse(trimmed).is_ok() {
        trimmed.to_owned()
    } else {
        base.join(trimmed)
            .map_err(|error| {
                HermesError::Provider(format!(
                    "server returned an unusable polling URL: {}",
                    Redactor::redact_text(&error.to_string(), None)
                ))
            })?
            .to_string()
    };
    let validated = validate_media_endpoint(&candidate, allow_loopback)?;
    ensure_same_origin(base, &validated, "polling URL")?;
    Ok(validated)
}

/// Read at most `limit` response bytes, rejecting an oversized payload.
pub(crate) async fn read_bounded_response(
    response: Response,
    limit: usize,
    label: &str,
) -> HermesResult<Vec<u8>> {
    read_bounded_response_with_secret(response, limit, label, None).await
}

/// Read at most `limit` response bytes, scrubbing `secret` and request URLs on stream errors.
pub(crate) async fn read_bounded_response_with_secret(
    mut response: Response,
    limit: usize,
    label: &str,
    secret: Option<&str>,
) -> HermesResult<Vec<u8>> {
    if let Some(length) = response.content_length()
        && length > u64::try_from(limit).unwrap_or(u64::MAX)
    {
        return Err(HermesError::Provider(format!(
            "{label} declared {length} bytes, exceeding the {limit}-byte limit"
        )));
    }
    let mut payload = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        let stripped = error.without_url().to_string();
        let sanitized = sanitize_secret_text(&stripped, secret);
        HermesError::Provider(format!(
            "{label} body stream failed: {}",
            truncate_chars(sanitized.trim(), MAX_ERROR_TEXT_CHARS)
        ))
    })? {
        if payload.len().saturating_add(chunk.len()) > limit {
            return Err(HermesError::Provider(format!(
                "{label} response exceeded the {limit}-byte limit"
            )));
        }
        payload.extend_from_slice(&chunk);
    }
    Ok(payload)
}

/// Drain a bounded, lossy UTF-8 error body for inclusion in diagnostics.
pub(crate) async fn read_error_body(response: Response) -> String {
    match read_bounded_response(response, MAX_ERROR_BODY_BYTES, "provider error").await {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => "<unreadable error body>".to_owned(),
    }
}

/// Build a redacted provider error for a non-success HTTP status.
pub(crate) fn status_error(
    provider: &str,
    status: StatusCode,
    body: &str,
    secret: Option<&str>,
) -> HermesError {
    let sanitized = sanitize_secret_text(body, secret);
    let trimmed = sanitized.trim();
    let summary = if trimmed.is_empty() {
        status
            .canonical_reason()
            .unwrap_or("no status description")
            .to_owned()
    } else {
        truncate_chars(trimmed, MAX_ERROR_TEXT_CHARS)
    };
    HermesError::Provider(format!(
        "{provider} returned HTTP {}: {summary}",
        status.as_u16()
    ))
}

/// Redact one explicit secret value before applying known secret-shape redaction.
pub(crate) fn sanitize_secret_text(text: &str, secret: Option<&str>) -> String {
    let scrubbed = if let Some(secret) = secret
        && secret.len() >= 4
        && !secret.trim().is_empty()
    {
        std::borrow::Cow::Owned(text.replace(secret, "[REDACTED]"))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    Redactor::redact_text(&scrubbed, None)
}

/// Strip Unicode control characters from short metadata fields.
pub(crate) fn strip_control_chars(text: &str) -> String {
    text.chars()
        .filter(|character| !character.is_control())
        .collect()
}

/// Convert a reqwest transport failure into a URL-stripped, redacted provider error.
#[cfg(test)]
pub(crate) fn transport_error(provider: &str, error: &reqwest::Error) -> HermesError {
    let mut message = error.to_string();
    if let Some(url) = error.url() {
        message = message
            .replace(&format!(" for url ({url})"), "")
            .replace(url.as_str(), "[REDACTED_URL]");
    }
    let sanitized = sanitize_secret_text(&message, None);
    HermesError::Provider(format!(
        "{provider} request failed: {}",
        truncate_chars(sanitized.trim(), MAX_ERROR_TEXT_CHARS)
    ))
}

/// Convert a reqwest transport failure into a redacted provider error, calling
/// [`reqwest::Error::without_url`] and scrubbing an explicit `secret`.
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn transport_error_with_secret(
    provider: &str,
    error: reqwest::Error,
    secret: Option<&str>,
) -> HermesError {
    let stripped = error.without_url().to_string();
    let sanitized = sanitize_secret_text(&stripped, secret);
    HermesError::Provider(format!(
        "{provider} request failed: {}",
        truncate_chars(sanitized.trim(), MAX_ERROR_TEXT_CHARS)
    ))
}

/// Parse a bounded JSON response without echoing its payload on failure.
pub(crate) fn parse_json_response(bytes: &[u8], provider: &str) -> HermesResult<serde_json::Value> {
    serde_json::from_slice(bytes).map_err(|error| {
        HermesError::Provider(format!(
            "{provider} returned invalid JSON: {}",
            Redactor::redact_text(&error.to_string(), None)
        ))
    })
}

/// Truncate `text` to at most `max_chars` Unicode scalar values.
pub(crate) fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_owned();
    }
    if max_chars <= 3 {
        return text.chars().take(max_chars).collect();
    }
    let mut truncated: String = text.chars().take(max_chars - 3).collect();
    truncated.push_str("...");
    truncated
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dns_slots_fail_fast_and_outlive_an_abandoned_caller() {
        let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(1));
        let held = std::sync::Arc::clone(&semaphore)
            .acquire_owned()
            .await
            .unwrap();

        // Every slot is held: a caller fails fast with a capacity error instead
        // of queueing behind a full table.
        let started = std::time::Instant::now();
        let error = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(20),
            Duration::from_secs(5),
            || Ok(()),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("capacity"), "{error}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "a full table made the caller wait: {:?}",
            started.elapsed()
        );

        drop(held);

        // A resolver parked past the supervision deadline is abandoned by its
        // caller, but it keeps its slot while its thread is still running.
        let stalled = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(20),
            Duration::from_millis(50),
            || {
                std::thread::sleep(Duration::from_millis(400));
                Ok(())
            },
        )
        .await;
        assert!(
            matches!(&stalled, Err(HermesError::Timeout(_))),
            "{stalled:?}"
        );
        assert_eq!(
            semaphore.available_permits(),
            0,
            "an abandoned resolver released its slot while its thread was live"
        );

        // With the only slot held by a live resolver thread, the next lookup
        // fails closed instead of parking another thread on the blocking pool.
        let refused = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(20),
            Duration::from_secs(5),
            || Ok(5_u32),
        )
        .await
        .unwrap_err();
        assert!(refused.to_string().contains("capacity"), "{refused}");
        assert_eq!(semaphore.available_permits(), 0);

        // The slot returns once the abandoned resolver has exited, and only a
        // lookup started after that can run.
        let next = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_secs(5),
            Duration::from_secs(5),
            || Ok(7_u32),
        )
        .await
        .unwrap();
        assert_eq!(next, 7);
        assert_eq!(semaphore.available_permits(), 1);
    }

    #[tokio::test]
    async fn repeated_timeouts_never_exceed_the_live_resolver_cap() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        const LIVE_RESOLVERS: usize = 2;
        const STALL: Duration = Duration::from_millis(150);

        let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(LIVE_RESOLVERS));
        let live = std::sync::Arc::new(AtomicUsize::new(0));
        let peak = std::sync::Arc::new(AtomicUsize::new(0));

        // Every lookup stalls past its supervision deadline, so every caller
        // abandons its resolver while the resolver thread is still running.
        for _ in 0..8 {
            let live = std::sync::Arc::clone(&live);
            let peak = std::sync::Arc::clone(&peak);
            let outcome = run_bounded_dns_lookup(
                &semaphore,
                Duration::from_secs(10),
                Duration::from_millis(20),
                move || {
                    let running = live.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(running, Ordering::SeqCst);
                    std::thread::sleep(STALL);
                    live.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                },
            )
            .await;
            assert!(
                matches!(&outcome, Err(HermesError::Timeout(_))),
                "{outcome:?}"
            );
        }

        // An abandoned resolver keeps its slot until its thread exits, so no
        // more than `LIVE_RESOLVERS` resolver threads were ever live at once.
        let peak_live = peak.load(Ordering::SeqCst);
        assert!(
            peak_live <= LIVE_RESOLVERS,
            "abandoned lookups parked {peak_live} resolver threads at once"
        );

        // The last abandoned resolvers still hold their slots; each slot is
        // returned once its resolver exits.
        let drain_by = tokio::time::Instant::now() + Duration::from_secs(10);
        while semaphore.available_permits() < LIVE_RESOLVERS
            && tokio::time::Instant::now() < drain_by
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            semaphore.available_permits(),
            LIVE_RESOLVERS,
            "a slot outlived its resolver thread"
        );
        assert_eq!(live.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn dns_slots_are_released_when_the_lookup_finishes_or_fails() {
        let semaphore = std::sync::Arc::new(tokio::sync::Semaphore::new(2));
        run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(20),
            Duration::from_secs(5),
            || Ok("resolved"),
        )
        .await
        .unwrap();
        assert_eq!(semaphore.available_permits(), 2);

        let failed = run_bounded_dns_lookup(
            &semaphore,
            Duration::from_millis(20),
            Duration::from_secs(5),
            || Err::<(), _>(HermesError::Security("rejected".to_owned())),
        )
        .await;
        assert!(
            matches!(&failed, Err(HermesError::Security(_))),
            "{failed:?}"
        );
        assert_eq!(semaphore.available_permits(), 2);
    }

    #[test]
    fn sanitize_secret_text_scrubs_explicit_secret_before_redactor() {
        // If Redactor ran first and replaced only an inner substring, the suffix would survive.
        let secret = "sk-proj-1234567890abcdefghij-tailmarker";
        let scrubbed = sanitize_secret_text(&format!("failed with {secret} now"), Some(secret));
        assert!(!scrubbed.contains("tailmarker"), "{scrubbed}");
        assert!(!scrubbed.contains(secret), "{scrubbed}");
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");

        // Whitespace-only secrets are ignored.
        assert_eq!(sanitize_secret_text("a    b", Some("    ")), "a    b");
    }

    #[test]
    fn truncate_chars_respects_max_chars() {
        assert_eq!(truncate_chars("abcdef", 6), "abcdef");
        assert_eq!(truncate_chars("abcdefg", 6), "abc...");
        assert_eq!(truncate_chars("abcdefg", 3), "abc");
        assert_eq!(truncate_chars("abcdefg", 0), "");
        assert_eq!(truncate_chars(&"é".repeat(50), 10).chars().count(), 10);
    }

    #[tokio::test]
    async fn transport_error_with_secret_strips_url_and_scrubs_secret() {
        // Keep the listener bound for the duration of the request so parallel
        // tests in this binary can never rebind the ephemeral port. The single
        // accepted connection is dropped without sending any bytes, which
        // deterministically yields a reqwest transport error on the client.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((stream, _)) = listener.accept().await {
                drop(stream);
            }
        });

        let url = format!("http://{addr}/secret-path?api_key=custom_url_secret_999");
        let err = Client::new().get(&url).send().await.unwrap_err();
        assert!(err.url().is_some());

        let ref_rendered = transport_error("Test", &err).to_string();
        assert!(
            !ref_rendered.contains("custom_url_secret_999"),
            "{ref_rendered}"
        );
        assert!(!ref_rendered.contains("secret-path"), "{ref_rendered}");

        let owned_rendered =
            transport_error_with_secret("Test", err, Some("error sending")).to_string();
        assert!(
            !owned_rendered.contains("custom_url_secret_999"),
            "{owned_rendered}"
        );
        assert!(!owned_rendered.contains("secret-path"), "{owned_rendered}");
        assert!(
            !owned_rendered.contains("error sending"),
            "{owned_rendered}"
        );
        assert!(owned_rendered.contains("[REDACTED]"), "{owned_rendered}");
    }

    #[test]
    fn validate_media_endpoint_requires_https_for_non_loopback_and_preserves_query() {
        assert!(matches!(
            validate_media_endpoint("http://api.openai.com/v1/audio/speech", false),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            validate_media_endpoint("http://api.openai.com/v1/audio/speech", true),
            Err(HermesError::Security(_))
        ));
        let ok = validate_media_endpoint(
            "https://api.openai.com/v1/images/generations?sig=abc",
            false,
        )
        .unwrap();
        assert_eq!(ok.query(), Some("sig=abc"));
        assert!(validate_media_endpoint("http://127.0.0.1:8080/v1/audio/speech", true).is_ok());
        assert!(validate_media_endpoint("http://localhost:8080/v1/audio/speech", true).is_ok());
        assert!(matches!(
            validate_media_endpoint("http://127.0.0.1:8080/v1/audio/speech", false),
            Err(HermesError::Security(_))
        ));
    }

    #[tokio::test]
    async fn resolve_media_endpoint_rejects_plaintext_non_loopback_and_sanitizes_errors() {
        assert!(matches!(
            resolve_media_endpoint("http://api.openai.com/v1/audio/speech", true).await,
            Err(HermesError::Security(_))
        ));
        let raw = "https://bob:pw_secret_42@10.0.0.2/img.png?sig=sig_secret_77#frag";
        let err = resolve_and_validate_url_bounded(raw.to_owned(), false)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_secret_42"), "{err}");
        assert!(!err.contains("sig_secret_77"), "{err}");
        assert!(!err.contains("bob:"), "{err}");
        assert!(!err.contains("frag"), "{err}");
        let synthesized = sanitize_endpoint_error(
            HermesError::Security(format!("blocked {raw} for policy")),
            raw,
        )
        .to_string();
        assert!(synthesized.contains("https://10.0.0.2"), "{synthesized}");
        assert!(!synthesized.contains("pw_secret_42"), "{synthesized}");
        assert!(!synthesized.contains("sig_secret_77"), "{synthesized}");
        assert!(!synthesized.contains("img.png"), "{synthesized}");
    }

    #[test]
    fn sanitize_url_message_redacts_password_only_authority() {
        let raw = "https://:zq7vimek3p@example.com/media";
        // The message renders the URL with an explicit default port, so
        // neither the raw URL nor its parsed serialization matches the
        // embedded text; only the authority-stripping path can remove the
        // password of a username-less URL.
        let message = "request to https://:zq7vimek3p@example.com:443/media failed";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("zq7vimek3p"), "{rendered}");
        assert!(!rendered.contains(":@"), "{rendered}");
        assert!(
            rendered.contains("https://example.com:443/media"),
            "{rendered}"
        );
    }

    #[test]
    fn resolve_server_url_confines_polling_to_the_base_origin() {
        let base = Url::parse("https://api.fal.example").unwrap();
        let resolved = resolve_server_url(&base, "/v1/queues/item", false).unwrap();
        assert_eq!(resolved.as_str(), "https://api.fal.example/v1/queues/item");
        let resolved =
            resolve_server_url(&base, "https://api.fal.example/v1/queues/item", false).unwrap();
        assert_eq!(resolved.as_str(), "https://api.fal.example/v1/queues/item");

        // Foreign hosts, scheme-relative pivots, and same-host port pivots
        // are refused before any client or request is built.
        for raw in [
            "https://evil.example.com/status",
            "//evil.example.com/status",
            "https://api.fal.example:8443/status",
        ] {
            assert!(
                resolve_server_url(&base, raw, false).is_err(),
                "cross-origin polling URL accepted: {raw}"
            );
        }

        // Loopback polling cannot pivot to another loopback port either.
        let loopback = Url::parse("http://127.0.0.1:8080").unwrap();
        assert!(
            resolve_server_url(&loopback, "http://127.0.0.1:9999/status", true).is_err(),
            "loopback port pivot accepted"
        );
        let resolved = resolve_server_url(&loopback, "/v1/queues/item", true).unwrap();
        assert_eq!(resolved.as_str(), "http://127.0.0.1:8080/v1/queues/item");
    }

    #[test]
    fn ipv6_zone_id_hosts_never_match_the_media_proxy_allowlist() {
        let allowed = [
            "fal.media",
            "fal.run",
            "v3.fal.media",
            "storage.googleapis.com",
            "*.fal.media",
            "*.fal.run",
        ];
        for address in ["::1", "::ffff:127.0.0.1"] {
            let literal = format!("http://[{address}%.fal.media]/x.png");
            assert!(
                !media_proxy_url_allowed(&literal, &allowed),
                "zone-ID URL accepted: {literal}"
            );
            let host = format!("[{address}%.fal.media]");
            assert!(
                !media_proxy_host_allowed(&host, &allowed),
                "zone-ID host accepted: {host}"
            );
        }
        assert!(!media_proxy_host_allowed("::1%.fal.media", &allowed));
        assert!(!media_proxy_host_allowed("[::1]", &allowed));
        assert!(!media_proxy_host_allowed("::1", &allowed));
        assert!(!media_proxy_host_allowed("127.0.0.1", &allowed));
        assert!(!media_proxy_host_allowed("::ffff:127.0.0.1", &allowed));
        assert!(!media_proxy_url_allowed(
            "http://127.0.0.1:8080/x.png",
            &allowed
        ));
        assert!(!media_proxy_url_allowed(
            "http://[::1]:8080/x.png",
            &allowed
        ));
    }

    #[test]
    fn media_proxy_allowlist_matches_domain_names_only() {
        let allowed = ["fal.media", "storage.googleapis.com", "*.fal.media"];
        assert!(media_proxy_host_allowed("fal.media", &allowed));
        assert!(media_proxy_host_allowed("v3.fal.media", &allowed));
        assert!(media_proxy_host_allowed("V3.FAL.MEDIA.", &allowed));
        assert!(media_proxy_host_allowed("storage.googleapis.com", &allowed));
        assert!(!media_proxy_host_allowed("notfal.media", &allowed));
        assert!(!media_proxy_host_allowed("fal.media.evil.com", &allowed));
        assert!(!media_proxy_host_allowed("evil.com", &allowed));
        assert!(media_proxy_url_allowed(
            "https://queue.fal.media/v1/queues/x?sig=1",
            &allowed
        ));
        assert!(media_proxy_url_allowed(
            "https://fal.media/media/abc",
            &allowed
        ));
        assert!(!media_proxy_url_allowed(
            "https://notfal.media/x.png",
            &allowed
        ));
        assert!(!media_proxy_url_allowed(
            "https://user:pw@v3.fal.media/x.png",
            &allowed
        ));
        assert!(!media_proxy_url_allowed(
            "ftp://v3.fal.media/x.png",
            &allowed
        ));
        assert!(!media_proxy_url_allowed("not a url", &allowed));
        assert!(!media_proxy_url_allowed("", &allowed));
    }
}
