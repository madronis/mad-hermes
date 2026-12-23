//! Browser URL admission and model-visible secret redaction.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use url::{Host, Url};

/// Maximum number of entries accepted by either optional domain list.
pub const MAX_DOMAIN_RULES: usize = 1_024;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: Semaphore = Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Run a blocking DNS lookup under the crate-wide 16-permit concurrency cap
/// and separate acquire/lookup timeouts (10 s each). The permit stays bound to
/// the blocking closure so a timed-out caller cannot spawn unbounded parked OS
/// threads inside `getaddrinfo`.
pub(crate) async fn run_bounded_dns_lookup<T, F>(label: &str, lookup: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let permit = timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| HermesError::Timeout(format!("{label} DNS resolution slot timed out")))?
        .map_err(|error| HermesError::Tool(format!("{label} DNS semaphore failed: {error}")))?;
    let task = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        lookup()
    });
    timeout(DNS_LOOKUP_TIMEOUT, task)
        .await
        .map_err(|_| HermesError::Timeout(format!("{label} DNS resolution timed out")))?
        .map_err(|error| {
            HermesError::Tool(format!("{label} DNS resolution task failed: {error}"))
        })?
}

/// Minimum character length for a standalone username or query value scrubbed
/// from a diagnostic; shorter fragments match no credential convention and
/// would corrupt ordinary diagnostic prose. Explicit passwords and values of
/// sensitive query parameters are scrubbed at any non-empty length.
const MIN_SCRUBBED_URL_VALUE_CHARS: usize = 3;

/// Cap on the distinct scrub needles scanned for one message. Each distinct
/// needle is scanned at most once no matter how many query parameters echo
/// the same value, so `K` repeated values cost one bounded scan instead of
/// `K` scans and `K^2` spans. Exceeding the cap fails the whole sanitizer
/// closed: once one scrub target was dropped no rendered fragment of the
/// diagnostic can be trusted.
const MAX_URL_SCRUB_NEEDLES: usize = 1_024;

/// Replacement emitted for every URL whose credentials, path, query, or
/// fragment cannot be safely rendered, and for a diagnostic that exceeded the
/// scrub-needle cap.
const REDACTED_URL_PLACEHOLDER: &str = "[REDACTED_URL]";

/// Whether a URL scheme is safe to retain as a diagnostic origin. Every other
/// scheme, including `file`, `ftp`, and all non-HTTP/WS schemes, is fully
/// redacted.
fn is_diagnostic_origin_scheme(scheme: &str) -> bool {
    matches!(scheme, "http" | "https" | "ws" | "wss")
}

/// Query-parameter names whose values are unconditionally scrubbed from a
/// diagnostic, however short the value is.
fn is_sensitive_query_parameter(name: &str) -> bool {
    const SENSITIVE_QUERY_PARAMETERS: &[&str] = &[
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "session",
        "sessionid",
        "password",
        "passwd",
        "pwd",
        "secret",
        "api_key",
        "apikey",
        "key",
        "pin",
        "otp",
        "code",
        "auth",
        "authorization",
        "signature",
        "credential",
        "client_secret",
    ];
    SENSITIVE_QUERY_PARAMETERS.contains(&name.to_ascii_lowercase().as_str())
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Percent-decode `value` for diagnostic scrubbing, returning `None` only
/// when the input contains no percent sign. Invalid UTF-8 produced by
/// escapes such as `%FF` is decoded lossily, so a single invalid byte cannot
/// disable scrubbing of the percent-decoded secret text around it.
fn percent_decode_for_scrub(value: &str) -> Option<String> {
    let bytes = value.as_bytes();
    if !bytes.contains(&b'%') {
        return None;
    }
    let mut decoded: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let high = bytes.get(index + 1).copied().and_then(hex_digit);
            let low = bytes.get(index + 2).copied().and_then(hex_digit);
            if let (Some(high), Some(low)) = (high, low) {
                decoded.push(high * 16 + low);
                index += 3;
                continue;
            }
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    Some(String::from_utf8_lossy(&decoded).into_owned())
}

/// One collected scrub interval over the original diagnostic message.
///
/// `replacement` is `Some` only for URL-form spans, which render the
/// surviving `scheme://host[:port]` origin (or `[REDACTED_URL]`); every
/// other span renders [`REDACTED_PLACEHOLDER`].
struct UrlScrubSpan<'a> {
    start: usize,
    end: usize,
    replacement: Option<&'a str>,
}

/// Deduplicated scrub targets collected for one diagnostic message.
///
/// `capped` records that at least one distinct target was rejected because
/// [`MAX_URL_SCRUB_NEEDLES`] was reached. The caller must fail the whole
/// diagnostic closed when it is set, because a dropped target can survive in
/// a query value, path segment, fragment, or userinfo echo.
#[derive(Default)]
struct UrlScrubNeedles {
    seen: BTreeSet<String>,
    capped: bool,
}

impl UrlScrubNeedles {
    /// Admit `needle` for scanning, returning `false` when it is empty,
    /// already scanned, or rejected by the cap. Rejection by the cap sets the
    /// fail-closed signal; repeated targets stay silent because they are
    /// already covered by an earlier scan.
    fn admit(&mut self, needle: &str) -> bool {
        if needle.is_empty() || self.seen.contains(needle) {
            return false;
        }
        if self.seen.len() >= MAX_URL_SCRUB_NEEDLES {
            self.capped = true;
            return false;
        }
        self.seen.insert(needle.to_owned());
        true
    }
}

/// Collect every non-overlapping occurrence of `needle` in `message` as one
/// scrub span, mirroring `str::replace` match semantics (the scan resumes
/// after each match, so spans never overlap within one needle).
///
/// `needles` deduplicates the scan: a needle already collected for this
/// message is skipped entirely, so `K` query parameters echoing the same
/// value produce one O(message) scan and one span per separated occurrence
/// cluster — never `K` scans and `K^2` spans. The set is capped at
/// [`MAX_URL_SCRUB_NEEDLES`] distinct needles; a target rejected by the cap
/// sets [`UrlScrubNeedles::capped`] so the caller discards the whole
/// diagnostic instead of leaking the unscanned target. All URL-form needles
/// collected by one `sanitize_url_message` call share the same replacement,
/// so skipping a repeated needle can never drop a span with a different
/// replacement.
fn collect_url_scrub_spans<'a>(
    message: &str,
    needle: &str,
    replacement: Option<&'a str>,
    spans: &mut Vec<UrlScrubSpan<'a>>,
    needles: &mut UrlScrubNeedles,
) {
    if !needles.admit(needle) {
        return;
    }
    // Occurrences of one needle are non-overlapping, so adjacent or touching
    // ones coalesce into a single maximal span while scanning: the collected
    // spans stay bounded by the number of separated occurrence clusters.
    let mut cluster: Option<(usize, usize)> = None;
    let mut cursor = 0_usize;
    while let Some(found) = message.get(cursor..).and_then(|rest| rest.find(needle)) {
        let start = cursor + found;
        let Some(end) = start.checked_add(needle.len()) else {
            break;
        };
        match cluster {
            Some((cluster_start, cluster_end)) if start <= cluster_end => {
                cluster = Some((cluster_start, cluster_end.max(end)));
            }
            _ => {
                if let Some((cluster_start, cluster_end)) = cluster.take() {
                    spans.push(UrlScrubSpan {
                        start: cluster_start,
                        end: cluster_end,
                        replacement,
                    });
                }
                cluster = Some((start, end));
            }
        }
        cursor = end;
    }
    if let Some((cluster_start, cluster_end)) = cluster.take() {
        spans.push(UrlScrubSpan {
            start: cluster_start,
            end: cluster_end,
            replacement,
        });
    }
}

/// Render `message` with the collected scrub spans applied in one pass.
///
/// Overlapping and adjacent spans merge into maximal covered intervals, so a
/// value that is a substring of a placeholder inserted for an earlier span
/// (`RED`, `ACT`, `TED` inside `[REDACTED]`) can never re-expand previously
/// emitted placeholders: the scan runs against the original message only and
/// every merged interval emits its replacement exactly once.
fn render_url_scrubbed_message(message: &str, spans: &[UrlScrubSpan<'_>]) -> String {
    if spans.is_empty() {
        return message.to_owned();
    }
    let mut ordered: Vec<&UrlScrubSpan<'_>> = spans.iter().collect();
    ordered.sort_unstable_by_key(|span| (span.start, span.end));
    let mut rendered = String::with_capacity(message.len());
    let mut cursor = 0_usize;
    let mut pending: Option<(usize, usize, Option<&str>)> = None;
    for span in ordered {
        match pending {
            Some((start, end, replacement)) if span.start <= end => {
                pending = Some((start, end.max(span.end), replacement.or(span.replacement)));
            }
            _ => {
                if let Some((start, end, replacement)) = pending.take() {
                    if let Some(kept) = message.get(cursor..start) {
                        rendered.push_str(kept);
                    }
                    rendered.push_str(replacement.unwrap_or(REDACTED_PLACEHOLDER));
                    cursor = end;
                }
                pending = Some((span.start, span.end, span.replacement));
            }
        }
    }
    if let Some((start, end, replacement)) = pending.take() {
        if let Some(kept) = message.get(cursor..start) {
            rendered.push_str(kept);
        }
        rendered.push_str(replacement.unwrap_or(REDACTED_PLACEHOLDER));
        cursor = end;
    }
    if let Some(tail) = message.get(cursor..) {
        rendered.push_str(tail);
    }
    rendered
}

/// Percent-decode a form-urlencoded query component for scrubbing.
///
/// Unlike userinfo decoding, `+` decodes to a space before percent-decoding,
/// so `?a=b+c` scrubs its decoded `b c` form as well.
fn percent_decode_query_for_scrub(value: &str) -> Option<String> {
    if !value.contains('%') && !value.contains('+') {
        return None;
    }
    let spaced = if value.contains('+') {
        value.replace('+', " ")
    } else {
        value.to_owned()
    };
    Some(percent_decode_for_scrub(&spaced).unwrap_or(spaced))
}

/// Collect scrub spans for one query string: the `?query` form, the bare
/// query, and every parameter value — splitting on both `&` and `;` —
/// including the percent-decoded (with `+` as space) forms of the values.
fn collect_query_scrub_spans(
    message: &str,
    query: &str,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    collect_url_scrub_spans(message, &format!("?{query}"), None, spans, needles);
    collect_url_scrub_spans(message, query, None, spans, needles);
    for parameter in query.split(['&', ';']) {
        let Some((name, value)) = parameter.split_once('=') else {
            collect_valueless_query_segment(message, parameter, spans, needles);
            continue;
        };
        // Sensitive names are matched in raw and percent-decoded form so
        // `?to%6ben=` cannot disguise a `token` parameter.
        let sensitive = !value.is_empty()
            && (is_sensitive_query_parameter(name)
                || percent_decode_for_scrub(name)
                    .is_some_and(|decoded| is_sensitive_query_parameter(&decoded)));
        if sensitive || value.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS {
            collect_url_scrub_spans(message, value, None, spans, needles);
        }
        if let Some(decoded) = percent_decode_query_for_scrub(value)
            && !decoded.is_empty()
            && (sensitive || decoded.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS)
        {
            collect_url_scrub_spans(message, &decoded, None, spans, needles);
        }
    }
}

/// Collect scrub spans for one valueless query segment (`?a=1;sessionid`),
/// whose only content is the parameter name itself.
fn collect_valueless_query_segment(
    message: &str,
    parameter: &str,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    if parameter.chars().count() < MIN_SCRUBBED_URL_VALUE_CHARS {
        return;
    }
    collect_url_scrub_spans(message, parameter, None, spans, needles);
    if let Some(decoded) = percent_decode_query_for_scrub(parameter)
        && !decoded.is_empty()
        && decoded.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS
    {
        collect_url_scrub_spans(message, &decoded, None, spans, needles);
    }
}

/// Collect scrub spans for one non-root URL path so an echoed path segment
/// cannot survive outside the replaced URL text — in its raw percent-encoded
/// form and in its percent-decoded form (`/private%20documents` scrubs both
/// `private%20documents` and `private documents`).
fn collect_path_scrub_spans(
    message: &str,
    url: &Url,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    if url.path() == "/" || url.cannot_be_a_base() {
        return;
    }
    for segment in url.path().split('/') {
        if segment.is_empty() {
            continue;
        }
        if segment.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS {
            collect_url_scrub_spans(message, segment, None, spans, needles);
        }
        if let Some(decoded) = percent_decode_for_scrub(segment)
            && decoded != segment
            && decoded.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS
        {
            collect_url_scrub_spans(message, &decoded, None, spans, needles);
        }
    }
}

/// Collect scrub spans for one URL fragment, in raw and percent-decoded form
/// (`#private%20documents` scrubs both `private%20documents` and
/// `private documents`).
fn collect_fragment_scrub_spans(
    message: &str,
    url: &Url,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
        collect_url_scrub_spans(message, &format!("#{fragment}"), None, spans, needles);
        collect_url_scrub_spans(message, fragment, None, spans, needles);
        if let Some(decoded) = percent_decode_for_scrub(fragment)
            && decoded != fragment
            && decoded.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS
        {
            collect_url_scrub_spans(message, &decoded, None, spans, needles);
        }
    }
}

/// Collect scrub spans for embedded userinfo: the `user:password@` authority
/// form plus the raw and percent-decoded username and password.
fn collect_userinfo_scrub_spans(
    message: &str,
    url: &Url,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    if url.username().is_empty() && url.password().is_none() {
        return;
    }
    let authority = match url.password() {
        Some(password) => format!("{}:{password}@", url.username()),
        None => format!("{}@", url.username()),
    };
    collect_url_scrub_spans(message, &authority, None, spans, needles);
    if let Some(password) = url.password().filter(|value| !value.is_empty()) {
        collect_url_scrub_spans(message, password, None, spans, needles);
        if let Some(decoded) = percent_decode_for_scrub(password)
            && !decoded.is_empty()
        {
            collect_url_scrub_spans(message, &decoded, None, spans, needles);
        }
    }
    if url.username().chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS {
        collect_url_scrub_spans(message, url.username(), None, spans, needles);
    }
    if let Some(decoded) = percent_decode_for_scrub(url.username())
        && decoded.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS
    {
        collect_url_scrub_spans(message, &decoded, None, spans, needles);
    }
}

/// Scrub a raw URL (credentials, path, query, and fragment) from a diagnostic
/// string and pass the result through [`Redactor`].
///
/// Only `http`/`https`/`ws`/`wss` origins survive; every other scheme is
/// replaced wholesale. Embedded userinfo, query parameter values, path
/// segments, and fragments are each scrubbed individually — including their
/// percent-decoded forms — so a credential repeated outside the exact URL
/// string cannot survive either. Query-parameter names count as sensitive
/// in raw and percent-decoded form, so `?to%6ben=` scrubs like `?token=`,
/// queries split on both `&` and `;`, and valueless query segments are
/// scrubbed like values.
///
/// Every scrub target is matched against the original message once and the
/// overlapping or adjacent spans merge into maximal intervals before a single
/// `[REDACTED]` placeholder is emitted per interval, so adversarial query
/// values that are substrings of the placeholder itself (`?a=RED&b=ACT`)
/// cannot re-expand previously emitted placeholders. Distinct needles are
/// deduplicated (capped at [`MAX_URL_SCRUB_NEEDLES`]), so `K` query parameters
/// echoing the same value cost one bounded scan and the work stays linear in
/// the message length. If the cap is exceeded the entire diagnostic is
/// replaced with [`REDACTED_URL_PLACEHOLDER`]: a dropped target could survive
/// in a later query value, path segment, fragment, or userinfo echo.
pub(crate) fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    if raw_url.is_empty() {
        return Redactor::redact_text(message, None);
    }
    let mut spans: Vec<UrlScrubSpan<'_>> = Vec::new();
    let mut needles = UrlScrubNeedles::default();
    let trimmed = raw_url.trim();
    let parsed = Url::parse(trimmed).ok();
    let replacement = parsed.as_ref().map_or_else(
        || REDACTED_URL_PLACEHOLDER.to_owned(),
        |url| {
            if url.cannot_be_a_base() || !is_diagnostic_origin_scheme(url.scheme()) {
                return REDACTED_URL_PLACEHOLDER.to_owned();
            }
            match url.host_str() {
                Some(host) => match url.port() {
                    Some(port) => format!("{}://{host}:{port}", url.scheme()),
                    None => format!("{}://{host}", url.scheme()),
                },
                None => REDACTED_URL_PLACEHOLDER.to_owned(),
            }
        },
    );
    collect_url_scrub_spans(
        message,
        raw_url,
        Some(&replacement),
        &mut spans,
        &mut needles,
    );
    if trimmed != raw_url {
        collect_url_scrub_spans(
            message,
            trimmed,
            Some(&replacement),
            &mut spans,
            &mut needles,
        );
    }
    if let Some(url) = parsed.as_ref() {
        if url.as_str() != raw_url {
            collect_url_scrub_spans(
                message,
                url.as_str(),
                Some(&replacement),
                &mut spans,
                &mut needles,
            );
        }
        if let Some(query) = url.query().filter(|value| !value.is_empty()) {
            collect_query_scrub_spans(message, query, &mut spans, &mut needles);
        }
        collect_fragment_scrub_spans(message, url, &mut spans, &mut needles);
        collect_path_scrub_spans(message, url, &mut spans, &mut needles);
        collect_userinfo_scrub_spans(message, url, &mut spans, &mut needles);
    }
    if needles.capped {
        // A scrub target was dropped after the cap was reached, so no part of
        // the diagnostic — including untouched prose — can be proven free of
        // the unscanned query, path, fragment, or userinfo value.
        return REDACTED_URL_PLACEHOLDER.to_owned();
    }
    let sanitized = render_url_scrubbed_message(message, &spans);
    Redactor::redact_text(&sanitized, None)
}

/// Sanitize the message carried by a URL-resolution [`HermesError`].
pub(crate) fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Serialization(message) => {
            HermesError::Serialization(sanitize_url_message(&message, raw_url))
        }
        HermesError::Storage(message) => {
            HermesError::Storage(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        HermesError::NotFound(message) => {
            HermesError::NotFound(sanitize_url_message(&message, raw_url))
        }
        HermesError::Conflict(message) => {
            HermesError::Conflict(sanitize_url_message(&message, raw_url))
        }
        HermesError::Cancelled(message) => {
            HermesError::Cancelled(sanitize_url_message(&message, raw_url))
        }
        HermesError::Timeout(message) => {
            HermesError::Timeout(sanitize_url_message(&message, raw_url))
        }
        HermesError::Io(error) => HermesError::Io(std::io::Error::new(
            error.kind(),
            sanitize_url_message(&error.to_string(), raw_url),
        )),
    }
}

/// Redact credential shapes and strip URL userinfo, query strings, and
/// fragments from model-visible display text without truncating it.
pub(crate) fn redact_display_text(input: &str) -> String {
    let stripped = crate::session::strip_url_sensitive_parts(input);
    Redactor::redact_text(&stripped, None)
}

/// A URL whose literal authority and every resolved address passed SSRF checks.
///
/// The fields are private and the type is deliberately not deserializable:
/// values exist only as the output of [`BrowserUrlPolicy::resolve_and_validate_url`]
/// or the CDP resolver, so scheme, credential, and SSRF invariants cannot be
/// bypassed through direct construction or untrusted deserialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValidatedBrowserUrl {
    /// Canonical parsed URL.
    #[serde(with = "url_string")]
    url: Url,
    /// Resolved socket addresses to which an outbound client should be pinned.
    addresses: Vec<SocketAddr>,
}

mod url_string {
    use serde::Serializer;
    use url::Url;

    pub fn serialize<S>(url: &Url, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(url.as_str())
    }
}

impl ValidatedBrowserUrl {
    /// Bind pre-validated URL parts, re-checking the structural invariants that
    /// every validated browser URL must satisfy.
    ///
    /// Only `http`/`https` URLs (with a host and at least one resolved address)
    /// and exactly `about:blank` (with none) are accepted, and userinfo
    /// credentials or control characters are rejected fail-closed. The
    /// constructor is deliberately crate-private: callers must first apply
    /// their policy-specific SSRF and domain checks to `url` and `addresses`.
    pub(crate) fn from_parts(url: Url, addresses: Vec<SocketAddr>) -> HermesResult<Self> {
        let scheme = url.scheme();
        if scheme != "about" && !matches!(scheme, "http" | "https") {
            return Err(HermesError::Security(format!(
                "validated browser URL scheme '{scheme}' is not http or https"
            )));
        }
        if scheme == "about" && url.as_str() != "about:blank" {
            return Err(HermesError::Security(
                "validated browser about URLs are limited to about:blank".to_owned(),
            ));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(HermesError::Security(
                "validated browser URLs must not embed userinfo credentials".to_owned(),
            ));
        }
        if url.as_str().chars().any(char::is_control) {
            return Err(HermesError::Security(
                "validated browser URLs must not contain control characters".to_owned(),
            ));
        }
        if scheme == "about" {
            if !addresses.is_empty() {
                return Err(HermesError::Security(
                    "about:blank must not carry resolved addresses".to_owned(),
                ));
            }
        } else {
            if url.host().is_none() {
                return Err(HermesError::Security(
                    "validated browser URLs must name a destination host".to_owned(),
                ));
            }
            if addresses.is_empty() {
                return Err(HermesError::Security(
                    "validated browser URLs must resolve to at least one address".to_owned(),
                ));
            }
        }
        Ok(Self { url, addresses })
    }

    /// Return the canonical parsed URL.
    #[must_use]
    pub const fn url(&self) -> &Url {
        &self.url
    }

    /// Return the resolved socket addresses used to pin outbound connections.
    #[must_use]
    pub fn addresses(&self) -> &[SocketAddr] {
        &self.addresses
    }

    /// Return the canonical URL as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }
}

/// Navigation policy layered on top of [`SsrfPolicy`].
///
/// Only `http` and `https` destinations are network navigable. `about:blank` is
/// accepted as a local empty document without DNS resolution. Every other
/// scheme, including `file`, `javascript`, `data`, `chrome`, and all other
/// `about` pages, is refused. Domain deny rules take precedence over allow
/// rules, and entries match either the exact host or one of its subdomains.
#[derive(Debug, Clone)]
pub struct BrowserUrlPolicy {
    ssrf: SsrfPolicy,
    allow_private: bool,
    allowed_domains: BTreeSet<String>,
    denied_domains: BTreeSet<String>,
}

impl Default for BrowserUrlPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl BrowserUrlPolicy {
    /// Construct a policy which permits public HTTP(S) destinations only.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ssrf: SsrfPolicy,
            allow_private: false,
            allowed_domains: BTreeSet::new(),
            denied_domains: BTreeSet::new(),
        }
    }

    /// Construct a policy which also permits explicitly trusted private targets.
    ///
    /// This is intended for deterministic loopback tests and administrator-
    /// configured internal browsers. Scheme, credential, and domain rules still
    /// apply.
    #[must_use]
    pub const fn new_allow_private() -> Self {
        Self {
            ssrf: SsrfPolicy,
            allow_private: true,
            allowed_domains: BTreeSet::new(),
            denied_domains: BTreeSet::new(),
        }
    }

    /// Whether private and loopback navigation is explicitly enabled.
    #[must_use]
    pub const fn allow_private(&self) -> bool {
        self.allow_private
    }

    /// Return the underlying Hermes SSRF policy.
    #[must_use]
    pub const fn ssrf_policy(&self) -> &SsrfPolicy {
        &self.ssrf
    }

    /// Restrict navigation to the supplied hostnames and their subdomains.
    pub fn with_domain_allowlist<I, S>(mut self, domains: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.allowed_domains = normalize_domain_rules(domains)?;
        Ok(self)
    }

    /// Deny navigation to the supplied hostnames and their subdomains.
    pub fn with_domain_denylist<I, S>(mut self, domains: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.denied_domains = normalize_domain_rules(domains)?;
        Ok(self)
    }

    /// Validate scheme, credentials, domain rules, and the literal host.
    ///
    /// Use [`BrowserUrlPolicy::resolve_and_validate_url`] before performing a
    /// request so DNS results are checked as well.
    pub fn validate_url(&self, raw: &str) -> HermesResult<Url> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("about:blank") {
            return Url::parse("about:blank").map_err(|error| {
                HermesError::Protocol(format!("cannot parse built-in about:blank URL: {error}"))
            });
        }
        let parsed = SsrfPolicy::validate_url(trimmed, self.allow_private)
            .map_err(|error| sanitize_url_error(error, trimmed))?;
        self.validate_domain(&parsed)?;
        Ok(parsed)
    }

    /// Resolve and validate a navigation target on a blocking DNS worker.
    ///
    /// The returned addresses include the URL port and must be used to pin the
    /// subsequent connection. `about:blank` returns no addresses because it is
    /// interpreted by the browser rather than fetched over a network.
    pub async fn resolve_and_validate_url(&self, raw: &str) -> HermesResult<ValidatedBrowserUrl> {
        let parsed = self.validate_url(raw)?;
        if parsed.scheme() == "about" {
            return ValidatedBrowserUrl::from_parts(parsed, Vec::new());
        }
        let raw_owned = parsed.as_str().to_owned();
        let allow_private = self.allow_private;
        let (url, addresses) = run_bounded_dns_lookup("browser", move || {
            SsrfPolicy::resolve_and_validate_url(&raw_owned, allow_private)
                .map_err(|error| sanitize_url_error(error, &raw_owned))
        })
        .await?;
        ValidatedBrowserUrl::from_parts(url, addresses)
    }

    fn validate_domain(&self, url: &Url) -> HermesResult<()> {
        let Some(host) = url.host() else {
            return Err(HermesError::Security(
                "browser URL has no destination host".to_owned(),
            ));
        };
        let host = match host {
            Host::Domain(domain) => domain.trim_end_matches('.').to_ascii_lowercase(),
            Host::Ipv4(address) => address.to_string(),
            Host::Ipv6(address) => address.to_string(),
        };
        if self
            .denied_domains
            .iter()
            .any(|rule| host_matches_rule(&host, rule))
        {
            return Err(HermesError::Security(format!(
                "browser destination host '{host}' is denied by domain policy"
            )));
        }
        if !self.allowed_domains.is_empty()
            && !self
                .allowed_domains
                .iter()
                .any(|rule| host_matches_rule(&host, rule))
        {
            return Err(HermesError::Security(format!(
                "browser destination host '{host}' is not in the domain allowlist"
            )));
        }
        Ok(())
    }
}

/// Redacts credentials from DOM, console, screenshot annotations, and previews.
///
/// Both configured [`SecretScope`] values and the credential shapes recognized
/// by [`Redactor`] are applied before content is returned to a model or UI.
#[derive(Debug, Clone, Default)]
pub struct VaultPreviewRedactor {
    secrets: Option<Arc<SecretScope>>,
}

impl VaultPreviewRedactor {
    /// Construct a redactor using built-in credential-shape rules only.
    #[must_use]
    pub const fn new() -> Self {
        Self { secrets: None }
    }

    /// Construct a redactor which also substitutes values from `secrets`.
    #[must_use]
    pub const fn with_secrets(secrets: Arc<SecretScope>) -> Self {
        Self {
            secrets: Some(secrets),
        }
    }

    /// Redact a model-visible preview using the configured scope.
    ///
    /// When a scope is configured, its secret values (with their encoded
    /// variants and, when the scope permits it, the process-environment
    /// fallback values) are substituted through the same single-pass
    /// overlap-safe span merger as [`Self::redact_with_scope`], so partially
    /// overlapping secrets — one value covering the tail of another — can
    /// never leak an uncovered remainder. The generic credential-shape
    /// [`Redactor`] pass runs afterwards exactly as before.
    #[must_use]
    pub fn redact(&self, input: &str) -> String {
        let Some(scope) = self.secrets.as_deref() else {
            return Redactor::redact_text(input, None);
        };
        let values = collect_scope_secret_values(scope, |key| std::env::var(key).ok());
        let merged_spans = redact_overlapping_secret_values(input, &values);
        Redactor::redact_text(&merged_spans, Some(scope))
    }

    /// Redact a DOM snapshot.
    #[must_use]
    pub fn redact_dom_snapshot(&self, input: &str) -> String {
        self.redact(input)
    }

    /// Redact one browser console message.
    #[must_use]
    pub fn redact_console_log(&self, input: &str) -> String {
        self.redact(input)
    }

    /// Redact with both the configured scope and an invocation-specific scope.
    ///
    /// All secret values from both scopes are substituted in one single-pass
    /// overlap-safe redaction: every match span of every value is collected,
    /// overlapping and adjacent spans are merged into maximal covered
    /// intervals, and each merged interval is replaced with one
    /// `[REDACTED]` placeholder before the generic pattern [`Redactor`]
    /// runs. Sequential per-value `replace` passes would let partially
    /// overlapping secrets — one value covering the tail of another — leak
    /// the uncovered remainder, which the single-pass merger makes
    /// impossible.
    ///
    /// The collected spans cover the complete secret surface of both scopes
    /// before they are collapsed into the merged lookup scope: every stored
    /// value from either scope — including a persistent value shadowed by a
    /// `<KEY>_FILE` mount, because [`SecretScope::redaction_values`] returns
    /// both — plus their percent-encoded and base64-encoded variants. When
    /// either scope permits the process-environment fallback, the current
    /// values of the well-known environment secret keys and their variants
    /// are included as well, so overlapping fallback secrets and encoded
    /// variants are also covered completely in the one merged pass.
    #[must_use]
    pub fn redact_with_scope(&self, input: &str, scope: &SecretScope) -> String {
        self.redact_with_scope_and_env(input, scope, |key| std::env::var(key).ok())
    }

    /// Overlap-safe scope redaction with an injectable process-environment
    /// lookup, so the fallback-key path stays deterministically testable.
    fn redact_with_scope_and_env<F>(&self, input: &str, scope: &SecretScope, env: F) -> String
    where
        F: Fn(&str) -> Option<String>,
    {
        let Some(configured) = self.secrets.as_deref() else {
            let values = collect_scope_secret_values(scope, &env);
            let merged_spans = redact_overlapping_secret_values(input, &values);
            return Redactor::redact_text(&merged_spans, Some(scope));
        };
        // The base is whichever scope keeps the process-environment fallback
        // active (fallback keys consult the same process environment for both
        // scopes); the other scope's effective values are merged into it for
        // the final [`Redactor`] pass. The overlap-safe value collection below
        // deliberately reads both original scopes instead, so a persistent
        // value shadowed by a `<KEY>_FILE` mount in either scope still
        // participates and cannot leak an uncovered prefix.
        let (mut merged, other) = if scope.allows_process_env_fallback() {
            (scope.clone(), configured)
        } else {
            (configured.clone(), scope)
        };
        for key in other.keys() {
            if let Some(value) = other.get(&key) {
                retain_merged_secret(&mut merged, &key, value.as_str());
            }
        }
        let values = collect_secret_values_from_scopes(&[configured, scope], &env);
        let merged_spans = redact_overlapping_secret_values(input, &values);
        Redactor::redact_text(&merged_spans, Some(&merged))
    }

    /// Recursively redact every string in a JSON value.
    #[must_use]
    pub fn redact_json(&self, value: &Value) -> Value {
        redact_json_value(value, &|text| self.redact(text), false)
    }

    /// Recursively redact JSON with an additional invocation-specific scope.
    #[must_use]
    pub fn redact_json_with_scope(&self, value: &Value, scope: &SecretScope) -> Value {
        redact_json_value(value, &|text| self.redact_with_scope(text, scope), false)
    }

    /// Recursively redact JSON with an additional invocation-specific scope,
    /// exempting only a trusted top-level `image_base64` string when it is a
    /// strictly valid base64 PNG payload.
    ///
    /// Intended solely for tool outputs that directly embed a captured
    /// screenshot (`screenshot` and `annotate_preview`), never for untrusted
    /// page data such as `evaluate` or `navigate`.
    #[must_use]
    pub fn redact_json_with_scope_exempt_image(&self, value: &Value, scope: &SecretScope) -> Value {
        redact_json_value(value, &|text| self.redact_with_scope(text, scope), true)
    }
}

fn redact_json_value<F>(value: &Value, redact: &F, allow_top_level_image_base64: bool) -> Value
where
    F: Fn(&str) -> String,
{
    match value {
        Value::String(text) => Value::String(redact(text)),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_json_value(item, redact, false))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| {
                    let redacted_key = redact(key);
                    let redacted_value = if allow_top_level_image_base64
                        && is_screenshot_field(key)
                        && item.as_str().is_some_and(is_valid_base64_png)
                    {
                        item.clone()
                    } else {
                        redact_json_value(item, redact, false)
                    };
                    (redacted_key, redacted_value)
                })
                .collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
}

/// Retain one non-base scope secret in the merged substitution scope.
///
/// A key whose base-scope value differs keeps that base value and stores the
/// other scope's value under a synthetic key, so both are redacted.
/// Insertion cannot fail: keys come from `SecretScope::keys` and values from
/// `SecretScope::get`, which already satisfy `SecretScope::set` validation.
fn retain_merged_secret(merged: &mut SecretScope, key: &str, value: &str) {
    if merged.get(key).is_none() {
        merged.set(key, value).ok();
        return;
    }
    let mut index = 0_usize;
    loop {
        let synthetic = format!("__hermes_merged_secret_{index}");
        match merged.get(&synthetic) {
            None => {
                merged.set(&synthetic, value).ok();
                return;
            }
            Some(existing) if existing.as_str() == value => return,
            Some(_) => index = index.saturating_add(1),
        }
    }
}

/// Redaction placeholder shared by the overlap-safe value substitution.
const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

/// Minimum byte length a scope value must reach to be span-redacted, matching
/// the threshold `SecretScope` applies to its own substitutions.
const MIN_SPAN_REDACTED_SECRET_BYTES: usize = 6;

/// Process-environment keys whose values [`SecretScope::redact`] treats as
/// secrets whenever the process-environment fallback is active.
///
/// This list must mirror `hermes-core`'s private `KNOWN_ENV_SECRET_KEYS`
/// exactly (same keys, same filter: non-empty values of at least
/// [`MIN_SPAN_REDACTED_SECRET_BYTES`] bytes, each with its encoded variants)
/// so the overlap-safe single-pass merger covers exactly the fallback values
/// `SecretScope::redact` would substitute. The regression tests cross-check
/// every entry against [`hermes_core::is_known_env_secret_key`].
const PROCESS_ENV_FALLBACK_SECRET_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "NOUS_API_KEY",
    "LOCAL_API_KEY",
    "COMPATIBLE_API_KEY",
    "HINDSIGHT_LLM_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "GROQ_API_KEY",
    "FIREWORKS_API_KEY",
    "DEEPINFRA_API_KEY",
    "TOGETHER_API_KEY",
    "HF_TOKEN",
    "DASHSCOPE_API_KEY",
    "MINIMAX_API_KEY",
    "ZAI_API_KEY",
    "OLLAMA_API_KEY",
    "LMSTUDIO_API_KEY",
    "HERMES_API_KEY",
    "HERMES_GATEWAY_BEARER_TOKEN",
    "HERMES_WEBHOOK_SECRET",
    "HERMES_GATEWAY_WEBHOOK_SECRET",
    "HERMES_PAIRING_SECRET",
    "TAVILY_API_KEY",
    "BRAVE_API_KEY",
    "ELEVENLABS_API_KEY",
    "FAL_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "MODAL_BEARER_TOKEN",
    "DAYTONA_API_KEY",
    "VERCEL_TOKEN",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_APP_SECRET",
    "WHATSAPP_VERIFY_TOKEN",
    "MSGRAPH_ACCESS_TOKEN",
    "MSGRAPH_CLIENT_STATE",
    "MATRIX_WEBHOOK_TOKEN",
    "MATTERMOST_WEBHOOK_TOKEN",
    "SIGNAL_WEBHOOK_TOKEN",
    "GOOGLE_CHAT_WEBHOOK_TOKEN",
    "LINE_CHANNEL_SECRET",
    "BLUEBUBBLES_WEBHOOK_TOKEN",
    "NTFY_WEBHOOK_TOKEN",
    "DINGTALK_WEBHOOK_TOKEN",
    "FEISHU_WEBHOOK_TOKEN",
    "WECOM_WEBHOOK_TOKEN",
    "WEIXIN_WEBHOOK_TOKEN",
    "QQ_WEBHOOK_TOKEN",
    "SMS_WEBHOOK_TOKEN",
    "EMAIL_WEBHOOK_TOKEN",
    "IRC_WEBHOOK_TOKEN",
    "SIMPLEX_WEBHOOK_TOKEN",
    "HOME_ASSISTANT_WEBHOOK_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "HERMES_MCP_TOKEN",
    "TELEGRAM_ALLOWED_USERS",
    "TELEGRAM_ALLOWED_CHATS",
];

/// Return a secret value together with the encoded variants
/// [`SecretScope::redact`] substitutes for it: percent-encoded forms with
/// uppercase and lowercase hex escapes and the padded and unpadded standard
/// and URL-safe base64 encodings.
///
/// This mirrors `hermes-core`'s private `secret_redaction_variants` so the
/// overlap-safe span collection covers encoded variants exactly as the
/// scope's own sequential substitution does.
fn secret_redaction_variants(secret: &str) -> Vec<String> {
    use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD};

    if secret.is_empty() {
        return Vec::new();
    }
    let mut variants = Vec::with_capacity(7);
    variants.push(secret.to_owned());
    variants.push(percent_encode_secret(secret, true));
    variants.push(percent_encode_secret(secret, false));
    variants.extend([
        STANDARD.encode(secret),
        STANDARD_NO_PAD.encode(secret),
        URL_SAFE.encode(secret),
        URL_SAFE_NO_PAD.encode(secret),
    ]);
    variants
}

/// Percent-encode `value` for secret-variant matching, keeping unreserved
/// characters (`ALPHA`/`DIGIT`/`-`/`_`/`.`/`~`) as-is and escaping every
/// other byte as `%XX` with uppercase or lowercase hex digits.
fn percent_encode_secret(value: &str, uppercase: bool) -> String {
    const UPPER_HEX: &[u8; 16] = b"0123456789ABCDEF";
    const LOWER_HEX: &[u8; 16] = b"0123456789abcdef";
    let hex = if uppercase { UPPER_HEX } else { LOWER_HEX };
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(hex[usize::from(byte >> 4)]));
            encoded.push(char::from(hex[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

/// Append one secret value and its encoded variants to the overlap-safe
/// substitution surface, skipping values shorter than the scope redaction
/// threshold and variants already present.
fn push_span_secret_value(values: &mut Vec<String>, value: &str) {
    if value.len() < MIN_SPAN_REDACTED_SECRET_BYTES {
        return;
    }
    for variant in secret_redaction_variants(value) {
        if !values.iter().any(|existing| existing == &variant) {
            values.push(variant);
        }
    }
}

/// Collect every distinct secret value that [`SecretScope::redact`] would
/// substitute across `scopes`, so the overlap-safe single-pass merger covers
/// the exact same secret surface.
///
/// Stored values — including persistent values shadowed by a `<KEY>_FILE`
/// mount, via [`SecretScope::redaction_values`] — and their percent-encoded
/// and base64-encoded variants are always included. When any scope permits
/// the process-environment fallback, the current values of
/// [`PROCESS_ENV_FALLBACK_SECRET_KEYS`] (consulted through `env`) are
/// included with their variants as well, so an invocation secret overlapping
/// a process-env fallback secret — or overlapping encoded variants — is
/// covered completely by one merged interval pass with zero leaked remainder.
fn collect_secret_values_from_scopes<F>(scopes: &[&SecretScope], env: F) -> Vec<String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut values: Vec<String> = Vec::new();
    let mut fallback_process_env = false;
    for scope in scopes {
        for value in scope.redaction_values() {
            push_span_secret_value(&mut values, value.as_str());
        }
        fallback_process_env |= scope.allows_process_env_fallback();
    }
    if fallback_process_env {
        for key in PROCESS_ENV_FALLBACK_SECRET_KEYS {
            if let Some(value) = env(key) {
                push_span_secret_value(&mut values, value.as_str());
            }
        }
    }
    values
}

/// Collect the secret surface of one scope.
fn collect_scope_secret_values<F>(scope: &SecretScope, env: F) -> Vec<String>
where
    F: Fn(&str) -> Option<String>,
{
    collect_secret_values_from_scopes(&[scope], env)
}

/// Replace the union of all occurrences of `values` in `input` with one
/// placeholder per maximally covered interval.
///
/// Matches are collected per value with the value's overlapping and adjacent
/// occurrences coalesced into maximal match clusters during the scan itself —
/// including every self-overlapping occurrence — so a value that matches at
/// nearly every byte offset contributes one bounded interval per cluster
/// instead of one span per offset. The clusters of all values are then merged
/// left to right, so secrets that partially overlap, or a secret overlapping
/// its own repeated tail — where sequential per-value `replace` passes would
/// replace one value first and leak the uncovered remainder of another — are
/// covered completely with zero leaked fragments. Empty values never match
/// anything and are skipped before scanning.
fn redact_overlapping_secret_values(input: &str, values: &[String]) -> String {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    for value in values {
        if value.is_empty() {
            continue;
        }
        // Match cluster currently being coalesced for this value: every
        // overlapping or adjacent occurrence extends it instead of pushing a
        // separate span, bounding the collected spans by the number of
        // separated match clusters rather than by the number of byte offsets.
        let mut cluster: Option<(usize, usize)> = None;
        let mut cursor = 0_usize;
        while let Some(found) = input
            .get(cursor..)
            .and_then(|rest| rest.find(value.as_str()))
        {
            let start = cursor + found;
            let Some(end) = start.checked_add(value.len()) else {
                break;
            };
            match cluster {
                Some((cluster_start, cluster_end)) if start <= cluster_end => {
                    cluster = Some((cluster_start, cluster_end.max(end)));
                }
                _ => {
                    if let Some(span) = cluster.take() {
                        spans.push(span);
                    }
                    cluster = Some((start, end));
                }
            }
            // Advance one character past the match start so a value that
            // overlaps itself contributes every overlapping span; every
            // match start is a UTF-8 boundary, and advancing by the length
            // of the character there keeps the cursor on one too.
            let advance = input[start..].chars().next().map_or(1, char::len_utf8);
            cursor = start.saturating_add(advance);
        }
        if let Some(span) = cluster.take() {
            spans.push(span);
        }
    }
    if spans.is_empty() {
        return input.to_owned();
    }
    spans.sort_unstable();
    let mut rendered = String::with_capacity(input.len());
    let mut cursor = 0_usize;
    let mut pending: Option<(usize, usize)> = None;
    for &(start, end) in &spans {
        match pending {
            Some((pending_start, pending_end)) if start <= pending_end => {
                pending = Some((pending_start, pending_end.max(end)));
            }
            _ => {
                if let Some((pending_start, pending_end)) = pending.take() {
                    if let Some(kept) = input.get(cursor..pending_start) {
                        rendered.push_str(kept);
                    }
                    rendered.push_str(REDACTED_PLACEHOLDER);
                    cursor = pending_end;
                }
                pending = Some((start, end));
            }
        }
    }
    if let Some((pending_start, pending_end)) = pending.take() {
        if let Some(kept) = input.get(cursor..pending_start) {
            rendered.push_str(kept);
        }
        rendered.push_str(REDACTED_PLACEHOLDER);
        cursor = pending_end;
    }
    if let Some(tail) = input.get(cursor..) {
        rendered.push_str(tail);
    }
    rendered
}

const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNG_IHDR_LENGTH_AND_TYPE: &[u8; 8] = b"\x00\x00\x00\x0dIHDR";
/// PNG chunk types permitted in an exempted screenshot payload.
///
/// Only critical rendering chunks (`IHDR`, `PLTE`, `IDAT`, `IEND`) and safe,
/// non-text ancillary rendering chunks are accepted. Text and metadata
/// ancillary chunks (`tEXt`, `zTXt`, `iTXt`, `eXIf`, and every other type)
/// are rejected so secrets cannot be stuffed into a forged PNG.
const PNG_ALLOWED_CHUNK_TYPES: [&[u8; 4]; 11] = [
    b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"pHYs", b"bKGD",
    b"sBIT",
];
/// PNG chunk types permitted at most once per image. `IDAT` is deliberately
/// absent: image data is legitimately split across multiple `IDAT` chunks.
const PNG_SINGLETON_CHUNK_TYPES: [&[u8; 4]; 9] = [
    b"IHDR", b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"pHYs", b"bKGD", b"sBIT",
];
/// Maximum base64 length accepted for an exempted `image_base64` value.
const MAX_EXEMPT_IMAGE_BASE64_BYTES: usize = 4 * 1024 * 1024;

fn is_screenshot_field(key: &str) -> bool {
    key == "image_base64"
}

/// Return `true` only when the entire value is strictly valid standard base64
/// that decodes to pure PNG image bytes: either exactly the 8-byte PNG
/// signature (`"iVBORw0KGgo="`) or one complete, well-formed PNG ending at its
/// `IEND` chunk with no trailing bytes. Prefix matches never qualify, so
/// appended text, secrets, or any other non-image payload is rejected and the
/// value falls back to normal redaction.
fn is_valid_base64_png(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() < 12
        || bytes.len() > MAX_EXEMPT_IMAGE_BASE64_BYTES
        || !bytes.len().is_multiple_of(4)
        || !bytes.starts_with(b"iVBORw0KGgo")
    {
        return false;
    }
    let body_end = if bytes.ends_with(b"==") {
        bytes.len() - 2
    } else if bytes.last() == Some(&b'=') {
        bytes.len() - 1
    } else {
        bytes.len()
    };
    if body_end == 0
        || !bytes[..body_end]
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/'))
    {
        return false;
    }
    if bytes == b"iVBORw0KGgo=" {
        return true;
    }
    let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(bytes) else {
        return false;
    };
    is_complete_png(&decoded)
}

/// Standard IEEE CRC-32 (reflected `0xEDB8_8320` polynomial) over the
/// concatenation of `prefix` and `suffix`, as stored in PNG chunk trailers.
fn png_crc32(prefix: &[u8], suffix: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in prefix.iter().chain(suffix) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Enforce the exact PNG-specification payload bound for one permitted chunk
/// type. `IDAT` is unbounded (up to the overall file limits) and every other
/// permitted type is held to its specification size, so an oversized
/// ancillary chunk cannot smuggle arbitrary payload (secrets) past the
/// image exemption.
fn png_chunk_length_is_valid(chunk_type: &[u8], chunk_length: usize) -> bool {
    match chunk_type {
        b"IHDR" => chunk_length == 13,
        b"gAMA" => chunk_length == 4,
        b"sRGB" => chunk_length == 1,
        b"cHRM" => chunk_length == 32,
        b"pHYs" => chunk_length == 9,
        b"tRNS" => (1..=256).contains(&chunk_length),
        b"bKGD" => matches!(chunk_length, 1 | 2 | 6),
        b"sBIT" => (1..=4).contains(&chunk_length),
        b"PLTE" => (3..=768).contains(&chunk_length) && chunk_length.is_multiple_of(3),
        b"IEND" => chunk_length == 0,
        b"IDAT" => true,
        _ => false,
    }
}

/// Structural validation of a complete PNG image: the 8-byte signature, an
/// initial 13-byte `IHDR` chunk, only rendering-critical or safe non-text
/// ancillary chunk types, each permitted chunk at its exact PNG-specification
/// payload bound, each singleton chunk type at most once, at least one
/// `IDAT` chunk, a correct trailing CRC-32 over `chunk_type || chunk_data`
/// for every chunk, and an exact end at a zero-length `IEND` with no
/// trailing bytes.
fn is_complete_png(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || !bytes.starts_with(PNG_SIGNATURE) {
        return false;
    }
    let mut offset = 8_usize;
    let mut seen_ihdr = false;
    let mut seen_idat = false;
    let mut seen_iend = false;
    let mut seen_singletons = BTreeSet::new();
    while offset < bytes.len() {
        if seen_iend {
            return false;
        }
        let Some(header) = bytes.get(offset..offset.saturating_add(8)) else {
            return false;
        };
        let chunk_length =
            u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let chunk_type = &header[4..8];
        if !chunk_type.iter().all(u8::is_ascii_alphabetic) {
            return false;
        }
        if !seen_ihdr && (chunk_type != &PNG_IHDR_LENGTH_AND_TYPE[4..8] || chunk_length != 13) {
            return false;
        }
        seen_ihdr = true;
        if !PNG_ALLOWED_CHUNK_TYPES
            .iter()
            .any(|allowed| allowed.as_slice() == chunk_type)
        {
            return false;
        }
        let chunk_type_array: [u8; 4] = [header[4], header[5], header[6], header[7]];
        if PNG_SINGLETON_CHUNK_TYPES
            .iter()
            .any(|singleton| singleton.as_slice() == chunk_type)
            && !seen_singletons.insert(chunk_type_array)
        {
            return false;
        }
        if !png_chunk_length_is_valid(chunk_type, chunk_length) {
            return false;
        }
        let Some(data_end) = offset
            .checked_add(8)
            .and_then(|start| start.checked_add(chunk_length))
        else {
            return false;
        };
        let Some(chunk_end) = data_end.checked_add(4) else {
            return false;
        };
        if chunk_end > bytes.len() {
            return false;
        }
        let stored_crc: [u8; 4] = match bytes.get(data_end..chunk_end) {
            Some(crc) => match <[u8; 4]>::try_from(crc) {
                Ok(crc) => crc,
                Err(_) => return false,
            },
            None => return false,
        };
        let Some(chunk_data) = bytes.get(offset + 8..data_end) else {
            return false;
        };
        if png_crc32(chunk_type, chunk_data) != u32::from_be_bytes(stored_crc) {
            return false;
        }
        if chunk_type == b"IDAT" {
            seen_idat = true;
        }
        if chunk_type == b"IEND" {
            if chunk_length != 0 || chunk_end != bytes.len() || !seen_idat {
                return false;
            }
            seen_iend = true;
        }
        offset = chunk_end;
    }
    seen_ihdr && seen_idat && seen_iend
}

fn normalize_domain_rules<I, S>(domains: I) -> HermesResult<BTreeSet<String>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut normalized = BTreeSet::new();
    for raw in domains {
        if normalized.len() == MAX_DOMAIN_RULES {
            return Err(HermesError::Validation(format!(
                "browser domain policy accepts at most {MAX_DOMAIN_RULES} rules"
            )));
        }
        let candidate = raw.as_ref().trim().trim_end_matches('.');
        if candidate.is_empty()
            || candidate.len() > 253
            || candidate.contains(['/', '@', ':', '?', '#', '*'])
        {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': expected a hostname without scheme, port, path, or wildcard",
                raw.as_ref()
            )));
        }
        let parsed = Url::parse(&format!("http://{candidate}/")).map_err(|error| {
            HermesError::Validation(format!(
                "invalid browser domain rule '{}': {error}",
                raw.as_ref()
            ))
        })?;
        let Some(Host::Domain(domain)) = parsed.host() else {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': only DNS hostnames are supported",
                raw.as_ref()
            )));
        };
        if !domain.split('.').all(valid_domain_label) {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': malformed hostname label",
                raw.as_ref()
            )));
        }
        normalized.insert(domain.trim_end_matches('.').to_ascii_lowercase());
    }
    Ok(normalized)
}

fn valid_domain_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 63
        && !label.starts_with('-')
        && !label.ends_with('-')
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

fn host_matches_rule(host: &str, rule: &str) -> bool {
    host == rule
        || host
            .strip_suffix(rule)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn browser_policy_refuses_dangerous_schemes_and_local_targets() {
        let policy = BrowserUrlPolicy::new();
        for raw in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hello",
            "chrome://settings",
            "about:config",
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:8080/",
        ] {
            let error = policy.resolve_and_validate_url(raw).await.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{raw}: {error}");
        }
        let blank = policy
            .resolve_and_validate_url("about:blank")
            .await
            .unwrap();
        assert_eq!(blank.as_str(), "about:blank");
        assert_eq!(blank.addresses(), [] as [SocketAddr; 0]);
    }

    #[tokio::test]
    async fn browser_policy_pins_public_ip_and_checks_dns() {
        let policy = BrowserUrlPolicy::new();
        let checked = policy
            .resolve_and_validate_url("https://8.8.8.8/dns")
            .await
            .unwrap();
        assert_eq!(checked.as_str(), "https://8.8.8.8/dns");
        assert_eq!(checked.addresses()[0].port(), 443);
    }

    #[test]
    fn browser_domain_rules_are_scoped_and_deny_wins() {
        let policy = BrowserUrlPolicy::new_allow_private()
            .with_domain_allowlist(["example.com"])
            .unwrap()
            .with_domain_denylist(["private.example.com"])
            .unwrap();
        assert!(policy.validate_url("http://www.example.com:8080/").is_ok());
        assert!(
            policy
                .validate_url("http://example.com.evil.test/")
                .is_err()
        );
        assert!(policy.validate_url("http://private.example.com/").is_err());
        assert!(
            BrowserUrlPolicy::new()
                .with_domain_allowlist(["*.example.com"])
                .is_err()
        );
    }

    #[test]
    fn validated_browser_url_parts_enforce_structural_invariants_fail_closed() {
        let address: SocketAddr = "8.8.8.8:443".parse().unwrap();
        for (scheme, url) in [
            ("javascript", "javascript:alert(1)"),
            ("file", "file:///etc/passwd"),
            ("data", "data:text/html,hello"),
            ("chrome", "chrome://settings"),
            ("ftp", "ftp://example.test/"),
        ] {
            let error = ValidatedBrowserUrl::from_parts(Url::parse(url).unwrap(), vec![address])
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{scheme}: {error}"
            );
        }

        // Only exactly `about:blank` is accepted among `about` URLs.
        let error = ValidatedBrowserUrl::from_parts(Url::parse("about:config").unwrap(), vec![])
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let blank =
            ValidatedBrowserUrl::from_parts(Url::parse("about:blank").unwrap(), vec![]).unwrap();
        assert_eq!(blank.as_str(), "about:blank");
        assert_eq!(blank.addresses(), []);

        // http(s) URLs need a host and at least one resolved address.
        let error = ValidatedBrowserUrl::from_parts(
            Url::parse("https://example.test/").unwrap(),
            Vec::new(),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let checked = ValidatedBrowserUrl::from_parts(
            Url::parse("https://example.test/").unwrap(),
            vec![address],
        )
        .unwrap();
        assert_eq!(checked.url().as_str(), "https://example.test/");
        assert_eq!(checked.addresses(), &[address]);

        // Credentials are rejected even for otherwise valid http(s) targets.
        // (`Url` parsing always percent-encodes raw control characters, so the
        // control-character guard is unreachable through a parsed `Url` and is
        // retained in `from_parts` purely as fail-closed defense in depth.)
        for credential_url in [
            "https://user:secret@example.test/",
            "https://user@example.test/",
        ] {
            let error =
                ValidatedBrowserUrl::from_parts(Url::parse(credential_url).unwrap(), vec![address])
                    .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)) && error.to_string().contains("userinfo"),
                "{credential_url}: {error}"
            );
        }

        // Serialization remains available without exposing bypass construction.
        let value = serde_json::to_value(&checked).unwrap();
        assert_eq!(value["url"], "https://example.test/");
        assert_eq!(value["addresses"][0], "8.8.8.8:443");
    }

    #[test]
    fn vault_redactor_covers_shapes_scope_and_nested_json() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("VAULT_TOKEN", "vault-secret-42").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets));
        let input = serde_json::json!({
            "dom": "password=hunter2secret",
            "console": ["vault-secret-42", "token=abcdef123456"]
        });
        let output = redactor.redact_json(&input).to_string();
        assert!(!output.contains("hunter2secret"));
        assert!(!output.contains("vault-secret-42"));
        assert!(!output.contains("abcdef123456"));
        assert_eq!(output.matches("[REDACTED]").count(), 3);
    }

    #[test]
    fn vault_redactor_redacts_object_keys_and_skips_valid_base64_png() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("KEY_SECRET", "key-secret-value-99").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets));
        let valid_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
        let mut fake_png_secrets = SecretScope::in_memory();
        fake_png_secrets
            .set("FAKE_PNG", "sk-secret1234567890abcdef")
            .unwrap();
        // Register a substring that actually appears inside the PNG base64 to prove it is bypassed.
        fake_png_secrets.set("PNG_SUB", "AAAANSUhEUgAAAAE").unwrap();
        let non_ihdr_png = "iVBORw0KGgoAAAAAAAAAAAAA";
        let input = serde_json::json!({
            "key-secret-value-99": "ok",
            "password=topsecretkey": "value",
            "image_base64": valid_png,
            "data": valid_png,
            "screenshot": valid_png,
            "nested": {
                "image_base64": valid_png,
                "data": valid_png,
                "screenshot": valid_png,
            },
            "bad_data": "iVBORw0KGgo=not-base64 sk-secret1234567890abcdef",
            "bad_screenshot": "iVBORw0KGgo!",
            "plain_field": "AAAANSUhEUgAAAAE",
        });

        // Default `redact_json_with_scope` never exempts any field, even top-level `image_base64`.
        let strict = redactor.redact_json_with_scope(&input, &fake_png_secrets);
        assert!(
            strict["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(strict["data"].as_str().unwrap().contains("[REDACTED]"));
        assert!(
            strict["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            strict["nested"]["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        // `redact_json_with_scope_exempt_image` preserves only trusted top-level `image_base64`.
        let redacted = redactor.redact_json_with_scope_exempt_image(&input, &fake_png_secrets);
        let rendered = redacted.to_string();
        assert!(!rendered.contains("key-secret-value-99"), "{rendered}");
        assert!(!rendered.contains("topsecretkey"), "{rendered}");
        assert!(
            !rendered.contains("sk-secret1234567890abcdef"),
            "{rendered}"
        );
        assert_eq!(redacted["image_base64"], valid_png);
        assert!(redacted["data"].as_str().unwrap().contains("[REDACTED]"));
        assert!(
            redacted["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["image_base64"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["data"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert!(
            redacted["nested"]["screenshot"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert_eq!(redacted["plain_field"], "[REDACTED]");
        assert!(!redacted["bad_data"].as_str().unwrap().contains("sk-secret"));
        assert!(is_valid_base64_png("iVBORw0KGgo="));
        assert!(is_valid_base64_png(valid_png));
        assert!(!is_valid_base64_png(non_ihdr_png));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgo"));
        assert!(!is_valid_base64_png("iVBORw0KGgo=a"));
        assert!(!is_valid_base64_png("notapng12345"));
    }

    #[test]
    fn sanitize_url_error_strips_credentials_query_and_fragment() {
        let raw = "https://alice:top_secret_pw@10.0.0.1:8443/private/path?token=tok_leak_99#frag";
        let err = HermesError::Security(format!("refused target {raw} because private"));
        let rendered = sanitize_url_error(err, raw).to_string();
        assert!(rendered.contains("https://10.0.0.1:8443"), "{rendered}");
        assert!(!rendered.contains("alice"), "{rendered}");
        assert!(!rendered.contains("top_secret_pw"), "{rendered}");
        assert!(!rendered.contains("tok_leak_99"), "{rendered}");
        assert!(!rendered.contains("frag"), "{rendered}");
        assert!(!rendered.contains("private/path"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_scrubs_usernames_query_values_and_foreign_schemes() {
        let raw = "https://service-account:top_secret_pw@10.0.0.1:8443/private?token=tok_leak_99&x=1#frag";
        let message = format!("refused service-account at {raw} with token tok_leak_99 attached");
        let rendered = sanitize_url_message(&message, raw);
        assert!(rendered.contains("https://10.0.0.1:8443"), "{rendered}");
        assert!(!rendered.contains("service-account"), "{rendered}");
        assert!(!rendered.contains("top_secret_pw"), "{rendered}");
        assert!(!rendered.contains("tok_leak_99"), "{rendered}");
        assert!(!rendered.contains("private"), "{rendered}");

        for raw in [
            "ftp://service-account:top_secret_pw@files.example.test:21/export",
            "file:///etc/passwd",
            "gopher://internal.example.test:7070/x",
        ] {
            let message = format!("refused {raw} and again {raw}");
            let rendered = sanitize_url_message(&message, raw);
            assert!(rendered.contains("[REDACTED_URL]"), "{raw}: {rendered}");
            assert!(!rendered.contains("example.test"), "{raw}: {rendered}");
            assert!(!rendered.contains("service-account"), "{raw}: {rendered}");
            assert!(!rendered.contains("top_secret_pw"), "{raw}: {rendered}");
            assert!(!rendered.contains("passwd"), "{raw}: {rendered}");
        }

        // Bearer tokens and credential shapes are scrubbed by the redactor pass.
        let rendered = sanitize_url_message(
            "failed for Bearer abcdefghijklmnop and https://public.example.test/",
            "https://public.example.test/",
        );
        assert!(!rendered.contains("abcdefghijklmnop"), "{rendered}");
        assert!(
            rendered.contains("https://public.example.test"),
            "{rendered}"
        );
    }

    #[test]
    fn sanitize_url_message_scrubs_short_and_percent_decoded_values() {
        // Standalone usernames and query values shorter than the previous
        // threshold are scrubbed, including sensitive short values.
        let raw = "https://alice@example.test/?pin=1234";
        let message = "refused alice at https://alice@example.test/?pin=1234; dial 1234";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("alice"), "{rendered}");
        assert!(!rendered.contains("1234"), "{rendered}");
        assert!(rendered.contains("https://example.test"), "{rendered}");

        // Percent-encoded userinfo and query values are also scrubbed in
        // their percent-decoded form.
        let raw = "https://al%69ce:pw%40123@example.test/?token=tok%5Fleak_99";
        let message = "refused al%69ce with pw@123 and tok_leak_99 before quoting the URL";
        let rendered = sanitize_url_message(&format!("{message} {raw}"), raw);
        assert!(!rendered.contains("al%69ce"), "{rendered}");
        assert!(!rendered.contains("alice"), "{rendered}");
        assert!(!rendered.contains("pw@123"), "{rendered}");
        assert!(!rendered.contains("pw%40123"), "{rendered}");
        assert!(!rendered.contains("tok_leak_99"), "{rendered}");
        assert!(!rendered.contains("tok%5Fleak_99"), "{rendered}");
        assert!(rendered.contains("https://example.test"), "{rendered}");

        // Non-sensitive one- and two-character query values stay intact so
        // ordinary diagnostic prose is not corrupted.
        let raw = "https://public.example.test/?x=1&mode=go";
        let rendered = sanitize_url_message("kept {x=1} and {mode=go}", raw);
        assert!(rendered.contains("x=1"), "{rendered}");
        assert!(rendered.contains("mode=go"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_percent_decodes_sensitive_query_parameter_names() {
        // `?to%6ben=ab` names the sensitive `token` parameter once
        // percent-decoded, so even a value below the standalone scrub
        // threshold is removed everywhere in the message.
        let raw = "https://public.example.test/?to%6ben=ab";
        let message = "leak ab at https://public.example.test/?to%6ben=ab again";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("ab"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        // The same disguise with a longer value is scrubbed as well.
        let raw = "https://public.example.test/?to%6ben=abcd";
        let message = "leak abcd at https://public.example.test/?to%6ben=abcd again";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("abcd"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        // An ordinary percent-encoded name that decodes to a non-sensitive
        // parameter keeps its short value intact.
        let raw = "https://public.example.test/?mo%64e=go";
        let rendered = sanitize_url_message("kept {mode=go}", raw);
        assert!(rendered.contains("mode=go"), "{rendered}");
    }

    #[test]
    fn invalid_utf8_escapes_cannot_disable_decoded_scrubbing() {
        // A percent-encoded secret preceded by an invalid UTF-8 escape
        // decodes lossily instead of returning `None` and disabling decoded
        // scrubbing for the whole value.
        assert_eq!(
            percent_decode_for_scrub("%FF%73%6b-secret-value"),
            Some("\u{FFFD}sk-secret-value".to_owned())
        );
        assert_eq!(percent_decode_for_scrub("plain-text"), None);
        assert_eq!(percent_decode_for_scrub("%41%42"), Some("AB".to_owned()));

        // The lossily decoded form of a URL component is still scrubbed from
        // the surrounding diagnostic text: a single `%FF` in the password
        // cannot smuggle the decoded secret past the decoded-value pass.
        let raw = "https://user:pw%40123%FF@example.test/";
        let message = "echoed pw@123\u{FFFD} from https://user:pw%40123%FF@example.test/";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("pw@123"), "{rendered}");
        assert!(rendered.contains("https://example.test"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_query_values_cannot_expand_placeholders_exponentially() {
        // 40 query parameters whose values are substrings of "[REDACTED]":
        // sequential per-value `replace` passes rescanned and re-expanded every
        // previously inserted placeholder (O(2^k) memory). The single-pass
        // span merge matches against the original message only and emits one
        // placeholder per merged interval, so the output stays bounded.
        let mut raw = String::from("https://10.2.3.4:8443/?");
        for index in 0..40 {
            if index > 0 {
                raw.push('&');
            }
            let value = match index % 3 {
                0 => "RED",
                1 => "ACT",
                _ => "TED",
            };
            let _ = std::fmt::Write::write_fmt(&mut raw, format_args!("p{index}={value}"));
        }

        // The URL itself collapses to its origin, with nothing left over.
        let plain = sanitize_url_message(&format!("failed at {raw}"), &raw);
        assert_eq!(plain, "failed at https://10.2.3.4:8443");

        // Echoed values outside the URL render one placeholder each, and the
        // placeholder text is never rescanned, so the output shrinks.
        let message = format!("failed at {raw} with RED ACT TED RED ACT TED RED ACT TED");
        let rendered = sanitize_url_message(&message, &raw);
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert_eq!(rendered.matches("[REDACTED]").count(), 9, "{rendered}");
        assert!(rendered.len() < message.len(), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_repeated_query_values_stay_linear_and_exact() {
        // 200 query parameters all echoing the same value: the value needle is
        // deduplicated, so the scan runs once over the message and the spans
        // stay bounded by the message length instead of growing K^2.
        let mut raw = String::from("https://10.2.3.4:8443/?");
        for index in 0..200 {
            if index > 0 {
                raw.push('&');
            }
            let _ = std::fmt::Write::write_fmt(&mut raw, format_args!("p{index}=RED"));
        }
        let message = format!("failed at {raw} then RED RED RED");
        let rendered = sanitize_url_message(&message, &raw);
        assert_eq!(
            rendered, "failed at https://10.2.3.4:8443 then [REDACTED] [REDACTED] [REDACTED]",
            "{rendered}"
        );
    }

    #[test]
    fn sanitize_url_message_scrubs_percent_decoded_path_segments() {
        // The percent-decoded form of a non-root path segment is scrubbed too,
        // so an echoed decoded segment cannot survive outside the URL text.
        let raw = "https://10.2.3.4:8443/private%20documents";
        let message = format!("blocked {raw} because private documents are private");
        let rendered = sanitize_url_message(&message, raw);
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert!(!rendered.contains("private documents"), "{rendered}");
        assert!(!rendered.contains("private%20documents"), "{rendered}");
        assert!(rendered.contains("are private"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_scrubs_percent_decoded_fragments() {
        // The percent-decoded form of a fragment is scrubbed too, so an
        // echoed decoded fragment cannot survive outside the URL text.
        let raw = "https://10.2.3.4:8443/#private%20documents";
        let message = format!("blocked {raw} because private documents are private");
        let rendered = sanitize_url_message(&message, raw);
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert!(!rendered.contains("private documents"), "{rendered}");
        assert!(!rendered.contains("private%20documents"), "{rendered}");
        assert!(rendered.contains("are private"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_fails_closed_when_the_scrub_needle_cap_is_exceeded() {
        use std::fmt::Write as _;

        const SECRET: &str = "late_LEAK_987654";
        let mut query = String::new();
        for index in 0..(MAX_URL_SCRUB_NEEDLES + 6) {
            if index > 0 {
                query.push('&');
            }
            write!(query, "p{index}=value{index:04}").unwrap();
        }
        write!(query, "&late={SECRET}").unwrap();
        let raw = format!("https://10.2.3.4:8443/private?{query}");
        let message = format!("blocked {raw} because {SECRET} was echoed");

        // The last query value is past the cap. Dropping its needle would
        // leave the echoed copy unscrubbed, so the entire diagnostic must be
        // replaced instead of rendering partially scrubbed text.
        let rendered = sanitize_url_message(&message, &raw);
        assert_eq!(rendered, REDACTED_URL_PLACEHOLDER);
        assert!(!rendered.contains(SECRET), "{rendered}");
        assert!(!rendered.contains("value1029"), "{rendered}");
    }

    #[test]
    fn sanitize_url_message_scrubs_semicolon_queries_valueless_segments_and_paths() {
        // Queries split on `;` as well as `&`, and valueless segments are
        // scrubbed like parameter values.
        let raw = "https://10.2.3.4:8443/a?x=1;sessionid;tok";
        let message = format!("refused {raw} with sessionid and tok echoed");
        let rendered = sanitize_url_message(&message, raw);
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert!(!rendered.contains("sessionid"), "{rendered}");
        assert!(!rendered.contains("tok"), "{rendered}");

        // Non-root path segments are scrubbed from the surrounding diagnostic
        // text as well, so an echoed path cannot survive outside the URL.
        let raw = "https://10.2.3.4:8443/private/documents?next=/private/documents";
        let message = format!("blocked {raw} under /private/documents");
        let rendered = sanitize_url_message(&message, raw);
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
        assert!(!rendered.contains("documents"), "{rendered}");
        assert!(!rendered.contains("/private/"), "{rendered}");
    }

    #[test]
    fn sanitize_url_error_sanitizes_io_error_messages() {
        let raw = "https://user:secret@10.2.3.4:8443/?tok=xyz";
        let error = HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionRefused,
            format!("connect failed for {raw} with tok=xyz and secret echoed"),
        ));
        let rendered = match sanitize_url_error(error, raw) {
            HermesError::Io(rendered) => rendered,
            other => panic!("the Io variant must be preserved: {other:?}"),
        };
        assert_eq!(rendered.kind(), std::io::ErrorKind::ConnectionRefused);
        let text = rendered.to_string();
        assert!(text.contains("https://10.2.3.4:8443"), "{text}");
        assert!(!text.contains("user:"), "{text}");
        assert!(!text.contains("secret"), "{text}");
        assert!(!text.contains("tok=xyz"), "{text}");
        assert!(!text.contains("xyz"), "{text}");
    }

    #[test]
    fn vault_redactor_preview_paths_are_overlap_safe() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("FIRST", "token_ABCDEF").unwrap();
        secrets.set("SECOND", "ABCDEF_123456").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets));

        // One value covering the tail of the other: the merged span covers the
        // union, so no remainder of either secret survives any preview path.
        for rendered in [
            redactor.redact("token_ABCDEF_123456"),
            redactor.redact_dom_snapshot("token_ABCDEF_123456"),
            redactor.redact_console_log("token_ABCDEF_123456"),
        ] {
            assert_eq!(rendered, "[REDACTED]", "{rendered}");
        }
    }

    #[test]
    fn vault_redactor_covers_file_shadowed_secret_overlaps() {
        // A `<KEY>_FILE` mount shadows the persistent value for lookups, but
        // the overlap-safe pre-pass must still see BOTH values: only the union
        // of their spans covers `token_ABCDEF_123456` completely, so the
        // shadowed value's `token_` prefix cannot leak.
        let directory = tempfile::tempdir().unwrap();
        let mounted_path = directory.path().join("mounted-secret");
        std::fs::write(&mounted_path, "ABCDEF_123456\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&mounted_path, std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "token_ABCDEF").unwrap();
        secrets
            .load_file_secrets_with(|key| {
                (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_owned())
            })
            .unwrap();
        assert_eq!(
            secrets.get("OPENAI_API_KEY").unwrap().as_str(),
            "ABCDEF_123456"
        );
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(secrets.clone()));

        for rendered in [
            redactor.redact("token_ABCDEF_123456"),
            VaultPreviewRedactor::new().redact_with_scope("token_ABCDEF_123456", &secrets),
        ] {
            assert_eq!(rendered, "[REDACTED]", "{rendered}");
        }
    }

    #[test]
    fn redact_overlapping_secret_values_skips_empty_and_coalesces_repeats() {
        // An empty value matches nothing and must not scan or allocate.
        assert_eq!(
            redact_overlapping_secret_values("unchanged", &[String::new()]),
            "unchanged"
        );

        // A value matching at every byte offset coalesces into one interval
        // per match cluster instead of one span per offset.
        assert_eq!(
            redact_overlapping_secret_values("aaaaaa", &["a".to_owned()]),
            "[REDACTED]"
        );
        assert_eq!(
            redact_overlapping_secret_values(
                "aa-bb-aa",
                &["a".to_owned(), "b".to_owned(), String::new()]
            ),
            "[REDACTED]-[REDACTED]-[REDACTED]"
        );
        assert_eq!(
            redact_overlapping_secret_values(
                "aaaaaabbbbbb",
                &[String::new(), "aaaaaabbbbbb".to_owned()]
            ),
            "[REDACTED]"
        );
    }

    #[test]
    fn vault_redactor_redact_with_scope_is_overlap_safe() {
        let input = "leak hunter2secret99 here";
        for (configured_value, invocation_value) in [
            ("hunter2", "hunter2secret99"),
            ("hunter2secret99", "hunter2"),
        ] {
            let mut configured = SecretScope::in_memory();
            configured.set("CONFIGURED", configured_value).unwrap();
            let mut invocation = SecretScope::in_memory();
            invocation.set("INVOCATION", invocation_value).unwrap();
            let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
            let rendered = redactor.redact_with_scope(input, &invocation);
            assert!(!rendered.contains("hunter2"), "{rendered}");
            assert!(!rendered.contains("secret99"), "{rendered}");
        }

        // Both values of a colliding key stay redacted in the merged pass.
        let mut configured = SecretScope::in_memory();
        configured.set("SHARED", "configured-secret-value").unwrap();
        let mut invocation = SecretScope::in_memory();
        invocation.set("SHARED", "invocation-secret-value").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
        let rendered = redactor.redact_with_scope(
            "a configured-secret-value b invocation-secret-value",
            &invocation,
        );
        assert!(!rendered.contains("configured-secret-value"), "{rendered}");
        assert!(!rendered.contains("invocation-secret-value"), "{rendered}");

        // Partially overlapping secrets cover their union completely: the
        // sequential per-value replacement would leak the uncovered tail.
        for (configured_value, invocation_value) in [
            ("aaaaaabbbbbb", "bbbbbbcccccc"),
            ("bbbbbbcccccc", "aaaaaabbbbbb"),
        ] {
            let mut configured = SecretScope::in_memory();
            configured.set("FIRST", configured_value).unwrap();
            let mut invocation = SecretScope::in_memory();
            invocation.set("SECOND", invocation_value).unwrap();
            let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
            let rendered = redactor.redact_with_scope("aaaaaabbbbbbcccccc", &invocation);
            assert_eq!(rendered, "[REDACTED]", "{rendered}");
        }

        // The same union coverage holds for a single scope with no configured
        // redactor secrets.
        let mut invocation = SecretScope::in_memory();
        invocation.set("FIRST", "aaaaaabbbbbb").unwrap();
        invocation.set("SECOND", "bbbbbbcccccc").unwrap();
        let rendered =
            VaultPreviewRedactor::new().redact_with_scope("aaaaaabbbbbbcccccc", &invocation);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");
    }

    #[test]
    fn redact_with_scope_keeps_invocation_file_shadowed_persistent_values() {
        // An invocation scope can carry a persistent value shadowed by its own
        // `<KEY>_FILE` mount. Merging the scopes by effective lookup value
        // alone would collapse that invocation to the file-backed value and
        // leak the shadowed value's uncovered prefix.
        let directory = tempfile::tempdir().unwrap();
        let mounted_path = directory.path().join("mounted-secret");
        std::fs::write(&mounted_path, "ABCDEF_123456\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&mounted_path, std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }
        let mut invocation = SecretScope::in_memory();
        invocation.set("OPENAI_API_KEY", "token_ABCDEF").unwrap();
        invocation
            .load_file_secrets_with(|key| {
                (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_owned())
            })
            .unwrap();
        assert_eq!(
            invocation.get("OPENAI_API_KEY").unwrap().as_str(),
            "ABCDEF_123456"
        );

        let configured = SecretScope::in_memory();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
        let rendered = redactor.redact_with_scope("token_ABCDEF_123456", &invocation);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");
    }

    #[test]
    fn self_overlapping_secret_occurrences_redact_completely() {
        // A secret that overlaps its own repeated tail contributes every
        // overlapping span, so the union renders as one redaction instead of
        // leaking the uncovered trailing fragment.
        assert_eq!(
            redact_overlapping_secret_values("abababa", &["ababa".to_owned()]),
            "[REDACTED]"
        );
        assert_eq!(
            redact_overlapping_secret_values("xabababay", &["ababa".to_owned()]),
            "x[REDACTED]y"
        );
        // A trailing character covered by no occurrence stays visible.
        assert_eq!(
            redact_overlapping_secret_values("ababab", &["ababa".to_owned()]),
            "[REDACTED]b"
        );

        // Multibyte secrets overlap at character granularity, and the
        // search cursor advances across UTF-8 character boundaries instead
        // of stopping between the bytes of one character.
        assert_eq!(
            redact_overlapping_secret_values("あああ", &["ああ".to_owned()]),
            "[REDACTED]"
        );
        assert_eq!(
            redact_overlapping_secret_values("あbあb", &["あb".to_owned()]),
            "[REDACTED]"
        );

        // The same self-overlap coverage holds through the full redactor
        // path for a span-eligible secret.
        let mut invocation = SecretScope::in_memory();
        invocation.set("SELF", "ababab").unwrap();
        let rendered = VaultPreviewRedactor::new().redact_with_scope("abababab", &invocation);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");
    }

    #[test]
    fn redact_with_scope_covers_env_fallback_secrets_and_encoded_variants() {
        // A scope loaded with the process-environment fallback active on a
        // nonexistent `.env` resolves well-known fallback keys from the
        // launching process environment.
        let directory = tempfile::tempdir().unwrap();
        let mut invocation = SecretScope::load(&directory.path().join(".env"), true).unwrap();
        assert!(invocation.allows_process_env_fallback());
        invocation.set("FIRST", "aaaaaabbbbbb").unwrap();
        invocation.set("SECOND", "ccccccdddddd").unwrap();
        let env = |key: &str| (key == "OPENAI_API_KEY").then(|| "bbbbbbcccccc".to_owned());

        // An invocation secret overlapping a process-env fallback secret is
        // completely redacted in the one merged interval pass, with zero
        // leaked prefix or suffix fragments, in both overlap directions.
        let redactor = VaultPreviewRedactor::new();
        for input in ["aaaaaabbbbbbcccccc", "bbbbbbccccccdddddd"] {
            let rendered = redactor.redact_with_scope_and_env(input, &invocation, env);
            assert_eq!(rendered, "[REDACTED]", "{rendered}");
        }

        // A configured secret overlapping a process-env fallback secret is
        // covered identically through the merged-scope branch, because the
        // merged scope keeps the fallback active.
        let mut configured = SecretScope::in_memory();
        configured.set("CONFIGURED", "aaaaaabbbbbb").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
        let rendered = redactor.redact_with_scope_and_env("aaaaaabbbbbbcccccc", &invocation, env);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");

        // A stored secret overlapping the base64 variant of a fallback secret
        // is likewise covered by the same merged single pass.
        invocation.set("VARIANT", "Y2NjY2Nj").unwrap();
        let rendered = redactor.redact_with_scope_and_env("YmJiYmJiY2NjY2Nj", &invocation, env);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");

        // Without the fallback active the environment is not consulted, so
        // the fallback value never enters the span collection.
        let mut isolated = SecretScope::in_memory();
        isolated.set("FIRST", "aaaaaabbbbbb").unwrap();
        let values = collect_scope_secret_values(&isolated, env);
        assert!(!values.iter().any(|value| value == "bbbbbbcccccc"));

        // The collected span values include the percent-encoded and base64
        // variants of a fallback secret exactly like `SecretScope::redact`
        // substitutes them (verified against the scope as the oracle).
        let special = "sec+ret/val";
        let special_env = |key: &str| (key == "TAVILY_API_KEY").then(|| special.to_owned());
        let values = collect_scope_secret_values(&invocation, special_env);
        let mut oracle = SecretScope::in_memory();
        oracle.set("SPECIAL", special).unwrap();
        for variant in [
            "sec+ret/val",
            "sec%2Bret%2Fval",
            "sec%2bret%2fval",
            "c2VjK3JldC92YWw=",
            "c2VjK3JldC92YWw",
        ] {
            assert!(values.iter().any(|value| value == variant), "{variant}");
            assert_eq!(oracle.redact(variant), "[REDACTED]", "{variant}");
        }

        // Every mirrored fallback key is recognized by hermes-core's own
        // known process-env secret key set.
        for key in PROCESS_ENV_FALLBACK_SECRET_KEYS {
            assert!(
                hermes_core::is_known_env_secret_key(key),
                "unknown key {key}"
            );
        }
    }

    /// Append one PNG chunk with a valid CRC-32 trailer to `png`.
    fn push_png_chunk(png: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        png.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        png.extend_from_slice(&chunk_type);
        png.extend_from_slice(data);
        png.extend_from_slice(&png_crc32(&chunk_type, data).to_be_bytes());
    }

    /// Minimal padding-free PNG carrying valid chunk CRCs and one `IDAT`.
    fn synthetic_png_with_idat() -> Vec<u8> {
        let mut png = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut png, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut png, *b"IDAT", b"abc");
        push_png_chunk(&mut png, *b"IEND", &[]);
        png
    }

    /// Prove a forged PNG never keeps the image exemption: the value falls
    /// back to scope redaction.
    fn assert_forged_png_falls_back_to_redaction(forged: &[u8]) {
        use base64::Engine as _;

        let encoded = base64::engine::general_purpose::STANDARD.encode(forged);
        assert!(
            !is_valid_base64_png(&encoded),
            "forged PNG must not qualify for the image exemption: {encoded}"
        );
        let marker = encoded.get(24..40).unwrap_or_default().to_owned();
        let mut secrets = SecretScope::in_memory();
        secrets.set("MARKER", marker.as_str()).unwrap();
        let redactor = VaultPreviewRedactor::new();
        let leaked = serde_json::json!({"image_base64": encoded});
        let redacted = redactor.redact_json_with_scope_exempt_image(&leaked, &secrets);
        let rendered = redacted.to_string();
        assert!(!rendered.contains(&marker), "{rendered}");
        assert!(
            redacted["image_base64"]
                .as_str()
                .is_some_and(|value| value.contains("[REDACTED]")),
            "{rendered}"
        );
    }

    #[test]
    fn image_base64_exemption_requires_a_complete_png() {
        use base64::Engine as _;

        let valid_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
        assert!(is_valid_base64_png("iVBORw0KGgo="));
        assert!(is_valid_base64_png(valid_png));
        assert!(!is_valid_base64_png(&valid_png[..64]));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAAAAAA"));

        // Appended base64 text after a complete PNG is never a pure image.
        let appended = format!("{valid_png}c2VjcmV0c2VjcmV0c2VjcmV0");
        assert!(!is_valid_base64_png(&appended));

        // Padding-free PNGs with trailing bytes exercise the structural check.
        let synthetic = synthetic_png_with_idat();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&synthetic);
        assert!(
            !encoded.contains('='),
            "fixture must be padding free: {encoded}"
        );
        assert!(is_valid_base64_png(&encoded));
        let mut trailing = synthetic.clone();
        trailing.extend_from_slice(b"xyz");
        let trailing_encoded = base64::engine::general_purpose::STANDARD.encode(&trailing);
        assert!(!is_valid_base64_png(&trailing_encoded));

        // Non-image payloads behind the prefix never keep the exemption.
        let mut secrets = SecretScope::in_memory();
        secrets.set("APPENDED", "c2VjcmV0c2VjcmV0c2VjcmV0").unwrap();
        let redactor = VaultPreviewRedactor::new();
        let leaked = serde_json::json!({
            "image_base64": format!("{valid_png}c2VjcmV0c2VjcmV0c2VjcmV0"),
            "screenshot": format!("{valid_png}c2VjcmV0c2VjcmV0c2VjcmV0"),
        });
        let redacted = redactor.redact_json_with_scope_exempt_image(&leaked, &secrets);
        let rendered = redacted.to_string();
        assert!(!rendered.contains("c2VjcmV0"), "{rendered}");
        assert!(
            redacted["image_base64"]
                .as_str()
                .is_some_and(|value| value.contains("[REDACTED]")),
            "{rendered}"
        );
    }

    #[test]
    fn image_base64_exemption_rejects_text_chunks_bad_crc_and_missing_idat() {
        // Known-answer vector anchors the chunk CRC verification.
        assert_eq!(png_crc32(b"123456789", &[]), 0xCBF4_3926);
        let synthetic = synthetic_png_with_idat();
        assert!(is_complete_png(&synthetic));

        // A `tEXt` chunk carrying a secret is rejected and falls back to
        // redaction.
        let mut stuffed = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut stuffed, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut stuffed, *b"tEXt", b"Comment\0sk-stuffed-secret-value");
        push_png_chunk(&mut stuffed, *b"IDAT", b"abc");
        push_png_chunk(&mut stuffed, *b"IEND", &[]);
        assert!(!is_complete_png(&stuffed));
        assert_forged_png_falls_back_to_redaction(&stuffed);

        // Text and metadata ancillary chunks and unknown ancillary chunks are
        // all rejected even with valid CRCs.
        for rejected_type in [b"zTXt", b"iTXt", b"eXIf", b"tIME", b"cUsT"] {
            let mut forged = PNG_SIGNATURE.to_vec();
            push_png_chunk(&mut forged, *b"IHDR", &[0_u8; 13]);
            push_png_chunk(&mut forged, *rejected_type, b"payload");
            push_png_chunk(&mut forged, *b"IDAT", b"abc");
            push_png_chunk(&mut forged, *b"IEND", &[]);
            assert!(
                !is_complete_png(&forged),
                "{} must be rejected",
                String::from_utf8_lossy(rejected_type)
            );
        }

        // A corrupted chunk CRC is rejected and falls back to redaction.
        let mut bad_crc = synthetic.clone();
        if let Some(last) = bad_crc.last_mut() {
            *last ^= 0xFF;
        }
        assert!(!is_complete_png(&bad_crc));
        assert_forged_png_falls_back_to_redaction(&bad_crc);

        // A PNG without any `IDAT` chunk is rejected and falls back to
        // redaction.
        let mut no_idat = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut no_idat, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut no_idat, *b"PLTE", &[0_u8; 3]);
        push_png_chunk(&mut no_idat, *b"IEND", &[]);
        assert!(!is_complete_png(&no_idat));
        assert_forged_png_falls_back_to_redaction(&no_idat);
    }

    #[test]
    fn image_base64_exemption_enforces_ancillary_chunk_length_bounds() {
        use base64::Engine as _;

        // An oversized `gAMA` (64 bytes) carrying a smuggled secret payload
        // is rejected by `is_valid_base64_png` and therefore falls back to
        // normal redaction of the smuggled-payload region.
        let gama_secret = "sk-gama-stuffed-secret";
        let mut gama_payload = gama_secret.as_bytes().to_vec();
        gama_payload.resize(64, b'X');
        let mut oversized_gama = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut oversized_gama, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut oversized_gama, *b"gAMA", &gama_payload);
        push_png_chunk(&mut oversized_gama, *b"IDAT", b"abc");
        push_png_chunk(&mut oversized_gama, *b"IEND", &[]);
        assert!(!is_complete_png(&oversized_gama));
        let encoded = base64::engine::general_purpose::STANDARD.encode(&oversized_gama);
        assert!(!is_valid_base64_png(&encoded));
        // Base64 chars 56..72 encode bytes 42..53, which lie inside the
        // oversized `gAMA` payload, so that smuggled region must be redacted
        // once the image exemption is refused.
        let marker = encoded.get(56..72).unwrap().to_owned();
        let mut secrets = SecretScope::in_memory();
        secrets.set("GAMA_MARKER", marker.as_str()).unwrap();
        let redactor = VaultPreviewRedactor::new();
        let leaked = serde_json::json!({ "image_base64": encoded });
        let redacted = redactor.redact_json_with_scope_exempt_image(&leaked, &secrets);
        let rendered = redacted.to_string();
        assert!(!rendered.contains(&marker), "{rendered}");
        assert!(
            redacted["image_base64"]
                .as_str()
                .is_some_and(|value| value.contains("[REDACTED]")),
            "{rendered}"
        );

        // An oversized `sRGB` (32 bytes) is likewise rejected and falls back
        // to normal redaction.
        let mut oversized_srgb = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut oversized_srgb, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut oversized_srgb, *b"sRGB", &[0_u8; 32]);
        push_png_chunk(&mut oversized_srgb, *b"IDAT", b"abc");
        push_png_chunk(&mut oversized_srgb, *b"IEND", &[]);
        assert!(!is_complete_png(&oversized_srgb));
        assert_forged_png_falls_back_to_redaction(&oversized_srgb);

        // A `PLTE` whose length is not a multiple of 3 is rejected and
        // falls back to normal redaction.
        let mut bad_plte = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut bad_plte, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut bad_plte, *b"PLTE", &[0_u8; 4]);
        push_png_chunk(&mut bad_plte, *b"IDAT", b"abc");
        push_png_chunk(&mut bad_plte, *b"IEND", &[]);
        assert!(!is_complete_png(&bad_plte));
        assert_forged_png_falls_back_to_redaction(&bad_plte);

        // Every permitted ancillary type is rejected outside its exact
        // PNG-specification length bound.
        for (chunk_type, data) in [
            (b"gAMA", 3_usize),
            (b"gAMA", 5),
            (b"sRGB", 0),
            (b"sRGB", 2),
            (b"cHRM", 31),
            (b"cHRM", 33),
            (b"pHYs", 8),
            (b"pHYs", 10),
            (b"tRNS", 0),
            (b"tRNS", 257),
            (b"bKGD", 3),
            (b"bKGD", 7),
            (b"sBIT", 0),
            (b"sBIT", 5),
            (b"PLTE", 2),
            (b"PLTE", 771),
        ] {
            let mut forged = PNG_SIGNATURE.to_vec();
            push_png_chunk(&mut forged, *b"IHDR", &[0_u8; 13]);
            push_png_chunk(&mut forged, *chunk_type, &vec![0_u8; data]);
            push_png_chunk(&mut forged, *b"IDAT", b"abc");
            push_png_chunk(&mut forged, *b"IEND", &[]);
            assert!(
                !is_complete_png(&forged),
                "{} of {data} bytes must be rejected",
                String::from_utf8_lossy(chunk_type)
            );
        }
    }

    #[test]
    fn image_base64_exemption_accepts_in_spec_ancillary_chunks_and_repeated_idat() {
        use base64::Engine as _;

        // Ancillary chunks at their exact specification bounds — including
        // the maximal `PLTE` (768) and `tRNS` (256) — and repeated `IDAT`
        // chunks still keep the image exemption for real screenshots.
        let mut valid = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut valid, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut valid, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut valid, *b"sRGB", &[0_u8; 1]);
        push_png_chunk(&mut valid, *b"cHRM", &[0_u8; 32]);
        push_png_chunk(&mut valid, *b"pHYs", &[0_u8; 9]);
        push_png_chunk(&mut valid, *b"bKGD", &[0_u8; 6]);
        push_png_chunk(&mut valid, *b"sBIT", &[0_u8; 4]);
        push_png_chunk(&mut valid, *b"PLTE", &[0_u8; 768]);
        push_png_chunk(&mut valid, *b"tRNS", &[0_u8; 256]);
        push_png_chunk(&mut valid, *b"IDAT", b"abc");
        push_png_chunk(&mut valid, *b"IDAT", b"def");
        push_png_chunk(&mut valid, *b"IEND", &[]);
        assert!(is_complete_png(&valid));
        let encoded = base64::engine::general_purpose::STANDARD.encode(&valid);
        assert!(is_valid_base64_png(&encoded));
    }

    #[test]
    fn image_base64_exemption_rejects_duplicate_singleton_chunks() {
        // Two `gAMA` chunks, each individually within its specification
        // bound, are rejected so an attacker cannot chain many tiny
        // permitted chunks to smuggle arbitrary text.
        let mut duplicate_gama = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut duplicate_gama, *b"IHDR", &[0_u8; 13]);
        push_png_chunk(&mut duplicate_gama, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut duplicate_gama, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut duplicate_gama, *b"IDAT", b"abc");
        push_png_chunk(&mut duplicate_gama, *b"IEND", &[]);
        assert!(!is_complete_png(&duplicate_gama));
        assert_forged_png_falls_back_to_redaction(&duplicate_gama);

        // Every singleton chunk type is rejected when it appears twice,
        // including a duplicate `IHDR` after the mandatory first one.
        for (chunk_type, length) in [
            (b"IHDR", 13_usize),
            (b"PLTE", 3),
            (b"tRNS", 1),
            (b"gAMA", 4),
            (b"cHRM", 32),
            (b"sRGB", 1),
            (b"pHYs", 9),
            (b"bKGD", 2),
            (b"sBIT", 1),
        ] {
            let data = vec![0_u8; length];
            let mut duplicate = PNG_SIGNATURE.to_vec();
            push_png_chunk(&mut duplicate, *b"IHDR", &[0_u8; 13]);
            push_png_chunk(&mut duplicate, *chunk_type, &data);
            push_png_chunk(&mut duplicate, *chunk_type, &data);
            push_png_chunk(&mut duplicate, *b"IDAT", b"abc");
            push_png_chunk(&mut duplicate, *b"IEND", &[]);
            assert!(
                !is_complete_png(&duplicate),
                "duplicate {} must be rejected",
                String::from_utf8_lossy(chunk_type)
            );
        }
    }
}
