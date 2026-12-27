//! Browser URL admission and model-visible secret redaction.

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use base64::Engine as _;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use url::{Host, Url};

/// Maximum number of distinct rules accepted by either optional domain list
/// after canonicalization and deduplication. Up to four times as many raw
/// entries are validated before duplicates collapse.
pub const MAX_DOMAIN_RULES: usize = 1_024;

/// Maximum number of raw entries accepted by either optional domain list
/// before validation. The cap bounds the per-entry validation work for
/// duplicate-heavy input, which collapses into far fewer distinct rules.
const MAX_RAW_DOMAIN_RULES: usize = MAX_DOMAIN_RULES * 4;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a caller waits for a lookup slot before giving up on it.
const DNS_SLOT_TIMEOUT: Duration = Duration::from_secs(2);

/// Limits applied to every DNS lookup in the process.
///
/// Both bounds share the size [`DNS_LOOKUP_CONCURRENCY`]. The semaphore
/// admits at most that many callers waiting on a lookup at once. A slot
/// belongs to a caller for as long as the caller is waiting and is released
/// the moment the caller stops waiting, so lookups parked in the operating
/// system's resolver cannot hold the slots and starve every other caller.
///
/// The blocking threads themselves are counted separately, and strictly: a
/// thread is reserved by one compare-and-set before it exists and stays
/// reserved until it has actually finished, however many callers have come
/// and gone meanwhile. No more than `concurrency` resolver threads are
/// alive at any moment, and once that many are running or have been left
/// behind by a caller that stopped waiting, further lookups fail at once
/// rather than adding to the pile.
struct DnsLimits<'a> {
    slots: &'a Semaphore,
    /// Blocking threads reserved and not yet finished.
    threads: Arc<AtomicUsize>,
    /// Most blocking threads that may be reserved at once.
    concurrency: usize,
    /// How long a caller waits for a lookup slot before giving up on it.
    slot_timeout: Duration,
    /// How long a caller waits for its lookup before giving up on it.
    lookup_timeout: Duration,
}

impl Clone for DnsLimits<'_> {
    fn clone(&self) -> Self {
        Self {
            slots: self.slots,
            threads: Arc::clone(&self.threads),
            concurrency: self.concurrency,
            slot_timeout: self.slot_timeout,
            lookup_timeout: self.lookup_timeout,
        }
    }
}

static DNS_SLOTS: Semaphore = Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);
static DNS_THREADS: LazyLock<Arc<AtomicUsize>> = LazyLock::new(|| Arc::new(AtomicUsize::new(0)));

/// Lifecycle of one blocking lookup, shared by its caller and its thread.
///
/// A lookup's thread reservation is released exactly once: by the thread
/// once it has finished, or by its caller when the caller stops waiting
/// before any thread has taken the reservation.
const LOOKUP_PENDING: u8 = 0;
const LOOKUP_RUNNING: u8 = 1;
const LOOKUP_RELEASED: u8 = 2;

/// Run a blocking DNS lookup under the crate-wide concurrency cap and
/// separate slot and lookup timeouts.
///
/// The slot is released by the caller when it stops waiting, never held
/// until the blocking call returns. The thread itself stays counted against
/// the cap until it has actually finished.
pub(crate) async fn run_bounded_dns_lookup<T, F>(label: &str, lookup: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let limits = DnsLimits {
        slots: &DNS_SLOTS,
        threads: Arc::clone(&DNS_THREADS),
        concurrency: DNS_LOOKUP_CONCURRENCY,
        slot_timeout: DNS_SLOT_TIMEOUT,
        lookup_timeout: DNS_LOOKUP_TIMEOUT,
    };
    run_dns_lookup_on(limits, label, lookup).await
}

/// [`run_bounded_dns_lookup`] against explicit limits.
async fn run_dns_lookup_on<T, F>(limits: DnsLimits<'_>, label: &str, lookup: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> HermesResult<T> + Send + 'static,
{
    let DnsLimits {
        slots,
        threads,
        concurrency,
        slot_timeout,
        lookup_timeout,
    } = limits;
    let slot = timeout(slot_timeout, slots.acquire())
        .await
        .map_err(|_| HermesError::Timeout(format!("{label} DNS resolution slot timed out")))?
        .map_err(|error| HermesError::Tool(format!("{label} DNS semaphore failed: {error}")))?;
    // The thread is reserved while its slot is held and before it exists.
    // Callers that queued behind a full semaphore therefore re-check the
    // thread cap once they hold a slot, and every caller can only take a
    // thread that a finished lookup has released.
    if !reserve_dns_thread(&threads, concurrency) {
        return Err(HermesError::Timeout(format!(
            "{label} DNS resolution is overloaded by lookups that never returned"
        )));
    }
    let phase = Arc::new(AtomicU8::new(LOOKUP_PENDING));
    let task = {
        let thread_phase = Arc::clone(&phase);
        let thread_count = Arc::clone(&threads);
        tokio::task::spawn_blocking(move || {
            // The thread takes the reservation only while its caller still
            // waits for the result; a caller that has left released it.
            let Some(_thread) = LookupThread::claim(&thread_phase, thread_count) else {
                return Err(HermesError::Tool(
                    "DNS lookup was abandoned before its thread started".to_owned(),
                ));
            };
            lookup()
        })
    };
    // Both guards are armed before the wait, so a lookup that times out or
    // whose caller is cancelled releases its thread at once: the caller does
    // it when no thread has started, and a started thread does it when it
    // finishes. The caller's guard is dropped first, so the thread is
    // released before another caller can take over the slot.
    let _slot = slot;
    let _abandoned = LookupAbandoned {
        phase: Arc::clone(&phase),
        threads,
    };
    match timeout(lookup_timeout, task).await {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => Err(HermesError::Tool(format!(
            "{label} DNS resolution task failed: {error}"
        ))),
        Err(_) => Err(HermesError::Timeout(format!(
            "{label} DNS resolution timed out"
        ))),
    }
}

/// Reserve one of the `concurrency` blocking threads.
///
/// The check and the increment are a single compare-and-set, so callers
/// racing through admission reserve at most `concurrency` threads between
/// them, and a caller that finds them all reserved gets no thread.
fn reserve_dns_thread(threads: &AtomicUsize, concurrency: usize) -> bool {
    let mut reserved = threads.load(Ordering::SeqCst);
    loop {
        if reserved >= concurrency {
            return false;
        }
        match threads.compare_exchange(reserved, reserved + 1, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(observed) => reserved = observed,
        }
    }
}

/// A blocking thread that has taken its lookup's reservation and releases it
/// when the lookup has finished, returned or panicked.
struct LookupThread {
    threads: Arc<AtomicUsize>,
}

impl LookupThread {
    /// Take the reservation for the thread about to run the lookup, unless
    /// the caller already released it while no thread had started.
    fn claim(phase: &AtomicU8, threads: Arc<AtomicUsize>) -> Option<Self> {
        phase
            .compare_exchange(
                LOOKUP_PENDING,
                LOOKUP_RUNNING,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
            .then(|| Self { threads })
    }
}

impl Drop for LookupThread {
    fn drop(&mut self) {
        // The thread that ran the lookup releases its reservation, whether
        // or not its caller was still waiting for the result.
        self.threads.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A caller that stopped waiting for its lookup.
struct LookupAbandoned {
    phase: Arc<AtomicU8>,
    threads: Arc<AtomicUsize>,
}

impl Drop for LookupAbandoned {
    fn drop(&mut self) {
        // A thread that has not taken the reservation never will: the
        // thread claims it only while the lookup is pending. The caller
        // releases it then; a thread that did take it releases it when it
        // finishes.
        if self
            .phase
            .compare_exchange(
                LOOKUP_PENDING,
                LOOKUP_RELEASED,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            self.threads.fetch_sub(1, Ordering::SeqCst);
        }
    }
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

/// Return `value` with every valid `%XX` escape rewritten to one hex case, or
/// `None` when no escape changes. Scrub needles covering a percent-encoded URL
/// component are collected in both cases so a re-serialized diagnostic cannot
/// evade a needle that only differs in `%2f` versus `%2F`.
fn percent_hex_case_variant(value: &str, uppercase: bool) -> Option<String> {
    if !value.contains('%') {
        return None;
    }
    let bytes = value.as_bytes();
    let mut variant = String::with_capacity(value.len());
    let mut index = 0_usize;
    let mut changed = false;
    while index < bytes.len() {
        if bytes.get(index) == Some(&b'%')
            && let (Some(high), Some(low)) = (
                bytes.get(index + 1).copied().and_then(hex_digit),
                bytes.get(index + 2).copied().and_then(hex_digit),
            )
        {
            let encode = |digit: u8| {
                let ascii = if digit < 10 {
                    b'0' + digit
                } else {
                    b'A' + (digit - 10)
                };
                if uppercase {
                    char::from(ascii)
                } else {
                    char::from(ascii.to_ascii_lowercase())
                }
            };
            variant.push('%');
            variant.push(encode(high));
            variant.push(encode(low));
            index += 3;
            changed = true;
            continue;
        }
        let Some(character) = value.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        variant.push(character);
        index += character.len_utf8();
    }
    changed.then_some(variant)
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
/// cluster - never `K` scans and `K^2` spans. The set is capped at
/// [`MAX_URL_SCRUB_NEEDLES`] distinct needles; a target rejected by the cap
/// sets [`UrlScrubNeedles::capped`] so the caller discards the whole
/// diagnostic instead of leaking the unscanned target. All URL-form needles
/// collected by one `sanitize_url_message` call share the same replacement,
/// so skipping a repeated needle can never drop a span with a different
/// replacement. Every needle containing a valid percent escape is also scanned
/// in its all-lowercase and all-uppercase hex forms, so re-serialized URLs
/// cannot evade scrubbing on `%2f` versus `%2F` alone.
fn collect_url_scrub_spans<'a>(
    message: &str,
    needle: &str,
    replacement: Option<&'a str>,
    spans: &mut Vec<UrlScrubSpan<'a>>,
    needles: &mut UrlScrubNeedles,
) {
    collect_url_scrub_spans_exact(message, needle, replacement, spans, needles);
    for uppercase in [false, true] {
        if let Some(variant) = percent_hex_case_variant(needle, uppercase)
            && variant != needle
        {
            collect_url_scrub_spans_exact(message, &variant, replacement, spans, needles);
        }
    }
}

/// Collect spans for one exact scrub needle without expanding percent-escape
/// case variants. Keeping this separate prevents variant expansion recursion.
fn collect_url_scrub_spans_exact<'a>(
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
/// query, and every parameter value - splitting on both `&` and `;` -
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
/// cannot survive outside the replaced URL text - in its raw percent-encoded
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

/// Collect every credential-bearing fragment of a URL that could not be
/// parsed, including delimited candidate tokens, userinfo before `@`, and
/// query/fragment values after `?`/`#`.
///
/// A malformed authority can make `Url::parse` fail before structured URL
/// component collection runs. Failing closed only on the exact raw string
/// would still leak credentials echoed separately by the parser error, so this
/// fallback deliberately over-collects short userinfo and all non-empty query
/// or fragment values into the same capped, overlap-safe scrub pass.
fn collect_malformed_url_scrub_spans<'a>(
    message: &str,
    raw_url: &str,
    replacement: &'a str,
    spans: &mut Vec<UrlScrubSpan<'a>>,
    needles: &mut UrlScrubNeedles,
) {
    collect_url_scrub_spans(message, raw_url, Some(replacement), spans, needles);
    for token in raw_url.split(|character: char| {
        character.is_whitespace()
            || matches!(character, '@' | ':' | '/' | '?' | '#' | '&' | ';' | '=')
    }) {
        if token.is_empty() || matches!(token, "http" | "https" | "ws" | "wss") {
            continue;
        }
        if token.chars().count() >= 4 || token.contains([':', '@', '=', '?']) {
            collect_url_scrub_spans(message, token, None, spans, needles);
            collect_malformed_decoded_value(message, token, 4, None, spans, needles);
        }
    }
    collect_malformed_userinfo_scrub_spans(message, raw_url, spans, needles);
    collect_malformed_query_and_fragment_scrub_spans(message, raw_url, spans, needles);
}

/// Collect one percent-decoded form of a malformed-URL component when it
/// differs and still meets the requested minimum character length.
fn collect_malformed_decoded_value<'a>(
    message: &str,
    value: &str,
    min_chars: usize,
    replacement: Option<&'a str>,
    spans: &mut Vec<UrlScrubSpan<'a>>,
    needles: &mut UrlScrubNeedles,
) {
    if let Some(decoded) = percent_decode_for_scrub(value)
        && decoded != value
        && decoded.chars().count() >= min_chars
    {
        collect_url_scrub_spans(message, &decoded, replacement, spans, needles);
    }
}

/// Collect the complete authority before the final `@` plus its username and
/// password components. Credentials in a malformed URL are scrubbed at every
/// non-empty length, with no prose-friendly minimum threshold.
fn collect_malformed_userinfo_scrub_spans(
    message: &str,
    raw_url: &str,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    let before_query = raw_url.split(['?', '#']).next().unwrap_or(raw_url);
    let Some(at) = before_query.rfind('@') else {
        return;
    };
    let Some(prefix) = before_query.get(..at) else {
        return;
    };
    let authority = prefix.rsplit(['/', '\\']).next().unwrap_or(prefix);
    if authority.is_empty() {
        return;
    }
    collect_url_scrub_spans(message, authority, None, spans, needles);
    let with_at = format!("{authority}@");
    collect_url_scrub_spans(message, &with_at, None, spans, needles);
    collect_malformed_decoded_value(message, authority, 1, None, spans, needles);

    if let Some((username, password)) = authority.split_once(':') {
        for credential in [username, password] {
            if credential.is_empty() {
                continue;
            }
            collect_url_scrub_spans(message, credential, None, spans, needles);
            collect_malformed_decoded_value(message, credential, 1, None, spans, needles);
        }
    }
}

/// Collect the literal query, fragment, and every non-empty query or fragment
/// value, splitting parameters on both `&` and `;`.
fn collect_malformed_query_and_fragment_scrub_spans(
    message: &str,
    raw_url: &str,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    let (before_fragment, fragment) = match raw_url.split_once('#') {
        Some((before_fragment, fragment)) => (before_fragment, Some(fragment)),
        None => (raw_url, None),
    };
    if let Some(fragment) = fragment.filter(|value| !value.is_empty()) {
        collect_url_scrub_spans(message, &format!("#{fragment}"), None, spans, needles);
        collect_url_scrub_spans(message, fragment, None, spans, needles);
        collect_malformed_query_values_scrub_spans(message, fragment, spans, needles);
    }
    if let Some((_, query)) = before_fragment
        .split_once('?')
        .filter(|(_, query)| !query.is_empty())
    {
        collect_url_scrub_spans(message, &format!("?{query}"), None, spans, needles);
        collect_url_scrub_spans(message, query, None, spans, needles);
        collect_malformed_query_values_scrub_spans(message, query, spans, needles);
    }
}

/// Collect every non-empty value of a malformed query-like string. Values are
/// always scrubbed because a parser-rejected URL cannot be proven free of
/// credentials.
fn collect_malformed_query_values_scrub_spans(
    message: &str,
    query: &str,
    spans: &mut Vec<UrlScrubSpan<'_>>,
    needles: &mut UrlScrubNeedles,
) {
    for parameter in query.split(['&', ';']) {
        if parameter.is_empty() {
            continue;
        }
        if parameter.chars().count() >= MIN_SCRUBBED_URL_VALUE_CHARS {
            collect_url_scrub_spans(message, parameter, None, spans, needles);
            if let Some(decoded) = percent_decode_query_for_scrub(parameter)
                && decoded != parameter
                && !decoded.is_empty()
            {
                collect_url_scrub_spans(message, &decoded, None, spans, needles);
            }
        }
        let Some((_, value)) = parameter.split_once('=') else {
            continue;
        };
        if value.is_empty() {
            continue;
        }
        collect_url_scrub_spans(message, value, None, spans, needles);
        if let Some(decoded) = percent_decode_query_for_scrub(value)
            && decoded != value
            && !decoded.is_empty()
        {
            collect_url_scrub_spans(message, &decoded, None, spans, needles);
        }
    }
}

/// Scrub a raw URL (credentials, path, query, and fragment) from a diagnostic
/// string and pass the result through [`Redactor`].
///
/// Only `http`/`https`/`ws`/`wss` origins survive; every other scheme is
/// replaced wholesale. Embedded userinfo, query parameter values, path
/// segments, and fragments are each scrubbed individually - including their
/// percent-decoded forms - so a credential repeated outside the exact URL
/// string cannot survive either. Query-parameter names count as sensitive
/// in raw and percent-decoded form, so `?to%6ben=` scrubs like `?token=`,
/// queries split on both `&` and `;`, and valueless query segments are
/// scrubbed like values. If the URL cannot be parsed at all, delimiter-based
/// candidate tokens, the complete userinfo before `@`, and every non-empty
/// query or fragment value are scrubbed fail-closed instead of trusting the
/// raw-string replacement alone.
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
/// URLs containing embedded ASCII tab, newline, or carriage-return characters
/// also run the malformed-URL scrub pass even when they parse, because
/// WHATWG parsing silently removes those characters first and the surviving
/// component needles no longer match the raw text echoed in the diagnostic.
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
    // WHATWG URL parsing strips ASCII tab, newline, and carriage return from
    // anywhere in the input before splitting it into components, so the
    // parsed query, path, and fragment needles cover only the
    // control-character-free text. A diagnostic echoing the raw URL still
    // carries an embedded secret with its `\t`/`\n`/`\r` intact, and that raw
    // value matches none of the structured needles - so the malformed-URL
    // scrub pass runs for those URLs even when they parse.
    if parsed.is_none()
        || trimmed
            .bytes()
            .any(|byte| matches!(byte, b'\t' | b'\n' | b'\r'))
    {
        collect_malformed_url_scrub_spans(message, trimmed, &replacement, &mut spans, &mut needles);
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
        // the diagnostic - including untouched prose - can be proven free of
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
    /// Trailing-dot hosts are canonicalized and the rewritten URL is passed
    /// through the SSRF policy again before it is returned, so the validated
    /// result has itself cleared every check. Use
    /// [`BrowserUrlPolicy::resolve_and_validate_url`] before performing a
    /// request so DNS results are checked as well.
    pub fn validate_url(&self, raw: &str) -> HermesResult<Url> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("about:blank") {
            return Url::parse("about:blank").map_err(|error| {
                HermesError::Protocol(format!("cannot parse built-in about:blank URL: {error}"))
            });
        }
        let mut parsed = SsrfPolicy::validate_url(trimmed, self.allow_private)
            .map_err(|error| sanitize_url_error(error, trimmed))?;
        let trailing_dot_host = match parsed.host() {
            Some(Host::Domain(domain)) if domain.ends_with('.') => {
                Some(domain.trim_end_matches('.').to_owned())
            }
            _ => None,
        };
        if let Some(stripped) = trailing_dot_host {
            if stripped.is_empty() {
                return Err(HermesError::Security(
                    "browser URL host is empty after removing trailing dots".to_owned(),
                ));
            }
            parsed.set_host(Some(stripped.as_str())).map_err(|error| {
                HermesError::Security(format!(
                    "browser URL host could not be canonicalized: {error}"
                ))
            })?;
            // The rewritten host has not itself cleared the SSRF checks, so
            // the canonicalized URL is re-validated in full before it is
            // returned: a trailing-dot host that strips to a loopback,
            // link-local, blocked-suffix, or otherwise refused destination
            // must be rejected at the rewrite instead of admitted through it.
            let revalidated = SsrfPolicy::validate_url(parsed.as_str(), self.allow_private)
                .map_err(|error| sanitize_url_error(error, trimmed))?;
            parsed = revalidated;
        }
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
        self.validate_domain(&url)
            .map_err(|error| sanitize_url_error(error, raw))?;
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
    /// overlapping secrets - one value covering the tail of another - can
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
    /// overlapping secrets - one value covering the tail of another - leak
    /// the uncovered remainder, which the single-pass merger makes
    /// impossible.
    ///
    /// The collected spans cover the complete secret surface of both scopes
    /// before they are collapsed into the merged lookup scope: every stored
    /// value from either scope - including a persistent value shadowed by a
    /// `<KEY>_FILE` mount, because [`SecretScope::redaction_values`] returns
    /// both - plus their percent-encoded and base64-encoded variants. When
    /// either scope permits the process-environment fallback, the current
    /// values of the well-known environment secret keys and their variants
    /// are included as well, so overlapping fallback secrets and encoded
    /// variants are also covered completely in the one merged pass.
    #[must_use]
    pub fn redact_with_scope(&self, input: &str, scope: &SecretScope) -> String {
        self.redact_with_scope_and_env(input, scope, |key| std::env::var(key).ok(), true)
    }

    /// Redact an in-flight stream with the configured and invocation scopes.
    ///
    /// Mirrors [`Self::redact_with_scope`] except that an unclosed private-key
    /// PEM block is retained instead of being redacted, so capture-window
    /// trimming can strip a truncated block back to its `-----BEGIN` marker
    /// and a final one-shot pass redacts whatever survives the cut intact.
    pub(crate) fn redact_streaming_with_scope(&self, input: &str, scope: &SecretScope) -> String {
        self.redact_with_scope_and_env(input, scope, |key| std::env::var(key).ok(), false)
    }

    /// Overlap-safe scope redaction with an injectable process-environment
    /// lookup, so the fallback-key path stays deterministically testable.
    ///
    /// `redact_incomplete_pem` selects the one-shot redaction surface
    /// ([`Redactor::redact_text`]) when set and the streaming surface
    /// ([`Redactor::redact_streaming_text`]), which retains unclosed PEM
    /// blocks, when unset.
    fn redact_with_scope_and_env<F>(
        &self,
        input: &str,
        scope: &SecretScope,
        env: F,
        redact_incomplete_pem: bool,
    ) -> String
    where
        F: Fn(&str) -> Option<String>,
    {
        let redact = |text: &str, scope: &SecretScope| {
            if redact_incomplete_pem {
                Redactor::redact_text(text, Some(scope))
            } else {
                Redactor::redact_streaming_text(text, Some(scope))
            }
        };
        let values = self.combined_secret_values_with_env(scope, &env);
        let Some(configured) = self.secrets.as_deref() else {
            let merged_spans = redact_overlapping_secret_values(input, &values);
            return redact(&merged_spans, scope);
        };
        // The base is whichever scope keeps the process-environment fallback
        // active (fallback keys consult the same process environment for both
        // scopes); the other scope's effective values are merged into it for
        // the final [`Redactor`] pass. The overlap-safe value collection above
        // deliberately reads both original scopes instead, so a persistent
        // value shadowed by a `<KEY>_FILE` mount in either scope still
        // participates and cannot leak an uncovered prefix.
        let (base, other) = if scope.allows_process_env_fallback() {
            (scope, configured)
        } else {
            (configured, scope)
        };
        let merged = merge_redaction_scopes(base, other);
        let merged_spans = redact_overlapping_secret_values(input, &values);
        redact(&merged_spans, &merged)
    }

    /// Collect every distinct secret value the combined configured and
    /// invocation redaction surface covers, matching [`Self::redact_with_scope`]
    /// exactly.
    ///
    /// The result contains the values of both scopes - including persistent
    /// values shadowed by a `<KEY>_FILE` mount - with their percent-encoded and
    /// base64-encoded variants, plus the process-environment fallback values
    /// when either scope permits that fallback. Truncation uses this complete
    /// surface so a configured-only secret that is longer than the read
    /// lookahead moves the cut left before any partial prefix can be exposed.
    #[must_use]
    pub(crate) fn combined_secret_values(&self, invocation: &SecretScope) -> Vec<String> {
        self.combined_secret_values_with_env(invocation, |key| std::env::var(key).ok())
    }

    /// [`Self::combined_secret_values`] with an injectable process-environment
    /// lookup, shared with [`Self::redact_with_scope_and_env`] so both use the
    /// exact same combined surface.
    fn combined_secret_values_with_env<F>(&self, invocation: &SecretScope, env: F) -> Vec<String>
    where
        F: Fn(&str) -> Option<String>,
    {
        match self.secrets.as_deref() {
            Some(configured) => collect_secret_values_from_scopes(&[configured, invocation], env),
            None => collect_scope_secret_values(invocation, env),
        }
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

/// Redact a result carrying a captured screenshot without blocking an async
/// worker.
///
/// Deciding whether an image qualifies for the exemption walks the whole
/// image: the base64 payload is decoded, every chunk gets a checksum, and the
/// compressed stream is decoded in full. For a multi-megabyte screenshot that
/// is far too long to run on a runtime worker, which also drives every other
/// connection, so the work moves to the blocking pool. If the pool cannot run
/// it, the result is still redacted, just without the image exemption.
pub(crate) async fn redact_screenshot_result(
    redactor: VaultPreviewRedactor,
    value: Value,
    secrets: &SecretScope,
) -> Value {
    let shared = Arc::new(value);
    let scope = secrets.clone();
    let offloaded = {
        let value = Arc::clone(&shared);
        let offload_redactor = redactor.clone();
        tokio::task::spawn_blocking(move || {
            offload_redactor.redact_json_with_scope_exempt_image(&value, &scope)
        })
        .await
    };
    match offloaded {
        Ok(redacted) => redacted,
        Err(error) => {
            tracing::debug!(
                %error,
                "screenshot redaction could not run off the worker; redacting without the image exemption"
            );
            redactor.redact_json_with_scope(&shared, secrets)
        }
    }
}

/// Merge `other` into a clone of `base` for the final [`Redactor`] pass.
///
/// Effective keyed values are retained first, then every value exposed by
/// [`SecretScope::redaction_values`] is retained as well. The latter includes
/// persistent values shadowed by a `<KEY>_FILE` mount, which `get(key)` hides
/// but [`SecretScope::redact`] still substitutes.
fn merge_redaction_scopes(base: &SecretScope, other: &SecretScope) -> SecretScope {
    let mut merged = base.clone();
    for key in other.keys() {
        if let Some(value) = other.get(&key) {
            retain_merged_secret(&mut merged, &key, value.as_str());
        }
    }
    for value in other.redaction_values() {
        retain_merged_secret_value(&mut merged, value.as_str());
    }
    merged
}

/// Retain one non-base scope secret in the merged substitution scope.
///
/// A key whose base-scope value differs keeps that base value and stores the
/// other scope's value under a synthetic key, so both are redacted. Identical
/// values are never inserted twice, either under the requested key or under a
/// second synthetic key.
fn retain_merged_secret(merged: &mut SecretScope, key: &str, value: &str) {
    match merged.get(key) {
        Some(existing) if existing.as_str() == value => return,
        None => {
            merged.set(key, value).ok();
            return;
        }
        Some(_) => {}
    }
    retain_merged_secret_value(merged, value);
}

/// Retain a value that has no stable source key in the merged scope.
///
/// Values already present through any redaction entry are skipped, so a
/// shadowed persistent value cannot generate a duplicate synthetic entry when
/// its file-backed replacement is already present.
fn retain_merged_secret_value(merged: &mut SecretScope, value: &str) {
    if merged
        .redaction_values()
        .iter()
        .any(|existing| existing.as_str() == value)
    {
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

/// Insert one secret value and its encoded variants into the overlap-safe
/// substitution surface, skipping values shorter than the scope redaction
/// threshold. The ordered set deduplicates variants in `O(log N)` per insert.
fn push_span_secret_value(values: &mut BTreeSet<String>, value: &str) {
    if value.len() < MIN_SPAN_REDACTED_SECRET_BYTES {
        return;
    }
    values.extend(secret_redaction_variants(value));
}

/// Collect every distinct secret value that [`SecretScope::redact`] would
/// substitute across `scopes`, so the overlap-safe single-pass merger covers
/// the exact same secret surface.
///
/// Stored values - including persistent values shadowed by a `<KEY>_FILE`
/// mount, via [`SecretScope::redaction_values`] - and their percent-encoded
/// and base64-encoded variants are always included. When any scope permits
/// the process-environment fallback, the current values of
/// [`PROCESS_ENV_FALLBACK_SECRET_KEYS`] (consulted through `env`) are
/// included with their variants as well, so an invocation secret overlapping
/// a process-env fallback secret - or overlapping encoded variants - is
/// covered completely by one merged interval pass with zero leaked remainder.
fn collect_secret_values_from_scopes<F>(scopes: &[&SecretScope], env: F) -> Vec<String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut values: BTreeSet<String> = BTreeSet::new();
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
    values.into_iter().collect()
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
/// occurrences coalesced into maximal match clusters during the scan itself -
/// including every self-overlapping occurrence - so a value that matches at
/// nearly every byte offset contributes one bounded interval per cluster
/// instead of one span per offset. The clusters of all values are then merged
/// left to right, so secrets that partially overlap, or a secret overlapping
/// its own repeated tail - where sequential per-value `replace` passes would
/// replace one value first and leak the uncovered remainder of another - are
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

/// Largest decompressed image accepted for the screenshot exemption.
///
/// A full-page capture of the largest frame the capture expression allows
/// (4096 by 8192 CSS pixels) needs about 134 MiB at four bytes per pixel.
/// Twice that leaves room for high-density frames, while a 64-megapixel
/// 16-bit frame, which decompresses to 512 MiB, is refused before any of its
/// image data is read.
const PNG_MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

fn is_screenshot_field(key: &str) -> bool {
    key == "image_base64"
}

/// Return `true` only when the entire value is strictly valid standard base64
/// that decodes to one complete, well-formed PNG ending at its `IEND` chunk
/// with no trailing bytes. A bare PNG signature, prefix matches, appended
/// text, secrets, or any other non-image payload never qualify and fall back
/// to normal redaction.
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
    let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(bytes) else {
        return false;
    };
    is_complete_png(&decoded)
}

/// Build the standard reflected IEEE CRC-32 lookup table
/// (`0xEDB8_8320` polynomial) at compile time.
#[allow(clippy::cast_possible_truncation, clippy::indexing_slicing)]
const fn build_png_crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut index = 0_usize;
    while index < table.len() {
        let mut crc = index as u32;
        let mut bit = 0_u8;
        while bit < 8 {
            crc = if crc & 1 == 0 {
                crc >> 1
            } else {
                (crc >> 1) ^ 0xEDB8_8320
            };
            bit += 1;
        }
        table[index] = crc;
        index += 1;
    }
    table
}

/// Precomputed CRC-32 lookup table shared by every PNG chunk validation.
const PNG_CRC32_TABLE: [u32; 256] = build_png_crc32_table();

/// Standard IEEE CRC-32 (reflected `0xEDB8_8320` polynomial) over the
/// concatenation of `prefix` and `suffix`, as stored in PNG chunk trailers.
fn png_crc32(prefix: &[u8], suffix: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in prefix.iter().chain(suffix) {
        let index = usize::try_from((crc ^ u32::from(byte)) & 0xFF).unwrap_or(0);
        crc = (crc >> 8) ^ PNG_CRC32_TABLE.get(index).copied().unwrap_or(0);
    }
    !crc
}

/// Validate the 13-byte `IHDR` payload against the PNG specification.
///
/// Dimensions must be non-zero, at most 16,384 on either axis, and no more
/// than 64 million pixels total. The color type and bit depth pair, compression
/// method, filter method, and interlace method are all checked exactly.
fn png_ihdr_is_valid(data: &[u8]) -> bool {
    if data.len() != 13 {
        return false;
    }
    let Some(width) = data
        .get(0..4)
        .and_then(|value| <[u8; 4]>::try_from(value).ok())
        .map(u32::from_be_bytes)
    else {
        return false;
    };
    let Some(height) = data
        .get(4..8)
        .and_then(|value| <[u8; 4]>::try_from(value).ok())
        .map(u32::from_be_bytes)
    else {
        return false;
    };
    if width == 0
        || height == 0
        || width > 16_384
        || height > 16_384
        || u64::from(width).saturating_mul(u64::from(height)) > 64_000_000
    {
        return false;
    }
    let (Some(&bit_depth), Some(&color_type), Some(&compression), Some(&filter), Some(&interlace)) = (
        data.get(8),
        data.get(9),
        data.get(10),
        data.get(11),
        data.get(12),
    ) else {
        return false;
    };
    let valid_depth = match color_type {
        0 => matches!(bit_depth, 1 | 2 | 4 | 8 | 16),
        2 | 4 | 6 => matches!(bit_depth, 8 | 16),
        3 => matches!(bit_depth, 1 | 2 | 4 | 8),
        _ => false,
    };
    valid_depth && compression == 0 && filter == 0 && interlace <= 1
}

/// Bits per pixel for one `IHDR` color-type and bit-depth pair, following
/// the PNG specification's channel counts. Returns `None` for invalid pairs.
fn png_bits_per_pixel(color_type: u8, bit_depth: u8) -> Option<u64> {
    let depth = u64::from(bit_depth);
    match color_type {
        0 | 3 => Some(depth),
        2 => depth.checked_mul(3),
        4 => depth.checked_mul(2),
        6 => depth.checked_mul(4),
        _ => None,
    }
}

/// Exact decompressed `IDAT` byte count the `IHDR` dimensions require: one
/// filter byte plus `ceil(width * bits_per_pixel / 8)` bytes per scanline,
/// summed over the seven Adam7 passes for interlaced images. Returns `0`
/// for malformed `IHDR` payloads, which fails every stream check closed.
fn png_expected_decompressed_len(ihdr: &[u8]) -> u64 {
    let Some(width) = ihdr
        .get(0..4)
        .and_then(|value| <[u8; 4]>::try_from(value).ok())
        .map(u32::from_be_bytes)
    else {
        return 0;
    };
    let Some(height) = ihdr
        .get(4..8)
        .and_then(|value| <[u8; 4]>::try_from(value).ok())
        .map(u32::from_be_bytes)
    else {
        return 0;
    };
    let (Some(&bit_depth), Some(&color_type), Some(&interlace)) =
        (ihdr.get(8), ihdr.get(9), ihdr.get(12))
    else {
        return 0;
    };
    let Some(bits_per_pixel) = png_bits_per_pixel(color_type, bit_depth) else {
        return 0;
    };
    let scanline_bytes = |pass_width: u64| {
        1_u64.saturating_add(pass_width.saturating_mul(bits_per_pixel).saturating_add(7) / 8)
    };
    if interlace == 0 {
        return u64::from(height).saturating_mul(scanline_bytes(u64::from(width)));
    }
    // Adam7 pass origins and steps (PNG specification on interlacing): each
    // pass contributes `ceil((dimension - origin) / step)` scanlines of its
    // own width, and every pass contributes its per-scanline filter byte.
    let mut total = 0_u64;
    for (x0, y0, dx, dy) in [
        (0_u32, 0_u32, 8_u32, 8_u32),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ] {
        let pass_width = if width > x0 {
            u64::from(width - x0).div_ceil(u64::from(dx))
        } else {
            0
        };
        let pass_height = if height > y0 {
            u64::from(height - y0).div_ceil(u64::from(dy))
        } else {
            0
        };
        total = total.saturating_add(pass_height.saturating_mul(scanline_bytes(pass_width)));
    }
    total
}

/// Validate the RFC 1950 zlib header at the start of the concatenated `IDAT`
/// payload and require room for the header plus the four-byte Adler-32 trailer.
fn png_idat_zlib_header_is_valid(idat: &[u8]) -> bool {
    if idat.len() < 6 {
        return false;
    }
    let (Some(&cmf), Some(&flg)) = (idat.first(), idat.get(1)) else {
        return false;
    };
    let compression_method = cmf & 0x0F;
    let window_bits = cmf >> 4;
    let preset_dictionary = flg & 0x20;
    let check = u16::from(cmf) * 256 + u16::from(flg);
    compression_method == 8
        && window_bits <= 7
        && check.is_multiple_of(31)
        && preset_dictionary == 0
}

/// RFC 1951 sliding-window size in bytes; every match distance must stay
/// within it.
const DEFLATE_WINDOW_BYTES: usize = 32_768;

/// Maximum number of bits in one RFC 1951 Huffman code.
const DEFLATE_MAX_CODE_BITS: usize = 15;

/// Length bases and extra-bit counts for RFC 1951 length symbols 257-285.
const DEFLATE_LENGTH_BASES: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const DEFLATE_LENGTH_EXTRA_BITS: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

/// Distance bases and extra-bit counts for RFC 1951 distance symbols 0-29.
const DEFLATE_DISTANCE_BASES: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEFLATE_DISTANCE_EXTRA_BITS: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Order in which the dynamic-block header transmits the code-length
/// alphabet's own code lengths (RFC 1951 section 3.2.7).
const DEFLATE_CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// RFC 1951 bit reader over one fixed slice: bits are consumed
/// least-significant first within each byte, and Huffman codes arrive
/// most-significant bit first.
struct DeflateBitReader<'a> {
    data: &'a [u8],
    /// Index of the byte currently being consumed.
    byte: usize,
    /// Bits already consumed from the current byte.
    bit: u8,
}

impl<'a> DeflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte: 0,
            bit: 0,
        }
    }

    /// Consume one bit, returning `None` when the data is exhausted.
    fn read_bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.byte)?;
        let bit = u32::from((byte >> self.bit) & 1);
        self.bit += 1;
        if self.bit == 8 {
            self.bit = 0;
            self.byte = self.byte.saturating_add(1);
        }
        Some(bit)
    }

    /// Consume `count` bits as one little-endian unsigned value.
    fn read_bits(&mut self, count: u8) -> Option<u32> {
        let mut value = 0_u32;
        for index in 0..u32::from(count) {
            value |= self.read_bit()? << index;
        }
        Some(value)
    }

    /// Discard the remaining bits of the current partially consumed byte.
    fn align_to_byte(&mut self) {
        if self.bit != 0 {
            self.bit = 0;
            self.byte = self.byte.saturating_add(1);
        }
    }

    /// Consume one whole byte after alignment, `None` at the end of data.
    fn read_aligned_byte(&mut self) -> Option<u8> {
        self.align_to_byte();
        let byte = *self.data.get(self.byte)?;
        self.byte = self.byte.saturating_add(1);
        Some(byte)
    }

    /// Number of bits consumed so far, including the partially read byte.
    fn consumed_bits(&self) -> usize {
        self.byte
            .saturating_mul(8)
            .saturating_add(usize::from(self.bit))
    }
}

/// One canonical Huffman decoding table built from per-symbol code lengths
/// (RFC 1951 section 3.2.2), stored as per-length code counts plus the
/// symbols in canonical order - the layout `puff.c` uses.
struct DeflateHuffman {
    counts: [u16; DEFLATE_MAX_CODE_BITS + 1],
    symbols: Vec<u16>,
}

impl DeflateHuffman {
    /// Build a table from per-symbol code lengths, rejecting over-subscribed
    /// code sets outright. Incomplete sets are rejected as well, except for
    /// the degenerate single-bit tables zlib and `puff.c` accept for the
    /// literal and distance alphabets; an all-zero length list builds an
    /// empty table whose decode always fails instead of rejecting the build.
    fn from_lengths(lengths: &[u8], allow_single_bit_incomplete: bool) -> Option<Self> {
        let mut counts = [0_u16; DEFLATE_MAX_CODE_BITS + 1];
        for &code_length in lengths {
            let code_length = usize::from(code_length);
            if code_length > DEFLATE_MAX_CODE_BITS {
                return None;
            }
            counts[code_length] = counts[code_length].saturating_add(1);
        }
        if usize::from(counts[0]) == lengths.len() {
            return Some(Self {
                counts,
                symbols: Vec::new(),
            });
        }
        // Kraft-sum walk: a negative remainder means over-subscription and a
        // positive one an incomplete set, legal only when every code is at
        // most one bit long.
        let mut remaining = 1_i64;
        for &count in counts.iter().take(DEFLATE_MAX_CODE_BITS + 1).skip(1) {
            remaining = remaining.checked_mul(2)?.checked_sub(i64::from(count))?;
            if remaining < 0 {
                return None;
            }
        }
        if remaining > 0
            && (!allow_single_bit_incomplete || lengths.iter().any(|&length| length > 1))
        {
            return None;
        }
        let mut offsets = [0_usize; DEFLATE_MAX_CODE_BITS + 2];
        for code_length in 1..=DEFLATE_MAX_CODE_BITS {
            offsets[code_length + 1] =
                offsets[code_length].saturating_add(usize::from(counts[code_length]));
        }
        let mut symbols = vec![0_u16; offsets[DEFLATE_MAX_CODE_BITS + 1]];
        for (symbol_index, &code_length) in lengths.iter().enumerate() {
            if code_length == 0 {
                continue;
            }
            let position = offsets[usize::from(code_length)];
            if let Some(target) = symbols.get_mut(position) {
                *target = u16::try_from(symbol_index).ok()?;
            }
            offsets[usize::from(code_length)] = position.saturating_add(1);
        }
        Some(Self { counts, symbols })
    }

    /// Decode one symbol from `reader`, consuming bits most-significant
    /// first until the accumulated code falls inside this table's canonical
    /// prefix set. Returns `None` on bit exhaustion, an empty table, or a
    /// code longer than any assigned length.
    fn decode(&self, reader: &mut DeflateBitReader<'_>) -> Option<u16> {
        let mut code = 0_u32;
        let mut first = 0_u32;
        let mut index = 0_usize;
        for length in 1..=DEFLATE_MAX_CODE_BITS {
            code |= reader.read_bit()?;
            let count = u32::from(self.counts[length]);
            if code < first + count {
                let offset = usize::try_from(code - first).ok()?;
                return self.symbols.get(index + offset).copied();
            }
            index = index.saturating_add(usize::from(self.counts[length]));
            first = (first + count) * 2;
            code *= 2;
        }
        None
    }
}

/// Running output state of one DEFLATE decode: the Adler-32 accumulators,
/// the 32 KiB match window, and the count of bytes produced so far.
struct DeflateOutput {
    window: Vec<u8>,
    /// Write position inside the window, always below its length.
    cursor: usize,
    adler_a: u32,
    adler_b: u32,
    produced: u64,
    expected: u64,
}

impl DeflateOutput {
    fn new(expected: u64) -> Self {
        Self {
            window: vec![0_u8; DEFLATE_WINDOW_BYTES],
            cursor: 0,
            adler_a: 1,
            adler_b: 0,
            produced: 0,
            expected,
        }
    }

    /// Record one output byte in the match window and both Adler-32
    /// accumulators, refusing to exceed the expected decompressed length.
    fn push_byte(&mut self, byte: u8) -> bool {
        if self.produced >= self.expected {
            return false;
        }
        let Some(slot) = self.window.get_mut(self.cursor) else {
            return false;
        };
        *slot = byte;
        self.adler_a = (self.adler_a + u32::from(byte)) % 65521;
        self.adler_b = (self.adler_b + self.adler_a) % 65521;
        self.produced = self.produced.saturating_add(1);
        self.cursor += 1;
        if self.cursor == DEFLATE_WINDOW_BYTES {
            self.cursor = 0;
        }
        true
    }

    /// Copy `length` bytes from `distance` bytes back (RFC 1951 sliding
    /// window), refusing distances beyond the window or the bytes produced
    /// so far, and outputs past the expected length. The window keeps only
    /// the most recent 32 KiB so arbitrarily large images are validated in
    /// bounded memory.
    fn copy_match(&mut self, distance: u32, length: u16) -> bool {
        let Ok(distance) = usize::try_from(distance) else {
            return false;
        };
        if distance == 0 || distance > DEFLATE_WINDOW_BYTES {
            return false;
        }
        if u64::try_from(distance).unwrap_or(u64::MAX) > self.produced {
            return false;
        }
        for _ in 0..usize::from(length) {
            let source = (self.cursor + DEFLATE_WINDOW_BYTES - distance) % DEFLATE_WINDOW_BYTES;
            let Some(&byte) = self.window.get(source) else {
                return false;
            };
            if !self.push_byte(byte) {
                return false;
            }
        }
        true
    }
}

/// Build the fixed-Huffman code tables of RFC 1951 section 3.2.6: 288
/// literal/length codes and 32 distance codes of the stated lengths.
fn fixed_deflate_tables() -> Option<(DeflateHuffman, DeflateHuffman)> {
    let mut literal_lengths = [0_u8; 288];
    for (symbol, length) in literal_lengths.iter_mut().enumerate() {
        *length = match symbol {
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let distance_lengths = [5_u8; 32];
    Some((
        DeflateHuffman::from_lengths(&literal_lengths, false)?,
        DeflateHuffman::from_lengths(&distance_lengths, false)?,
    ))
}

/// Parse the dynamic-block header of RFC 1951 section 3.2.7: the code-length
/// alphabet with its Huffman table, then the literal/length and distance
/// code lengths it encodes (including the repeat codes 16, 17, and 18).
fn dynamic_deflate_tables(
    reader: &mut DeflateBitReader<'_>,
) -> Option<(DeflateHuffman, DeflateHuffman)> {
    let literal_count = usize::try_from(reader.read_bits(5)?).ok()? + 257;
    let distance_count = usize::try_from(reader.read_bits(5)?).ok()? + 1;
    let code_length_count = usize::try_from(reader.read_bits(4)?).ok()? + 4;
    if literal_count > 286 || distance_count > 30 {
        return None;
    }
    let mut code_length_lengths = [0_u8; 19];
    for &index in DEFLATE_CODE_LENGTH_ORDER.iter().take(code_length_count) {
        let symbol_length = u8::try_from(reader.read_bits(3)?).ok()?;
        *code_length_lengths.get_mut(index)? = symbol_length;
    }
    let code_length_table = DeflateHuffman::from_lengths(&code_length_lengths, false)?;
    let mut lengths: Vec<u8> = Vec::with_capacity(literal_count + distance_count);
    while lengths.len() < literal_count + distance_count {
        let symbol = code_length_table.decode(reader)?;
        match symbol {
            0..=15 => lengths.push(u8::try_from(symbol).ok()?),
            16 => {
                let previous = *lengths.last()?;
                let repeat = 3 + usize::try_from(reader.read_bits(2)?).ok()?;
                for _ in 0..repeat {
                    lengths.push(previous);
                }
            }
            17 => {
                let repeat = 3 + usize::try_from(reader.read_bits(3)?).ok()?;
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            18 => {
                let repeat = 11 + usize::try_from(reader.read_bits(7)?).ok()?;
                lengths.extend(std::iter::repeat_n(0, repeat));
            }
            _ => return None,
        }
    }
    if lengths.len() != literal_count + distance_count {
        return None;
    }
    Some((
        DeflateHuffman::from_lengths(lengths.get(..literal_count)?, true)?,
        DeflateHuffman::from_lengths(lengths.get(literal_count..)?, true)?,
    ))
}

/// Decode one stored (uncompressed) RFC 1951 block: align to a byte
/// boundary, verify `LEN` against the one's complement of `NLEN`, then emit
/// the literal bytes.
fn decode_deflate_stored_block(
    reader: &mut DeflateBitReader<'_>,
    output: &mut DeflateOutput,
) -> bool {
    let mut header = [0_u8; 4];
    for byte in &mut header {
        let Some(value) = reader.read_aligned_byte() else {
            return false;
        };
        *byte = value;
    }
    let [len_lo, len_hi, nlen_lo, nlen_hi] = header;
    let length = u16::from(len_lo) | (u16::from(len_hi) << 8);
    let complement = u16::from(nlen_lo) | (u16::from(nlen_hi) << 8);
    if length != !complement {
        return false;
    }
    for _ in 0..usize::from(length) {
        let Some(byte) = reader.read_aligned_byte() else {
            return false;
        };
        if !output.push_byte(byte) {
            return false;
        }
    }
    true
}

/// Decode the symbols of one compressed (fixed or dynamic) block - RFC 1951
/// section 3.2.5 - until its end-of-block marker, verifying every length and
/// distance symbol against the tables and every match against the window
/// and the expected output bound.
fn decode_deflate_symbols(
    literal_table: &DeflateHuffman,
    distance_table: &DeflateHuffman,
    reader: &mut DeflateBitReader<'_>,
    output: &mut DeflateOutput,
) -> bool {
    loop {
        let Some(symbol) = literal_table.decode(reader) else {
            return false;
        };
        if symbol < 256 {
            let Some(byte) = u8::try_from(symbol).ok() else {
                return false;
            };
            if !output.push_byte(byte) {
                return false;
            }
            continue;
        }
        if symbol == 256 {
            return true;
        }
        let Some(length_offset) = symbol.checked_sub(257) else {
            return false;
        };
        let length_index = usize::from(length_offset);
        let (Some(&length_base), Some(&length_extra)) = (
            DEFLATE_LENGTH_BASES.get(length_index),
            DEFLATE_LENGTH_EXTRA_BITS.get(length_index),
        ) else {
            return false;
        };
        let Some(extra) = reader.read_bits(length_extra) else {
            return false;
        };
        let Some(extra_length) = u16::try_from(extra).ok() else {
            return false;
        };
        let Some(length) = length_base.checked_add(extra_length) else {
            return false;
        };
        let Some(distance_symbol) = distance_table.decode(reader) else {
            return false;
        };
        let distance_index = usize::from(distance_symbol);
        let (Some(&distance_base), Some(&distance_extra)) = (
            DEFLATE_DISTANCE_BASES.get(distance_index),
            DEFLATE_DISTANCE_EXTRA_BITS.get(distance_index),
        ) else {
            return false;
        };
        let Some(extra_distance) = reader.read_bits(distance_extra) else {
            return false;
        };
        let Some(distance) = u32::from(distance_base).checked_add(extra_distance) else {
            return false;
        };
        if !output.copy_match(distance, length) {
            return false;
        }
    }
}

/// Validate the concatenated `IDAT` payload as one complete RFC 1950 zlib
/// stream whose DEFLATE data decompresses to exactly `expected_output_len`
/// bytes.
///
/// The two-byte header is checked first
/// ([`png_idat_zlib_header_is_valid`]); the RFC 1951 block stream is then
/// decoded in full - stored, fixed, and dynamic Huffman blocks alike - with
/// every match distance verified against the 32 KiB window, every output
/// byte folded into Adler-32, the output bounded by `expected_output_len`,
/// and the stream accepted only when the final block ends at exactly that
/// length with no bytes left before the big-endian Adler-32 trailer and a
/// matching trailer value. A payload that merely prefixes a valid zlib
/// header to arbitrary secret bytes cannot satisfy the block structure, the
/// exact scanline size, and the checksum at once, so forged `IDAT` data
/// cannot keep the screenshot redaction exemption.
fn png_idat_zlib_stream_is_valid(idat: &[u8], expected_output_len: u64) -> bool {
    if !png_idat_zlib_header_is_valid(idat) {
        return false;
    }
    // Two header bytes, at least one byte of DEFLATE data, four trailer
    // bytes.
    let Some(trailer_start) = idat.len().checked_sub(4) else {
        return false;
    };
    if trailer_start <= 2 {
        return false;
    }
    let Some(deflate) = idat.get(2..trailer_start) else {
        return false;
    };
    let Some(trailer) = idat.get(trailer_start..) else {
        return false;
    };
    let Some(trailer_bytes) = <[u8; 4]>::try_from(trailer).ok() else {
        return false;
    };
    let stored_adler = u32::from_be_bytes(trailer_bytes);
    let Some((fixed_literal, fixed_distance)) = fixed_deflate_tables() else {
        return false;
    };
    let mut reader = DeflateBitReader::new(deflate);
    let mut output = DeflateOutput::new(expected_output_len);
    let mut final_block_seen = false;
    while !final_block_seen {
        let Some(block_final) = reader.read_bit() else {
            return false;
        };
        let Some(block_type) = reader.read_bits(2) else {
            return false;
        };
        match block_type {
            0 => {
                if !decode_deflate_stored_block(&mut reader, &mut output) {
                    return false;
                }
            }
            1 => {
                if !decode_deflate_symbols(
                    &fixed_literal,
                    &fixed_distance,
                    &mut reader,
                    &mut output,
                ) {
                    return false;
                }
            }
            2 => {
                let Some((literal_table, distance_table)) = dynamic_deflate_tables(&mut reader)
                else {
                    return false;
                };
                if !decode_deflate_symbols(
                    &literal_table,
                    &distance_table,
                    &mut reader,
                    &mut output,
                ) {
                    return false;
                }
            }
            _ => return false,
        }
        final_block_seen = block_final == 1;
    }
    if output.produced != expected_output_len {
        return false;
    }
    let adler = (output.adler_b << 16) | output.adler_a;
    if adler != stored_adler {
        return false;
    }
    // The final block must end exactly at the Adler-32 trailer: bytes left
    // between the last DEFLATE bit and the trailer are malformed padding.
    if reader.consumed_bits().div_ceil(8) != deflate.len() {
        return false;
    }
    true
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

/// Structural validation of a complete PNG image: the 8-byte signature, a
/// first 13-byte `IHDR` with valid dimensions and color/bit-depth fields, only
/// rendering-critical or safe non-text ancillary chunk types, each permitted
/// chunk at its exact PNG-specification payload bound, each singleton chunk
/// type at most once, at least one non-empty `IDAT` whose concatenation is a
/// complete RFC 1950 zlib stream decoding to exactly the scanline size the
/// `IHDR` dimensions require (see [`png_idat_zlib_stream_is_valid`]),
/// consecutive `IDAT` chunks, a correct trailing CRC-32 over
/// `chunk_type || chunk_data` for every chunk, and an exact end at a
/// zero-length `IEND` with no trailing bytes.
/// One structurally parsed PNG chunk whose length and CRC-32 are valid.
#[allow(clippy::struct_field_names)]
struct PngChunk<'a> {
    chunk_type: &'a [u8],
    chunk_data: &'a [u8],
    chunk_length: usize,
    chunk_end: usize,
}

/// Parse one chunk at `offset` and validate its alphabetic type, bounded
/// length, trailing bytes, and CRC-32 over `chunk_type || chunk_data`.
fn parse_png_chunk(bytes: &[u8], offset: usize) -> Option<PngChunk<'_>> {
    let header = bytes.get(offset..offset.checked_add(8)?)?;
    let length_bytes = header.get(0..4)?;
    let length_bytes = <[u8; 4]>::try_from(length_bytes).ok()?;
    let chunk_length = usize::try_from(u32::from_be_bytes(length_bytes)).ok()?;
    let chunk_type = header.get(4..8)?;
    if !chunk_type.iter().all(u8::is_ascii_alphabetic) {
        return None;
    }
    let data_end = offset.checked_add(8)?.checked_add(chunk_length)?;
    let chunk_end = data_end.checked_add(4)?;
    let stored_crc = bytes.get(data_end..chunk_end)?;
    let stored_crc = <[u8; 4]>::try_from(stored_crc).ok()?;
    let chunk_data = bytes.get(offset.checked_add(8)?..data_end)?;
    if png_crc32(chunk_type, chunk_data) != u32::from_be_bytes(stored_crc) {
        return None;
    }
    Some(PngChunk {
        chunk_type,
        chunk_data,
        chunk_length,
        chunk_end,
    })
}

/// Validate the complete PNG chunk stream after the signature.
fn is_complete_png(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || !bytes.starts_with(PNG_SIGNATURE) {
        return false;
    }
    let Some(expected_ihdr_type) = PNG_IHDR_LENGTH_AND_TYPE.get(4..8) else {
        return false;
    };
    let mut offset = 8_usize;
    let mut seen_ihdr = false;
    let mut seen_idat = false;
    let mut seen_nonempty_idat = false;
    let mut seen_iend = false;
    let mut seen_singletons = BTreeSet::new();
    let mut idat = Vec::new();
    let mut expected_decompressed_len = 0_u64;
    while offset < bytes.len() {
        if seen_iend {
            return false;
        }
        let Some(chunk) = parse_png_chunk(bytes, offset) else {
            return false;
        };
        let PngChunk {
            chunk_type,
            chunk_data,
            chunk_length,
            chunk_end,
        } = chunk;
        if !seen_ihdr && (chunk_type != expected_ihdr_type || chunk_length != 13) {
            return false;
        }
        if seen_idat && chunk_type != b"IDAT" && chunk_type != b"IEND" {
            return false;
        }
        if !PNG_ALLOWED_CHUNK_TYPES
            .iter()
            .any(|allowed| allowed.as_slice() == chunk_type)
        {
            return false;
        }
        let Ok(chunk_type_array) = <[u8; 4]>::try_from(chunk_type) else {
            return false;
        };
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
        if chunk_type == b"IHDR" && !png_ihdr_is_valid(chunk_data) {
            return false;
        }
        if chunk_type == b"IHDR" {
            seen_ihdr = true;
            expected_decompressed_len = png_expected_decompressed_len(chunk_data);
            // The size the image expands to is known from its header alone,
            // so an oversized image is refused before any image data is
            // collected or decoded.
            if expected_decompressed_len == 0
                || expected_decompressed_len > PNG_MAX_DECOMPRESSED_BYTES
            {
                return false;
            }
        }
        if chunk_type == b"IDAT" {
            seen_idat = true;
            seen_nonempty_idat |= chunk_length > 0;
            idat.extend_from_slice(chunk_data);
        }
        if chunk_type == b"IEND" {
            if chunk_length != 0
                || chunk_end != bytes.len()
                || !seen_ihdr
                || !seen_nonempty_idat
                || !png_idat_zlib_header_is_valid(&idat)
                || !png_idat_zlib_stream_is_valid(&idat, expected_decompressed_len)
            {
                return false;
            }
            seen_iend = true;
        }
        offset = chunk_end;
    }
    seen_ihdr && seen_nonempty_idat && seen_iend
}

fn normalize_domain_rules<I, S>(domains: I) -> HermesResult<BTreeSet<String>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut normalized = BTreeSet::new();
    let mut raw_rules_seen = 0_usize;
    for raw in domains {
        // The raw-entry cap bounds the per-entry validation work for
        // duplicate-heavy input up front; the distinct-rule cap is enforced
        // after canonicalization below.
        raw_rules_seen = raw_rules_seen.saturating_add(1);
        if raw_rules_seen > MAX_RAW_DOMAIN_RULES {
            return Err(HermesError::Validation(format!(
                "browser domain policy accepts at most {MAX_RAW_DOMAIN_RULES} entries"
            )));
        }
        let candidate = raw.as_ref().trim().trim_end_matches('.');
        if candidate.is_empty()
            || candidate.len() > 253
            || candidate.contains(['/', '\\', '@', ':', '?', '#', '*'])
            || candidate
                .chars()
                .any(|character| character.is_whitespace() || character.is_control())
        {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': expected a hostname without scheme, port, path, wildcard, whitespace, control, or backslash characters",
                raw.as_ref()
            )));
        }
        let parsed = Url::parse(&format!("http://{candidate}/")).map_err(|error| {
            HermesError::Validation(format!(
                "invalid browser domain rule '{}': {error}",
                raw.as_ref()
            ))
        })?;
        if parsed.path() != "/"
            || parsed.query().is_some()
            || parsed.fragment().is_some()
            || parsed.port().is_some()
        {
            return Err(HermesError::Validation(format!(
                "invalid browser domain rule '{}': URL parsing introduced a path, query, fragment, or port",
                raw.as_ref()
            )));
        }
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
        let canonical = domain.trim_end_matches('.').to_ascii_lowercase();
        // Duplicates collapse into one rule, so the distinct-rule cap is
        // checked only when a rule would actually be inserted: repeated
        // entries never fail on their own and `MAX_DOMAIN_RULES` distinct
        // rules are accepted.
        if !normalized.contains(&canonical) && normalized.len() >= MAX_DOMAIN_RULES {
            return Err(HermesError::Validation(format!(
                "browser domain policy accepts at most {MAX_DOMAIN_RULES} rules"
            )));
        }
        normalized.insert(canonical);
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

    #[test]
    fn image_expanding_past_the_decompressed_bound_is_refused_from_its_header() {
        // 8000 by 8000 16-bit RGBA stays inside the pixel cap but expands to
        // 512 MiB; the header alone is enough to refuse it.
        let mut sixteen_bit = TINY_PNG_IHDR;
        sixteen_bit[0..4].copy_from_slice(&8_000_u32.to_be_bytes());
        sixteen_bit[4..8].copy_from_slice(&8_000_u32.to_be_bytes());
        sixteen_bit[8] = 16;
        sixteen_bit[9] = 6;
        assert!(png_ihdr_is_valid(&sixteen_bit));
        assert!(
            png_expected_decompressed_len(&sixteen_bit) > PNG_MAX_DECOMPRESSED_BYTES,
            "fixture must expand past the bound"
        );
        assert!(!is_complete_png(&png_with_ihdr(
            &sixteen_bit,
            TINY_PNG_IDAT
        )));

        // The same frame at 8 bits needs 256,000,000 bytes and passes the
        // bound; only its image data can then decide.
        let mut eight_bit = sixteen_bit;
        eight_bit[8] = 8;
        assert!(png_expected_decompressed_len(&eight_bit) <= PNG_MAX_DECOMPRESSED_BYTES);
    }

    fn dns_limits<'a>(
        slots: &'a Semaphore,
        threads: &Arc<AtomicUsize>,
        concurrency: usize,
    ) -> DnsLimits<'a> {
        DnsLimits {
            slots,
            threads: Arc::clone(threads),
            concurrency,
            slot_timeout: Duration::from_millis(500),
            lookup_timeout: Duration::from_millis(40),
        }
    }

    async fn wait_for_threads(threads: &AtomicUsize, expected: usize) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while threads.load(Ordering::SeqCst) != expected && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(threads.load(Ordering::SeqCst), expected);
    }

    #[tokio::test]
    async fn dns_slot_is_released_as_soon_as_the_caller_stops_waiting() {
        let slots = Semaphore::new(1);
        let threads = Arc::new(AtomicUsize::new(0));
        let parked = run_dns_lookup_on(
            dns_limits(&slots, &threads, 2),
            "browser",
            || -> HermesResult<()> {
                std::thread::sleep(Duration::from_millis(600));
                Ok(())
            },
        )
        .await;
        assert!(matches!(parked, Err(HermesError::Timeout(_))), "{parked:?}");
        // The slot is free at once while the thread is still parked, and the
        // thread stays reserved until it returns.
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(threads.load(Ordering::SeqCst), 1);
        let quick =
            run_dns_lookup_on(dns_limits(&slots, &threads, 2), "browser", || Ok(7_u8)).await;
        assert!(matches!(quick, Ok(7)), "{quick:?}");
        wait_for_threads(&threads, 0).await;
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn dns_lookups_fail_fast_once_as_many_threads_as_slots_are_parked() {
        let slots = Semaphore::new(1);
        let threads = Arc::new(AtomicUsize::new(0));
        let limits = dns_limits(&slots, &threads, 1);
        let parked = run_dns_lookup_on(limits.clone(), "browser", || -> HermesResult<()> {
            std::thread::sleep(Duration::from_millis(600));
            Ok(())
        })
        .await;
        assert!(matches!(parked, Err(HermesError::Timeout(_))));
        // No new lookup is started while one already outlived its caller.
        let refused = run_dns_lookup_on(limits.clone(), "browser", || Ok(7_u8)).await;
        assert!(
            matches!(&refused, Err(HermesError::Timeout(message)) if message.contains("overloaded")),
            "{refused:?}"
        );
        assert_eq!(slots.available_permits(), 1);
        wait_for_threads(&threads, 0).await;
        let recovered = run_dns_lookup_on(limits, "browser", || Ok(9_u8)).await;
        assert!(matches!(recovered, Ok(9)), "{recovered:?}");
    }

    #[tokio::test]
    async fn dns_lookup_slot_wait_times_out_when_every_slot_is_taken() {
        let slots = Semaphore::new(1);
        let threads = Arc::new(AtomicUsize::new(0));
        let held = slots.acquire().await.unwrap();
        let limits = DnsLimits {
            slot_timeout: Duration::from_millis(20),
            lookup_timeout: Duration::from_secs(5),
            ..dns_limits(&slots, &threads, 2)
        };
        let result = run_dns_lookup_on(limits, "browser", || Ok(1_u8)).await;
        assert!(
            matches!(&result, Err(HermesError::Timeout(message)) if message.contains("slot timed out")),
            "{result:?}"
        );
        drop(held);
        assert_eq!(threads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn dns_thread_reservation_never_exceeds_the_cap() {
        let threads = AtomicUsize::new(0);
        let reserved = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..1_000 {
                        if reserve_dns_thread(&threads, 4) {
                            reserved.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                });
            }
        });
        assert_eq!(reserved.load(Ordering::SeqCst), 4);
        assert_eq!(threads.load(Ordering::SeqCst), 4);
        assert!(!reserve_dns_thread(&threads, 4));
        assert!(reserve_dns_thread(&threads, 5));
        assert_eq!(threads.load(Ordering::SeqCst), 5);
    }

    #[tokio::test]
    async fn dns_live_threads_never_exceed_the_concurrency_cap() {
        // More slots than threads, so admission cannot lean on the semaphore.
        let slot_count = 16_usize;
        let concurrency = 3_usize;
        let callers = 24_usize;
        let slots = Semaphore::new(slot_count);
        let threads = Arc::new(AtomicUsize::new(0));
        let inside = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(AtomicUsize::new(0));
        let lookups: Vec<_> = (0..callers)
            .map(|_| {
                let limits = dns_limits(&slots, &threads, concurrency);
                let inside = Arc::clone(&inside);
                let peak = Arc::clone(&peak);
                let started = Arc::clone(&started);
                run_dns_lookup_on(limits, "browser", move || -> HermesResult<()> {
                    started.fetch_add(1, Ordering::SeqCst);
                    let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(80));
                    inside.fetch_sub(1, Ordering::SeqCst);
                    Ok(())
                })
            })
            .collect();
        let results = futures_util::future::join_all(lookups).await;

        // Every lookup outlives its caller. The threads those callers leave
        // behind stay reserved, so the callers that take their slots are
        // refused until a thread has actually finished, and no moment ever
        // holds more threads than the cap.
        let ran = started.load(Ordering::SeqCst);
        assert!(ran > 0, "no lookup ran");
        assert!(ran <= callers, "{ran} lookups ran");
        assert!(
            peak.load(Ordering::SeqCst) <= concurrency,
            "{} threads were inside the lookup at once",
            peak.load(Ordering::SeqCst)
        );
        assert_eq!(slots.available_permits(), slot_count);
        wait_for_threads(&threads, 0).await;
        let refused = results
            .iter()
            .filter(|result| {
                matches!(
                    result,
                    Err(HermesError::Timeout(message)) if message.contains("overloaded")
                )
            })
            .count();
        let timed_out = results
            .iter()
            .filter(|result| {
                matches!(
                    result,
                    Err(HermesError::Timeout(message)) if message.contains("resolution timed out")
                )
            })
            .count();
        assert_eq!(refused + timed_out, callers, "{results:?}");
        // The first callers hold every slot at once, and only `concurrency`
        // of them can be given a thread.
        assert!(
            refused >= slot_count - concurrency,
            "{refused} callers were refused"
        );
    }

    #[tokio::test]
    async fn dns_thread_left_behind_keeps_its_reservation_until_it_finishes() {
        let slots = Semaphore::new(4);
        let threads = Arc::new(AtomicUsize::new(0));
        let release = Arc::new(std::sync::Barrier::new(2));
        let limits = dns_limits(&slots, &threads, 1);
        let parked = {
            let release = Arc::clone(&release);
            run_dns_lookup_on(limits.clone(), "browser", move || -> HermesResult<()> {
                release.wait();
                Ok(())
            })
        }
        .await;
        assert!(matches!(parked, Err(HermesError::Timeout(_))), "{parked:?}");

        // The caller gave up while its thread is still parked, so the thread
        // keeps the only reservation and a new caller is refused.
        assert_eq!(threads.load(Ordering::SeqCst), 1);
        let refused = run_dns_lookup_on(limits, "browser", || Ok(1_u8)).await;
        assert!(
            matches!(&refused, Err(HermesError::Timeout(message)) if message.contains("overloaded")),
            "{refused:?}"
        );

        // The thread releases its reservation exactly once, when it finishes.
        release.wait();
        wait_for_threads(&threads, 0).await;
        assert_eq!(threads.load(Ordering::SeqCst), 0);
    }

    const TINY_PNG_IHDR: [u8; 13] = [
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x04, 0x00, 0x00, 0x00,
    ];
    const TINY_PNG_IDAT: &[u8] = &[
        0x78, 0xDA, 0x63, 0x64, 0x60, 0x00, 0x00, 0x00, 0x06, 0x00, 0x02,
    ];
    const VALID_TINY_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

    /// Stored-block RFC 1950 zlib stream decompressing to the 3 scanline
    /// bytes the 1x1 grayscale-plus-alpha `IHDR` above requires.
    const RIGHT_SIZE_STORED_IDAT: &[u8] = &[
        0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x02,
    ];

    /// Dynamic-Huffman RFC 1950 zlib stream for a non-interlaced 33x17
    /// 8-bit grayscale image, decompressing to exactly 578 scanline bytes.
    const NONINTERLACED_DYNAMIC_IDAT: &[u8] = &[
        0x78, 0xDA, 0x35, 0x51, 0x59, 0x16, 0xC4, 0x30, 0x08, 0x12, 0xF8, 0xF0, 0xFE, 0x27, 0xCE,
        0x00, 0x76, 0xBA, 0xBC, 0xA6, 0x51, 0x16, 0xC9, 0x08, 0xE3, 0x4B, 0xC3, 0x01, 0xE9, 0x27,
        0x0B, 0xDF, 0xF9, 0xC8, 0x05, 0xE4, 0x59, 0x60, 0x5D, 0x1E, 0xAE, 0x97, 0x4F, 0xD2, 0xEE,
        0x3C, 0x70, 0x0D, 0xD0, 0xA0, 0x2D, 0x2F, 0x48, 0x1A, 0x40, 0x21, 0x94, 0xFE, 0x94, 0xC7,
        0xC0, 0x2A, 0x98, 0xCB, 0x14, 0x9B, 0x0E, 0x73, 0xF8, 0x3F, 0xC0, 0x4A, 0xA7, 0x30, 0x05,
        0xBE, 0xB1, 0x81, 0x93, 0x63, 0x00, 0x88, 0x2D, 0xBA, 0xCC, 0x36, 0xBA, 0x50, 0x2A, 0x54,
        0xC7, 0xFA, 0x75, 0xC9, 0xAD, 0xBE, 0x84, 0x73, 0x1C, 0x5C, 0x30, 0x42, 0x36, 0x35, 0xE2,
        0xC7, 0x0A, 0xFF, 0xB8, 0xBF, 0x83, 0xA2, 0xDC, 0xD6, 0xE5, 0x69, 0xBB, 0xA5, 0x26, 0x8F,
        0x7E, 0x43, 0x74, 0xEB, 0xB9, 0x0C, 0xB4, 0xC1, 0xD3, 0x9E, 0xB3, 0x6D, 0x3C, 0xAF, 0x6A,
        0xA3, 0x8A, 0xD9, 0xE9, 0x5C, 0x15, 0x39, 0x3E, 0xCB, 0x6E, 0x27, 0xE6, 0x91, 0xD8, 0xDE,
        0xE8, 0xD3, 0x66, 0x2C, 0x3A, 0xC0, 0xCC, 0x50, 0x17, 0xE8, 0x80, 0xE7, 0xCE, 0xC9, 0x22,
        0x09, 0xC4, 0x11, 0xF0, 0xC6, 0x89, 0x09, 0xDE, 0x64, 0xCB, 0xDA, 0xC6, 0x66, 0x8E, 0x0D,
        0xD4, 0x96, 0x9A, 0x31, 0x92, 0x69, 0xC7, 0x5B, 0x7C, 0xC6, 0x2E, 0xF2, 0x69, 0xCD, 0xC0,
        0xD7, 0xB4, 0x13, 0xEB, 0x9D, 0x98, 0x72, 0x72, 0x7F, 0x69, 0x75, 0xA8, 0xB9, 0x03, 0xC9,
        0xC9, 0x26, 0xAF, 0xA8, 0x34, 0x04, 0xDE, 0x9B, 0x50, 0x9B, 0xD2, 0xAE, 0xBE, 0xF9, 0x4B,
        0xAF, 0x1F, 0x70, 0xE5, 0x0C, 0xF7,
    ];

    /// `IHDR` for a non-interlaced 33x17 8-bit grayscale image (578
    /// decompressed scanline bytes).
    const NONINTERLACED_DYNAMIC_IHDR: &[u8] = &[
        0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x11, 0x08, 0x00, 0x00, 0x00, 0x00,
    ];

    /// Dynamic-Huffman RFC 1950 zlib stream for an interlaced (Adam7) 9x9
    /// 8-bit grayscale image, decompressing to exactly 100 scanline bytes.
    const INTERLACED_DYNAMIC_IDAT: &[u8] = &[
        0x78, 0xDA, 0x3D, 0x8C, 0x49, 0x0E, 0x00, 0x30, 0x08, 0x02, 0x59, 0x0E, 0xFE, 0xFF, 0xC5,
        0x2D, 0x98, 0xA6, 0x68, 0x42, 0x74, 0x44, 0x60, 0x75, 0xC0, 0x54, 0x34, 0x60, 0xDC, 0x1D,
        0xC4, 0xB7, 0xE4, 0x67, 0x52, 0xAD, 0x83, 0xB6, 0x4F, 0xE0, 0x60, 0xDC, 0x04, 0xE8, 0xC5,
        0x9C, 0xDC, 0x3B, 0xB4, 0x8F, 0xD8, 0xD4, 0x05, 0x92, 0xCF, 0x02, 0x63,
    ];

    /// `IHDR` for an interlaced 9x9 8-bit grayscale image.
    const INTERLACED_DYNAMIC_IHDR: &[u8] = &[
        0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x00, 0x01,
    ];

    /// Forged `IDAT` carrying a valid zlib header, arbitrary secret bytes,
    /// and a four-byte trailer.
    const FORGED_ARBITRARY_IDAT: &[u8] = &[
        0x78, 0x9C, 0x73, 0x6B, 0x2D, 0x66, 0x6F, 0x72, 0x67, 0x65, 0x64, 0x2D, 0x69, 0x64, 0x61,
        0x74, 0x2D, 0x73, 0x65, 0x63, 0x72, 0x65, 0x74, 0x2D, 0x70, 0x61, 0x79, 0x6C, 0x6F, 0x61,
        0x64, 0x21, 0x21, 0xDE, 0xAD, 0xBE, 0xEF,
    ];

    /// Complete stored-block zlib stream carrying a 22-byte secret, which
    /// exceeds the 3 scanline bytes the tiny `IHDR` requires.
    const STORED_SECRET_IDAT: &[u8] = &[
        0x78, 0x01, 0x01, 0x16, 0x00, 0xE9, 0xFF, 0x74, 0x6F, 0x70, 0x73, 0x65, 0x63, 0x72, 0x65,
        0x74, 0x2D, 0x74, 0x6F, 0x6B, 0x65, 0x6E, 0x2D, 0x76, 0x61, 0x6C, 0x75, 0x65, 0x21, 0x67,
        0x09, 0x08, 0x93,
    ];

    /// Complete compressed zlib stream carrying the same 22-byte secret at
    /// the wrong size.
    const COMPRESSED_SECRET_IDAT: &[u8] = &[
        0x78, 0xDA, 0x2B, 0xC9, 0x2F, 0x28, 0x4E, 0x4D, 0x2E, 0x4A, 0x2D, 0xD1, 0x2D, 0xC9, 0xCF,
        0x4E, 0xCD, 0xD3, 0x2D, 0x4B, 0xCC, 0x29, 0x4D, 0x55, 0x04, 0x00, 0x67, 0x09, 0x08, 0x93,
    ];

    /// Structurally valid tiny stream whose Adler-32 trailer was corrupted.
    const CORRUPT_ADLER_IDAT: &[u8] = &[
        0x78, 0xDA, 0x63, 0x64, 0x60, 0x00, 0x00, 0x00, 0x06, 0x00, 0xFD,
    ];

    /// Structurally valid tiny stream with two garbage bytes inserted between
    /// the DEFLATE data and the Adler-32 trailer.
    const TRAILING_GARBAGE_IDAT: &[u8] = &[
        0x78, 0xDA, 0x63, 0x64, 0x60, 0x00, 0x00, 0x58, 0x59, 0x00, 0x06, 0x00, 0x02,
    ];

    /// Stream whose first block declares the reserved block type 3.
    const BTYPE3_IDAT: &[u8] = &[0x78, 0x9C, 0x07, 0x00, 0x00, 0x00, 0x00];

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
        assert!(!is_valid_base64_png("iVBORw0KGgo="));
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
    fn sanitize_url_message_scrubs_values_split_by_stripped_control_characters() {
        // WHATWG URL parsing removes embedded `\t`/`\n`/`\r` before splitting
        // components, so the parsed query value below is `my_secret` and none
        // of the structured needles match the raw `my_sec\nret` text echoed
        // in the diagnostic. The malformed-URL pass must scrub the raw value
        // with its embedded control character intact.
        let raw = "https://example.com/?token=my_sec\nret";
        let message = "refused https://example.com/?token=my_sec\nret because my_sec\nret leaked";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("my_sec"), "{rendered}");
        assert!(!rendered.contains("my_sec\nret"), "{rendered}");
        assert!(rendered.contains("https://example.com"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");

        // A tab works the same way, and the URL text itself still collapses
        // to its origin.
        let raw = "https://example.com/?token=my_sec\tret";
        let message = "refused https://example.com/?token=my_sec\tret with my_sec\tret echoed";
        let rendered = sanitize_url_message(message, raw);
        assert!(!rendered.contains("my_sec"), "{rendered}");
        assert!(rendered.contains("https://example.com"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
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
            let rendered = redactor.redact_with_scope_and_env(input, &invocation, env, true);
            assert_eq!(rendered, "[REDACTED]", "{rendered}");
        }

        // A configured secret overlapping a process-env fallback secret is
        // covered identically through the merged-scope branch, because the
        // merged scope keeps the fallback active.
        let mut configured = SecretScope::in_memory();
        configured.set("CONFIGURED", "aaaaaabbbbbb").unwrap();
        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(configured));
        let rendered =
            redactor.redact_with_scope_and_env("aaaaaabbbbbbcccccc", &invocation, env, true);
        assert_eq!(rendered, "[REDACTED]", "{rendered}");

        // A stored secret overlapping the base64 variant of a fallback secret
        // is likewise covered by the same merged single pass.
        invocation.set("VARIANT", "Y2NjY2Nj").unwrap();
        let rendered =
            redactor.redact_with_scope_and_env("YmJiYmJiY2NjY2Nj", &invocation, env, true);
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

    #[test]
    fn sanitize_url_message_scrubs_malformed_url_credentials() {
        let password = ["pass", "123"].concat();
        let token = ["tok", "_val"].concat();
        let raw = format!("https://admin:{password}@192.168.1.999/?token={token}");
        assert!(Url::parse(&raw).is_err(), "fixture must be malformed");
        let message =
            format!("cannot parse {raw}; admin echoed {password} and token value {token}");
        let rendered = sanitize_url_message(&message, &raw);
        assert!(!rendered.contains(&password), "{rendered}");
        assert!(!rendered.contains(&token), "{rendered}");
        assert!(!rendered.contains("admin"), "{rendered}");
        assert!(!rendered.contains("192.168.1.999"), "{rendered}");
        assert!(rendered.contains("[REDACTED"), "{rendered}");
    }

    #[test]
    fn validate_url_canonicalizes_trailing_dot_domains() {
        let policy = BrowserUrlPolicy::new_allow_private()
            .with_domain_allowlist(["example.com"])
            .unwrap();
        let checked = policy
            .validate_url("http://www.example.com./private?x=1")
            .unwrap();
        assert_eq!(checked.host_str(), Some("www.example.com"));
        assert_eq!(checked.as_str(), "http://www.example.com/private?x=1");
    }

    #[test]
    fn validate_url_rejects_trailing_dot_forms_of_refused_targets() {
        // Fully-qualified and trailing-dot host spellings of loopback,
        // link-local, and blocked destinations must never pass
        // `validate_url` with private navigation disabled - neither through
        // the initial SSRF validation nor through the trailing-dot
        // canonicalization that rewrites the host afterwards.
        let policy = BrowserUrlPolicy::new();
        for raw in [
            "http://127.0.0.1./",
            "http://127.0.0.1../",
            "http://localhost./",
            "http://[::1]./",
            "http://169.254.169.254./",
        ] {
            let error = policy.validate_url(raw).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{raw}: {error}");
        }

        // The canonicalization path itself still succeeds for hosts the
        // policy explicitly trusts, proving the re-validation does not
        // reject every trailing-dot rewrite.
        let trusted = BrowserUrlPolicy::new_allow_private()
            .with_domain_allowlist(["localhost"])
            .unwrap();
        let checked = trusted.validate_url("http://localhost./path").unwrap();
        assert_eq!(checked.as_str(), "http://localhost/path");
    }

    #[test]
    fn sanitize_url_message_scrubs_percent_hex_case_variants() {
        assert_eq!(
            percent_hex_case_variant("alpha%2fbeta", true).as_deref(),
            Some("alpha%2Fbeta")
        );
        assert_eq!(
            percent_hex_case_variant("alpha%2Fbeta", false).as_deref(),
            Some("alpha%2fbeta")
        );

        let raw = "https://10.2.3.4:8443/alpha%2fbeta";
        let message = format!("blocked {raw}; echoed alpha%2Fbeta");
        let rendered = sanitize_url_message(&message, raw);
        assert!(!rendered.contains("alpha%2fbeta"), "{rendered}");
        assert!(!rendered.contains("alpha%2Fbeta"), "{rendered}");
        assert!(rendered.contains("https://10.2.3.4:8443"), "{rendered}");
    }

    #[test]
    fn merged_scope_retains_file_shadowed_values_once() {
        let directory = tempfile::tempdir().unwrap();
        let persistent = ["tok-", "ab"].concat();
        let mounted = ["file-", "value"].concat();
        let mounted_path = directory.path().join("mounted-secret");
        std::fs::write(&mounted_path, format!("{mounted}\n")).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            std::fs::set_permissions(&mounted_path, std::fs::Permissions::from_mode(0o600))
                .unwrap();
        }

        let mut shadowed = SecretScope::in_memory();
        shadowed.set("OPENAI_API_KEY", persistent.as_str()).unwrap();
        shadowed
            .load_file_secrets_with(|key| {
                (key == "OPENAI_API_KEY_FILE").then(|| mounted_path.as_os_str().to_owned())
            })
            .unwrap();
        assert_eq!(
            shadowed.get("OPENAI_API_KEY").unwrap().as_str(),
            mounted.as_str()
        );

        let base = SecretScope::in_memory();
        let mut merged = merge_redaction_scopes(&base, &shadowed);
        let values = merged.redaction_values();
        assert_eq!(values.len(), 2);
        assert!(
            values
                .iter()
                .any(|value| value.as_str() == persistent.as_str())
        );
        assert!(
            values
                .iter()
                .any(|value| value.as_str() == mounted.as_str())
        );
        let synthetic_before = merged
            .keys()
            .iter()
            .filter(|key| key.starts_with("__hermes_merged_secret_"))
            .count();
        assert_eq!(synthetic_before, 1);
        retain_merged_secret(&mut merged, "OPENAI_API_KEY", mounted.as_str());
        retain_merged_secret(&mut merged, "OPENAI_API_KEY", persistent.as_str());
        let synthetic_after = merged
            .keys()
            .iter()
            .filter(|key| key.starts_with("__hermes_merged_secret_"))
            .count();
        assert_eq!(synthetic_after, synthetic_before);

        let redactor = VaultPreviewRedactor::with_secrets(Arc::new(shadowed));
        let input = format!("{persistent} {mounted}");
        let rendered = redactor.redact_with_scope(&input, &base);
        assert!(!rendered.contains(&persistent), "{rendered}");
        assert!(!rendered.contains(&mounted), "{rendered}");
    }

    #[test]
    fn normalize_domain_rules_rejects_backslashes_whitespace_and_components() {
        for invalid in [
            r"example.com\evil",
            "exa mple.com",
            "exa\tmple.com",
            "exa\nmple.com",
            "example.com/path",
            "example.com:443",
            "example.com?x=1",
            "example.com#frag",
        ] {
            assert!(
                BrowserUrlPolicy::new()
                    .with_domain_allowlist([invalid])
                    .is_err(),
                "{invalid:?} must be rejected"
            );
        }
        assert!(
            BrowserUrlPolicy::new()
                .with_domain_allowlist(["Example.COM."])
                .is_ok()
        );
    }

    #[test]
    fn normalize_domain_rules_cap_duplicates_and_raw_entries_independently() {
        // `MAX_DOMAIN_RULES` distinct rules are accepted, and duplicates
        // within the raw-entry cap never fail the distinct-rule cap on
        // their own: the cap is enforced only when a new rule is inserted.
        let unique: Vec<String> = (0..MAX_DOMAIN_RULES)
            .map(|index| format!("host{index}.example.test"))
            .collect();
        let mut with_duplicates = unique.clone();
        with_duplicates.extend(unique.iter().cloned());
        let normalized = normalize_domain_rules(with_duplicates.clone()).unwrap();
        assert_eq!(normalized.len(), MAX_DOMAIN_RULES);
        assert!(normalized.contains("host0.example.test"));

        // The full policy keeps working with duplicate-heavy input.
        let policy = BrowserUrlPolicy::new()
            .with_domain_allowlist(with_duplicates)
            .unwrap()
            .with_domain_denylist(["denied.example.test"])
            .unwrap();
        assert!(policy.validate_url("http://host0.example.test/").is_ok());
        assert!(policy.validate_url("http://denied.example.test/").is_err());

        // One distinct rule beyond the cap fails cleanly.
        let mut overflow = unique.clone();
        overflow.push("extra.example.test".to_owned());
        let error = normalize_domain_rules(overflow).unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)) && error.to_string().contains("rules"),
            "{error}"
        );

        // More than `MAX_RAW_DOMAIN_RULES` raw entries fail cleanly even
        // when every entry is a duplicate of one rule.
        let flood = vec!["dup.example.test".to_owned(); MAX_RAW_DOMAIN_RULES + 1];
        let error = normalize_domain_rules(flood).unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)) && error.to_string().contains("entries"),
            "{error}"
        );

        // Exactly `MAX_RAW_DOMAIN_RULES` raw duplicates stay within the cap
        // and still collapse to a single rule.
        let flood_ok = vec!["dup.example.test".to_owned(); MAX_RAW_DOMAIN_RULES];
        let normalized = normalize_domain_rules(flood_ok).unwrap();
        assert_eq!(normalized.len(), 1);
    }

    #[test]
    fn span_secret_values_use_set_dedupe_and_crc32_known_vector() {
        let secret = ["dedupe", "-value"].concat();
        let mut values = BTreeSet::new();
        push_span_secret_value(&mut values, &secret);
        let distinct = values.len();
        push_span_secret_value(&mut values, &secret);
        assert_eq!(values.len(), distinct);
        assert!(values.contains(secret.as_str()));
        assert_eq!(PNG_CRC32_TABLE.len(), 256);
        assert_eq!(png_crc32(b"123456789", &[]), 0xCBF4_3926);
    }

    /// Append one PNG chunk with a valid CRC-32 trailer to `png`.
    fn push_png_chunk(png: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        png.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        png.extend_from_slice(&chunk_type);
        png.extend_from_slice(data);
        png.extend_from_slice(&png_crc32(&chunk_type, data).to_be_bytes());
    }

    /// Build a signature-prefixed PNG from one `IHDR` payload and one `IDAT`.
    fn png_with_ihdr(ihdr: &[u8], idat: &[u8]) -> Vec<u8> {
        let mut png = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut png, *b"IHDR", ihdr);
        push_png_chunk(&mut png, *b"IDAT", idat);
        push_png_chunk(&mut png, *b"IEND", &[]);
        png
    }

    /// Minimal valid PNG carrying valid chunk CRCs and one non-empty `IDAT`.
    fn synthetic_png_with_idat() -> Vec<u8> {
        png_with_ihdr(&TINY_PNG_IHDR, TINY_PNG_IDAT)
    }

    #[test]
    fn png_ihdr_rejects_invalid_dimensions_color_and_methods() {
        let mut cases: Vec<(&str, [u8; 13])> = Vec::new();

        let mut zero_width = TINY_PNG_IHDR;
        zero_width[3] = 0;
        cases.push(("zero width", zero_width));

        let mut zero_height = TINY_PNG_IHDR;
        zero_height[7] = 0;
        cases.push(("zero height", zero_height));

        let mut oversized_width = TINY_PNG_IHDR;
        oversized_width[2] = 0x40;
        oversized_width[3] = 0x01;
        cases.push(("width above 16384", oversized_width));

        let mut excessive_pixels = TINY_PNG_IHDR;
        excessive_pixels[2] = 0x20;
        excessive_pixels[3] = 0x00;
        excessive_pixels[6] = 0x20;
        excessive_pixels[7] = 0x00;
        cases.push(("more than 64 million pixels", excessive_pixels));

        let mut invalid_color_depth = TINY_PNG_IHDR;
        invalid_color_depth[8] = 4;
        invalid_color_depth[9] = 2;
        cases.push(("invalid color/bit-depth pair", invalid_color_depth));

        let mut invalid_color_type = TINY_PNG_IHDR;
        invalid_color_type[9] = 5;
        cases.push(("invalid color type", invalid_color_type));

        let mut invalid_compression = TINY_PNG_IHDR;
        invalid_compression[10] = 1;
        cases.push(("invalid compression method", invalid_compression));

        let mut invalid_filter = TINY_PNG_IHDR;
        invalid_filter[11] = 1;
        cases.push(("invalid filter method", invalid_filter));

        let mut invalid_interlace = TINY_PNG_IHDR;
        invalid_interlace[12] = 2;
        cases.push(("invalid interlace method", invalid_interlace));

        assert!(is_complete_png(&synthetic_png_with_idat()));
        for (label, ihdr) in cases {
            assert!(
                !is_complete_png(&png_with_ihdr(&ihdr, TINY_PNG_IDAT)),
                "{label} must be rejected"
            );
        }
    }

    #[test]
    fn png_idat_requires_a_valid_zlib_header_and_six_bytes() {
        assert!(png_idat_zlib_header_is_valid(TINY_PNG_IDAT));
        for stream in [
            Vec::<u8>::new(),
            vec![0x78],
            vec![0x78, 0xDA, 0x00, 0x00, 0x00],
        ] {
            assert!(!png_idat_zlib_header_is_valid(&stream));
            assert!(!is_complete_png(&png_with_ihdr(&TINY_PNG_IHDR, &stream)));
        }

        for header in [
            [0x77, 0x9C, 0x00, 0x00, 0x00, 0x00],
            [0x88, 0x00, 0x00, 0x00, 0x00, 0x00],
            [0x78, 0x9D, 0x00, 0x00, 0x00, 0x00],
            [0x78, 0x20, 0x00, 0x00, 0x00, 0x00],
        ] {
            assert!(!png_idat_zlib_header_is_valid(&header), "{header:?}");
            assert!(!is_complete_png(&png_with_ihdr(&TINY_PNG_IHDR, &header)));
        }

        // An all-empty `IDAT` sequence never satisfies the non-empty rule.
        assert!(!is_complete_png(&png_with_ihdr(&TINY_PNG_IHDR, &[])));
    }

    #[test]
    fn png_idat_must_decode_to_the_exact_scanline_size() {
        // Genuine encodings of the 3 scanline bytes the 1x1 grayscale-plus-
        // alpha `IHDR` requires: the fixed-Huffman fixture and a stored
        // block. Larger real streams must match their own `IHDR` sizes,
        // through dynamic Huffman blocks and through the seven Adam7 passes
        // of an interlaced image.
        assert!(png_idat_zlib_stream_is_valid(TINY_PNG_IDAT, 3));
        assert!(png_idat_zlib_stream_is_valid(RIGHT_SIZE_STORED_IDAT, 3));
        assert!(is_complete_png(&png_with_ihdr(
            &TINY_PNG_IHDR,
            RIGHT_SIZE_STORED_IDAT
        )));
        assert!(is_complete_png(&png_with_ihdr(
            NONINTERLACED_DYNAMIC_IHDR,
            NONINTERLACED_DYNAMIC_IDAT
        )));
        assert!(is_complete_png(&png_with_ihdr(
            INTERLACED_DYNAMIC_IHDR,
            INTERLACED_DYNAMIC_IDAT
        )));

        // A valid zlib header alone proves nothing: arbitrary secret bytes,
        // complete streams of the wrong size, a corrupted Adler-32, garbage
        // between the DEFLATE end and the trailer, and the reserved block
        // type 3 are all rejected.
        for stream in [
            FORGED_ARBITRARY_IDAT,
            STORED_SECRET_IDAT,
            COMPRESSED_SECRET_IDAT,
            CORRUPT_ADLER_IDAT,
            TRAILING_GARBAGE_IDAT,
            BTYPE3_IDAT,
        ] {
            assert!(
                !png_idat_zlib_stream_is_valid(stream, 3),
                "{stream:?} must be rejected"
            );
            assert!(
                !is_complete_png(&png_with_ihdr(&TINY_PNG_IHDR, stream)),
                "{stream:?} must be rejected by the complete PNG check"
            );
        }

        // The right stream behind the wrong `IHDR` fails the exact-size
        // requirement in both directions.
        assert!(!png_idat_zlib_stream_is_valid(TINY_PNG_IDAT, 6));
        assert!(!png_idat_zlib_stream_is_valid(RIGHT_SIZE_STORED_IDAT, 2));
        assert!(!is_complete_png(&png_with_ihdr(
            INTERLACED_DYNAMIC_IHDR,
            NONINTERLACED_DYNAMIC_IDAT
        )));
    }

    #[test]
    fn image_base64_exemption_rejects_forged_idat_deflate_payloads() {
        use base64::Engine as _;

        // A forged `IDAT` that starts with a valid zlib header but carries
        // arbitrary secret bytes - with a correct chunk CRC-32 over the whole
        // payload - must lose the image exemption, so the smuggled secret is
        // redacted like any other text instead of riding the exemption past
        // the redactor.
        let forged = png_with_ihdr(&TINY_PNG_IHDR, FORGED_ARBITRARY_IDAT);
        assert!(!is_complete_png(&forged));
        let encoded = base64::engine::general_purpose::STANDARD.encode(&forged);
        assert!(
            !is_valid_base64_png(&encoded),
            "forged IDAT must not qualify for the image exemption: {encoded}"
        );
        assert_forged_png_falls_back_to_redaction(&forged);

        // Even a complete, genuinely valid zlib stream cannot smuggle secret
        // content at the wrong size: the exemption requires the exact
        // scanline size the `IHDR` dimensions demand.
        for stream in [STORED_SECRET_IDAT, COMPRESSED_SECRET_IDAT] {
            let forged = png_with_ihdr(&TINY_PNG_IHDR, stream);
            assert!(!is_complete_png(&forged));
            assert_forged_png_falls_back_to_redaction(&forged);
        }

        // Real valid PNGs keep the exemption: the shared fixture and a
        // larger dynamic-Huffman image.
        assert!(is_valid_base64_png(VALID_TINY_PNG_BASE64));
        let real = png_with_ihdr(NONINTERLACED_DYNAMIC_IHDR, NONINTERLACED_DYNAMIC_IDAT);
        let real_encoded = base64::engine::general_purpose::STANDARD.encode(&real);
        assert!(is_valid_base64_png(&real_encoded));
    }

    #[test]
    fn png_chunk_ordering_rejects_missing_ihdr_and_interrupted_idat() {
        let mut missing_first_ihdr = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut missing_first_ihdr, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut missing_first_ihdr, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut missing_first_ihdr, *b"IDAT", TINY_PNG_IDAT);
        push_png_chunk(&mut missing_first_ihdr, *b"IEND", &[]);
        assert!(!is_complete_png(&missing_first_ihdr));

        let mut interrupted_idat = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut interrupted_idat, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut interrupted_idat, *b"IDAT", TINY_PNG_IDAT);
        push_png_chunk(&mut interrupted_idat, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut interrupted_idat, *b"IDAT", TINY_PNG_IDAT);
        push_png_chunk(&mut interrupted_idat, *b"IEND", &[]);
        assert!(!is_complete_png(&interrupted_idat));

        let mut iend_before_idat = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut iend_before_idat, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut iend_before_idat, *b"IEND", &[]);
        push_png_chunk(&mut iend_before_idat, *b"IDAT", TINY_PNG_IDAT);
        assert!(!is_complete_png(&iend_before_idat));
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

        let valid_png = VALID_TINY_PNG_BASE64;
        assert!(!is_valid_base64_png("iVBORw0KGgo="));
        assert!(is_valid_base64_png(valid_png));
        assert!(!is_valid_base64_png(&valid_png[..64]));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAA"));
        assert!(!is_valid_base64_png("iVBORw0KGgoAAAAAAAAA"));

        // Appended base64 text after a complete PNG is never a pure image.
        let appended = format!("{valid_png}c2VjcmV0c2VjcmV0c2VjcmV0");
        assert!(!is_valid_base64_png(&appended));

        // A complete PNG with trailing bytes exercises the structural check.
        let synthetic = synthetic_png_with_idat();
        let encoded = base64::engine::general_purpose::STANDARD.encode(&synthetic);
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
        push_png_chunk(&mut stuffed, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut stuffed, *b"tEXt", b"Comment\0sk-stuffed-secret-value");
        push_png_chunk(&mut stuffed, *b"IDAT", TINY_PNG_IDAT);
        push_png_chunk(&mut stuffed, *b"IEND", &[]);
        assert!(!is_complete_png(&stuffed));
        assert_forged_png_falls_back_to_redaction(&stuffed);

        // Text and metadata ancillary chunks and unknown ancillary chunks are
        // all rejected even with valid CRCs.
        for rejected_type in [b"zTXt", b"iTXt", b"eXIf", b"tIME", b"cUsT"] {
            let mut forged = PNG_SIGNATURE.to_vec();
            push_png_chunk(&mut forged, *b"IHDR", &TINY_PNG_IHDR);
            push_png_chunk(&mut forged, *rejected_type, b"payload");
            push_png_chunk(&mut forged, *b"IDAT", TINY_PNG_IDAT);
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
        push_png_chunk(&mut no_idat, *b"IHDR", &TINY_PNG_IHDR);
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
        push_png_chunk(&mut oversized_gama, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut oversized_gama, *b"gAMA", &gama_payload);
        push_png_chunk(&mut oversized_gama, *b"IDAT", TINY_PNG_IDAT);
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
        push_png_chunk(&mut oversized_srgb, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut oversized_srgb, *b"sRGB", &[0_u8; 32]);
        push_png_chunk(&mut oversized_srgb, *b"IDAT", TINY_PNG_IDAT);
        push_png_chunk(&mut oversized_srgb, *b"IEND", &[]);
        assert!(!is_complete_png(&oversized_srgb));
        assert_forged_png_falls_back_to_redaction(&oversized_srgb);

        // A `PLTE` whose length is not a multiple of 3 is rejected and
        // falls back to normal redaction.
        let mut bad_plte = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut bad_plte, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut bad_plte, *b"PLTE", &[0_u8; 4]);
        push_png_chunk(&mut bad_plte, *b"IDAT", TINY_PNG_IDAT);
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
            push_png_chunk(&mut forged, *b"IHDR", &TINY_PNG_IHDR);
            push_png_chunk(&mut forged, *chunk_type, &vec![0_u8; data]);
            push_png_chunk(&mut forged, *b"IDAT", TINY_PNG_IDAT);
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

        // Ancillary chunks at their exact specification bounds - including
        // the maximal `PLTE` (768) and `tRNS` (256) - and repeated `IDAT`
        // chunks still keep the image exemption for real screenshots.
        let mut valid = PNG_SIGNATURE.to_vec();
        push_png_chunk(&mut valid, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut valid, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut valid, *b"sRGB", &[0_u8; 1]);
        push_png_chunk(&mut valid, *b"cHRM", &[0_u8; 32]);
        push_png_chunk(&mut valid, *b"pHYs", &[0_u8; 9]);
        push_png_chunk(&mut valid, *b"bKGD", &[0_u8; 6]);
        push_png_chunk(&mut valid, *b"sBIT", &[0_u8; 4]);
        push_png_chunk(&mut valid, *b"PLTE", &[0_u8; 768]);
        push_png_chunk(&mut valid, *b"tRNS", &[0_u8; 256]);
        let (first_idat, second_idat) = TINY_PNG_IDAT.split_at(5);
        push_png_chunk(&mut valid, *b"IDAT", first_idat);
        push_png_chunk(&mut valid, *b"IDAT", second_idat);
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
        push_png_chunk(&mut duplicate_gama, *b"IHDR", &TINY_PNG_IHDR);
        push_png_chunk(&mut duplicate_gama, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut duplicate_gama, *b"gAMA", &[0_u8; 4]);
        push_png_chunk(&mut duplicate_gama, *b"IDAT", TINY_PNG_IDAT);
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
            push_png_chunk(&mut duplicate, *b"IHDR", &TINY_PNG_IHDR);
            push_png_chunk(&mut duplicate, *chunk_type, &data);
            push_png_chunk(&mut duplicate, *chunk_type, &data);
            push_png_chunk(&mut duplicate, *b"IDAT", TINY_PNG_IDAT);
            push_png_chunk(&mut duplicate, *b"IEND", &[]);
            assert!(
                !is_complete_png(&duplicate),
                "duplicate {} must be rejected",
                String::from_utf8_lossy(chunk_type)
            );
        }
    }
}
