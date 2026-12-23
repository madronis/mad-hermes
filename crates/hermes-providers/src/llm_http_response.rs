//! `llm_http_response` read-only observation of provider HTTP response metadata.
//!
//! Ported from upstream `19bc33670d1` ("feat(plugins): observe model HTTP response
//! metadata"): when the headers of a provider HTTP response arrive - before the body
//! is parsed or streamed, covering error statuses and every retry - registered
//! observers receive one typed, bounded, secret-redacted event. Observers are
//! synchronous, run inline on the request's task, and can never alter or fail the
//! provider call: results are ignored and panics are caught and logged, so a
//! misbehaving observer never aborts the LLM call. The hook name and its policy are
//! mirrored in the `hermes-ecosystem` plugin hook registry, which gates registration
//! on the `Hooks` capability and refuses host-isolated or shell dispatch.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Instant;

use hermes_security::Redactor;
use serde::Serialize;

/// Canonical `llm_http_response` hook name, shared with the `hermes-ecosystem`
/// plugin hook registry.
pub const LLM_HTTP_RESPONSE_HOOK: &str = "llm_http_response";

/// Maximum response-header name length exposed to observers.
pub const MAX_RESPONSE_HEADER_NAME_BYTES: usize = 128;
/// Maximum response-header value length exposed to observers.
pub const MAX_RESPONSE_HEADER_VALUE_BYTES: usize = 4096;
/// Maximum distinct response headers carried by one event.
pub const MAX_RESPONSE_HEADERS: usize = 32;

/// Response-header name substrings that never cross the observer boundary: any
/// header whose lowercase name mentions authentication, authorization, cookies,
/// tokens, or other credential material is dropped entirely rather than redacted.
/// The short standalone fragments (`key`, `auth`, `bearer`, `session`, `jwt`,
/// `oauth`, `hmac`) additionally catch vendor-prefixed credential headers such
/// as `x-litellm-virtual-key`, `x-litellm-auth`, `x-openrouter-jwt`,
/// `openai-session`, or `x-litellm-hmac` no matter which telemetry family
/// allowlists their prefix. Exact [`ALLOWED_RESPONSE_HEADER_NAMES`] entries are
/// matched before this defense, so a vetted name is never dropped for its
/// substring: the `*-ratelimit-*-tokens` counters report token quotas, not
/// credentials.
const FORBIDDEN_HEADER_NAME_SUBSTRINGS: &[&str] = &[
    "authorization",
    "authenticate",
    "cookie",
    "token",
    "secret",
    "api-key",
    "apikey",
    "api_key",
    "password",
    "passwd",
    "credential",
    "private-key",
    "private_key",
    "signature",
    "key",
    "auth",
    "bearer",
    "session",
    "jwt",
    "oauth",
    "hmac",
];

/// Exact lowercase response-header names that are safe to expose to observers.
///
/// This is a strict positive allowlist: a header name not listed here (directly or
/// through [`ALLOWED_RESPONSE_HEADER_PREFIXES`]) is dropped fail-closed, even when it
/// carries no credential-shaped substring. Arbitrary provider-debug, routing, and
/// redirect headers such as `location` or `authentication-info` never cross the
/// observer boundary. Every entry is individually vetted and matched before the
/// forbidden-substring defense, so the `*-ratelimit-*-tokens` quota counters
/// stay exposed despite their `token` substring.
const ALLOWED_RESPONSE_HEADER_NAMES: &[&str] = &[
    "request-id",
    "x-request-id",
    "x-correlation-id",
    "x-trace-id",
    "traceparent",
    "tracestate",
    "cf-ray",
    "x-cloud-trace-context",
    "x-amzn-requestid",
    "x-amz-request-id",
    "retry-after",
    "date",
    "content-type",
    "content-length",
    "server",
    "via",
    "x-cache",
    "x-served-by",
    "x-runtime",
    "x-processing-ms",
    "x-envoy-upstream-service-time",
    "openai-organization",
    "openai-processing-ms",
    "openai-version",
    "openai-project",
    "anthropic-organization-id",
    "anthropic-version",
    "x-should-retry",
    "x-ratelimit-limit-requests",
    "x-ratelimit-remaining-requests",
    "x-ratelimit-reset-requests",
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
];

/// Lowercase prefixes for known-safe telemetry header families.
///
/// The forbidden-substring defense applies to every name matched only through
/// these prefixes, so a family member that mentions a credential word (for
/// example `x-litellm-api-key`, `x-litellm-virtual-key`, or `openai-token`) is
/// always dropped rather than exposed. Every exact allowlisted name is free of
/// forbidden substrings except the `token` substring on the vetted
/// `*-ratelimit-*-tokens` counters, a relationship pinned by unit test.
const ALLOWED_RESPONSE_HEADER_PREFIXES: &[&str] = &[
    "x-ratelimit-",
    "ratelimit-",
    "anthropic-ratelimit-",
    "x-litellm-",
    "x-openrouter-",
    "x-groq-",
    "x-fireworks-",
    "x-together-",
    "x-deepseek-",
    "x-vercel-ai-",
    "openai-",
];

/// Response headers a conventional request identifier is read from, in preference
/// order. Both are safe-listed names; the value is still redacted like any other.
const REQUEST_ID_HEADER_NAMES: &[&str] = &["x-request-id", "request-id"];

const REDACTED: &str = "[REDACTED]";
const MIN_LITERAL_SECRET_REDACTION_BYTES: usize = 4;

/// Typed, bounded, secret-redacted metadata about one provider HTTP response.
///
/// Delivered when response headers arrive, before the body is parsed or streamed.
/// The event never carries the request body, prompt, URL, credentials, or the full
/// header collection - only the bounded safe header subset in [`Self::headers`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LlmHttpResponseEvent {
    /// Provider label supplied at construction time (for example `openai-test`).
    pub provider: String,
    /// Model identifier the request targeted.
    pub model: String,
    /// HTTP status code; error statuses and every retry are reported too.
    pub status_code: u16,
    /// Conventional request-identifier response header, when present and safe.
    pub request_id: Option<String>,
    /// Whole-request duration up to header receipt, in milliseconds.
    pub duration_ms: u64,
    /// Bounded subset of safe, redacted response headers, keyed by lowercase name.
    pub headers: BTreeMap<String, String>,
}

impl LlmHttpResponseEvent {
    /// Build one event from a provider response's status and headers.
    #[must_use]
    pub fn from_response(
        provider: impl Into<String>,
        model: impl Into<String>,
        status_code: u16,
        duration_ms: u64,
        headers: &reqwest::header::HeaderMap,
    ) -> Self {
        Self::from_response_with_secrets(provider, model, status_code, duration_ms, headers, &[])
    }

    /// Build one event, additionally scrubbing the request's active credentials.
    ///
    /// Any active secret of at least four bytes - trimmed of ASCII whitespace
    /// and with any `Bearer`/`Basic` scheme stripped - echoed inside an
    /// otherwise safe header value (for example an opaque live key returned in
    /// `x-request-id` by a routing proxy) is replaced with `[REDACTED]` before
    /// the event is built, together with its case-folded and percent-encoded
    /// echoes.
    #[must_use]
    pub fn from_response_with_secrets(
        provider: impl Into<String>,
        model: impl Into<String>,
        status_code: u16,
        duration_ms: u64,
        headers: &reqwest::header::HeaderMap,
        active_secrets: &[&str],
    ) -> Self {
        let safe = safe_response_headers_with_secrets(headers, active_secrets);
        let request_id = REQUEST_ID_HEADER_NAMES
            .iter()
            .find_map(|name| safe.get(*name).filter(|id| !id.is_empty()))
            .cloned();
        Self {
            provider: provider.into(),
            model: model.into(),
            status_code,
            request_id,
            duration_ms,
            headers: safe,
        }
    }
}

/// Extract the bounded subset of response headers safe for `llm_http_response`
/// observers.
///
/// A header is exposed only when its lowercase name is an exact entry of the
/// strict positive allowlist, or starts with a known-safe telemetry prefix and
/// is free of every forbidden credential-bearing substring; the name must also
/// be ASCII and at most [`MAX_RESPONSE_HEADER_NAME_BYTES`] bytes, and every
/// other name is dropped fail-closed. Its value must be a single visible-ASCII value of at most
/// [`MAX_RESPONSE_HEADER_VALUE_BYTES`] bytes, and is then scrubbed through
/// [`Redactor::redact_file_content`] so credential shapes embedded in otherwise-safe
/// headers (for example a bearer token echoed by a routing proxy) are masked.
/// Repeated, oversized, or non-UTF-8 headers are dropped entirely, and at most
/// [`MAX_RESPONSE_HEADERS`] headers are retained with the conventional
/// request-identifier names selected ahead of any other safe names.
#[must_use]
pub fn safe_response_headers(headers: &reqwest::header::HeaderMap) -> BTreeMap<String, String> {
    safe_response_headers_with_secrets(headers, &[])
}

/// Extract the safe response-header subset, additionally scrubbing active secrets.
///
/// Behaves exactly like [`safe_response_headers`] but also masks every active
/// request credential of at least four bytes (after trimming and stripping any
/// `Bearer`/`Basic` scheme) that a provider or proxy echoes inside an
/// allowlisted header value, including case-folded and percent-encoded echoes.
/// The redaction scope and the literal needles are built once per response, and
/// only the bounded, identifier-prioritized subset is scrubbed.
#[must_use]
pub fn safe_response_headers_with_secrets(
    headers: &reqwest::header::HeaderMap,
    active_secrets: &[&str],
) -> BTreeMap<String, String> {
    // The redaction scope and the literal needles are built once per response,
    // never once per header value.
    let needles = normalized_secret_needles(active_secrets);
    let scope = active_secret_scope(active_secrets);

    // First pass: keep one raw value per exposed header name. A repeated header
    // is dropped entirely rather than first-wins.
    let mut collected: BTreeMap<String, Option<&reqwest::header::HeaderValue>> = BTreeMap::new();
    for (name, value) in headers {
        let name = name.as_str();
        if !is_exposed_response_header_name(name) {
            continue;
        }
        match collected.entry(name.to_owned()) {
            Entry::Occupied(mut occupied) => {
                *occupied.get_mut() = None;
            }
            Entry::Vacant(vacant) => {
                vacant.insert(Some(value));
            }
        }
    }

    // Second pass: redact only a bounded subset. The conventional
    // request-identifier names are selected first so a flood of other safe
    // header names can never evict them from the bounded set.
    let mut ordered_names: Vec<&str> = REQUEST_ID_HEADER_NAMES
        .iter()
        .copied()
        .filter(|name| collected.contains_key(*name))
        .collect();
    ordered_names.extend(
        collected
            .keys()
            .map(String::as_str)
            .filter(|name| !REQUEST_ID_HEADER_NAMES.contains(name)),
    );
    let mut safe = BTreeMap::new();
    for name in ordered_names {
        if safe.len() >= MAX_RESPONSE_HEADERS {
            break;
        }
        if let Some(Some(value)) = collected.get(name)
            && let Some(text) = safe_response_header_value(value, &needles, scope.as_ref())
        {
            safe.insert(name.to_owned(), text);
        }
    }
    safe
}

fn is_exposed_response_header_name(name: &str) -> bool {
    if name.len() > MAX_RESPONSE_HEADER_NAME_BYTES || !name.is_ascii() {
        return false;
    }
    // Exact entries are individually vetted names and are matched before the
    // forbidden-substring defense, so the rate-limit token counters stay
    // exposed: their `token` substring names a quota, not a credential.
    if ALLOWED_RESPONSE_HEADER_NAMES.contains(&name) {
        return true;
    }
    // Names matched only through open-ended vendor prefixes stay behind the
    // forbidden-substring defense, so a family member that mentions a
    // credential word is dropped fail-closed.
    !FORBIDDEN_HEADER_NAME_SUBSTRINGS
        .iter()
        .any(|fragment| name.contains(fragment))
        && ALLOWED_RESPONSE_HEADER_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

fn safe_response_header_value(
    value: &reqwest::header::HeaderValue,
    needles: &[String],
    scope: Option<&hermes_core::SecretScope>,
) -> Option<String> {
    if value.len() > MAX_RESPONSE_HEADER_VALUE_BYTES {
        return None;
    }
    // `to_str` rejects non-visible-ASCII bytes, so control characters never pass.
    let text = value.to_str().ok()?;
    let mut redacted = text.to_owned();
    // Longest-first: a shorter needle that is a prefix of a longer secret must
    // never partially replace it and leak the remainder.
    for needle in needles {
        redacted = replace_ascii_case_insensitive(&redacted, needle, REDACTED);
    }
    Some(Redactor::redact_file_content(&redacted, scope))
}

/// Normalize the active request credentials into literal redaction needles.
///
/// Each secret is trimmed of ASCII whitespace, a `Bearer`/`Basic` authorization
/// value additionally yields its stripped raw token, and every primary
/// candidate also contributes its percent-encoded form so a credential echoed
/// inside a URL is matched too. Every needle is at least
/// [`MIN_LITERAL_SECRET_REDACTION_BYTES`] bytes, the list is deduplicated, and
/// it is sorted longest-first so a shorter prefix of a longer secret never
/// partially replaces it. Base64 variants are covered by the
/// [`hermes_core::SecretScope`] handed to the redactor, which redacts them for
/// every value it holds.
fn normalized_secret_needles(active_secrets: &[&str]) -> Vec<String> {
    let mut needles: Vec<String> = Vec::new();
    for candidate in primary_secret_candidates(active_secrets) {
        push_secret_needle(&mut needles, candidate);
        let encoded = percent_encode_needle(candidate);
        if encoded != candidate {
            push_secret_needle(&mut needles, &encoded);
        }
    }
    needles.sort_by_key(|left| std::cmp::Reverse(left.len()));
    needles
}

/// Append one candidate needle unless it is too short or already present.
fn push_secret_needle(needles: &mut Vec<String>, candidate: &str) {
    if candidate.len() >= MIN_LITERAL_SECRET_REDACTION_BYTES
        && !needles.iter().any(|needle| needle == candidate)
    {
        needles.push(candidate.to_owned());
    }
}

/// List the trimmed form of every active secret plus the raw token of any
/// `Bearer`/`Basic` authorization value.
fn primary_secret_candidates<'a>(active_secrets: &[&'a str]) -> Vec<&'a str> {
    let mut candidates = Vec::with_capacity(active_secrets.len() * 2);
    for secret in active_secrets {
        let trimmed = secret.trim_matches(|character: char| character.is_ascii_whitespace());
        candidates.push(trimmed);
        if let Some(token) = strip_authorization_scheme(trimmed) {
            candidates.push(token);
        }
    }
    candidates
}

/// Split a `Bearer`/`Basic` authorization value into its raw token.
///
/// The scheme must be followed by at least one ASCII whitespace character; the
/// returned token keeps its original casing and any inner separators.
fn strip_authorization_scheme(trimmed: &str) -> Option<&str> {
    ["bearer", "basic"].into_iter().find_map(|scheme| {
        let rest = strip_prefix_ascii_case_insensitive(trimmed, scheme)?;
        let token = rest.trim_start_matches(|character: char| character.is_ascii_whitespace());
        (token.len() < rest.len()).then_some(token)
    })
}

/// Strip `prefix` from `text` when the two match, ignoring ASCII case.
fn strip_prefix_ascii_case_insensitive<'text>(
    text: &'text str,
    prefix: &str,
) -> Option<&'text str> {
    let head = text.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&text[prefix.len()..])
    } else {
        None
    }
}

/// Percent-encode a needle as a URL component: every byte outside the RFC 3986
/// unreserved set becomes an uppercase `%XX` escape.
///
/// Lowercase escapes match the same needle because literal replacement is ASCII
/// case-insensitive.
fn percent_encode_needle(text: &str) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else {
            encoded.push('%');
            encoded.push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
            encoded.push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
        }
    }
    encoded
}

/// Replace every ASCII case-insensitive occurrence of `needle` with
/// `replacement`.
///
/// An ASCII needle only ever matches ASCII bytes, so the splice never splits a
/// multi-byte UTF-8 character; a non-ASCII needle falls back to an exact,
/// char-boundary-safe replacement.
fn replace_ascii_case_insensitive(haystack: &str, needle: &str, replacement: &str) -> String {
    if !needle.is_ascii() {
        return haystack.replace(needle, replacement);
    }
    let haystack_bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    let matches_at = |offset: usize| {
        haystack_bytes.len() - offset >= needle_bytes.len()
            && haystack_bytes[offset..offset + needle_bytes.len()]
                .iter()
                .zip(needle_bytes)
                .all(|(byte, needle_byte)| byte.eq_ignore_ascii_case(needle_byte))
    };
    let mut replaced = String::with_capacity(haystack.len());
    let mut consumed_until = 0;
    for (offset, _) in haystack.char_indices() {
        if offset < consumed_until || !matches_at(offset) {
            continue;
        }
        replaced.push_str(&haystack[consumed_until..offset]);
        replaced.push_str(replacement);
        consumed_until = offset + needle_bytes.len();
    }
    replaced.push_str(&haystack[consumed_until..]);
    replaced
}

fn active_secret_scope(active_secrets: &[&str]) -> Option<hermes_core::SecretScope> {
    let mut scope = hermes_core::SecretScope::in_memory();
    let mut inserted = 0_usize;
    for candidate in primary_secret_candidates(active_secrets) {
        if candidate.len() < MIN_LITERAL_SECRET_REDACTION_BYTES {
            continue;
        }
        let _ = scope.set(&format!("ACTIVE_CREDENTIAL_{inserted}"), candidate);
        inserted += 1;
    }
    (inserted > 0).then_some(scope)
}

/// Synchronous `llm_http_response` observer callback.
///
/// Observers run inline on the task that produced the HTTP response, must stay
/// short and non-blocking, and never alter the provider call: results are ignored
/// and panics are caught. The callback must be synchronous by construction,
/// mirroring the upstream registration contract that refuses `async` callbacks.
#[derive(Clone)]
pub struct LlmHttpResponseObserver {
    callback: Arc<dyn Fn(&LlmHttpResponseEvent) + Send + Sync>,
}

impl LlmHttpResponseObserver {
    /// Wrap one callback.
    pub fn new(callback: impl Fn(&LlmHttpResponseEvent) + Send + Sync + 'static) -> Self {
        Self {
            callback: Arc::new(callback),
        }
    }

    fn observe(&self, event: &LlmHttpResponseEvent) {
        (self.callback)(event);
    }
}

impl std::fmt::Debug for LlmHttpResponseObserver {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("LlmHttpResponseObserver([callback])")
    }
}

/// Monotonic registration identifier for the next observer entry.
static NEXT_OBSERVER_ID: AtomicU64 = AtomicU64::new(1);

static REGISTERED_OBSERVERS: LazyLock<RwLock<Vec<(u64, LlmHttpResponseObserver)>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Handle that removes one process-wide observer registration on drop.
///
/// Each guard unregisters exactly the registration it was created from, and a
/// poisoned registry lock is recovered on drop so the entry can never outlive
/// its guard.
#[derive(Debug)]
pub struct LlmHttpResponseObserverGuard {
    id: u64,
}

impl Drop for LlmHttpResponseObserverGuard {
    fn drop(&mut self) {
        let mut registered = match REGISTERED_OBSERVERS.write() {
            Ok(registered) => registered,
            Err(poisoned) => poisoned.into_inner(),
        };
        registered.retain(|(entry_id, _observer)| *entry_id != self.id);
    }
}

/// Register a process-wide `llm_http_response` observer.
///
/// The returned guard removes the registration when dropped, so plugins and
/// runtimes can subscribe without changing any provider construction site.
/// Every registration carries its own monotonic identifier, so registering one
/// observer (or a clone of it) twice yields two independent guards. The
/// registry lock is never held across an observer callback, so an observer may
/// register or unregister observers of its own.
pub fn register_llm_http_response_observer(
    observer: LlmHttpResponseObserver,
) -> LlmHttpResponseObserverGuard {
    let id = NEXT_OBSERVER_ID.fetch_add(1, Ordering::Relaxed);
    match REGISTERED_OBSERVERS.write() {
        Ok(mut registered) => registered.push((id, observer)),
        Err(poisoned) => poisoned.into_inner().push((id, observer)),
    }
    LlmHttpResponseObserverGuard { id }
}

fn registered_observers() -> Vec<LlmHttpResponseObserver> {
    let registered = match REGISTERED_OBSERVERS.read() {
        Ok(registered) => registered,
        Err(poisoned) => poisoned.into_inner(),
    };
    registered
        .iter()
        .map(|(_entry_id, observer)| observer.clone())
        .collect()
}

fn has_registered_observers() -> bool {
    match REGISTERED_OBSERVERS.read() {
        Ok(registered) => !registered.is_empty(),
        Err(poisoned) => !poisoned.into_inner().is_empty(),
    }
}

/// Deliver one event to every registered observer, inline and non-fatally.
///
/// Observer results are ignored; a panicking observer is caught and logged so it can
/// never abort the provider call that produced the event.
pub fn dispatch_llm_http_response(event: &LlmHttpResponseEvent) {
    for observer in registered_observers() {
        observe_non_fatal(&observer, event);
    }
}

/// Fire `llm_http_response` for one provider response when any observer exists.
///
/// The optional `per_provider` observer (installed through the provider builders)
/// runs first, then every process-wide registration. Both paths are inline,
/// synchronous, and non-fatal; with no observer registered this is a no-op that
/// never builds the event.
pub(crate) fn notify_llm_http_response(
    per_provider: Option<&LlmHttpResponseObserver>,
    provider: &str,
    model: &str,
    status_code: u16,
    request_started: Instant,
    headers: &reqwest::header::HeaderMap,
    active_secrets: &[&str],
) {
    if per_provider.is_none() && !has_registered_observers() {
        return;
    }
    let event = LlmHttpResponseEvent::from_response_with_secrets(
        provider,
        model,
        status_code,
        elapsed_ms(request_started),
        headers,
        active_secrets,
    );
    if let Some(observer) = per_provider {
        observe_non_fatal(observer, &event);
    }
    dispatch_llm_http_response(&event);
}

fn observe_non_fatal(observer: &LlmHttpResponseObserver, event: &LlmHttpResponseEvent) {
    if std::panic::catch_unwind(AssertUnwindSafe(|| observer.observe(event))).is_err() {
        log_observer_panic();
    }
}

fn log_observer_panic() {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        tracing::warn!(
            hook = LLM_HTTP_RESPONSE_HOOK,
            "llm_http_response observer panicked; continuing the provider call"
        );
    }));
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

    fn fixture_event(provider: &str) -> LlmHttpResponseEvent {
        LlmHttpResponseEvent::from_response(provider, "fixture-model", 200, 0, &HeaderMap::new())
    }

    #[test]
    fn vendor_prefixed_credential_headers_are_dropped() {
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("x-litellm-virtual-key", "leaked-virtual-key"),
            ("x-litellm-key", "leaked-key"),
            ("x-litellm-auth", "leaked-auth"),
            ("x-litellm-bearer", "leaked-bearer"),
            ("x-litellm-oauth", "leaked-oauth"),
            ("x-litellm-hmac", "leaked-hmac"),
            ("x-openrouter-jwt", "leaked-jwt"),
            ("openai-session", "leaked-session"),
        ] {
            headers.insert(name, HeaderValue::from_static(value));
        }
        // Safe members of the same vendor families still cross the boundary.
        headers.insert(
            "x-litellm-model-id",
            HeaderValue::from_static("fixture-model"),
        );
        headers.insert("openai-version", HeaderValue::from_static("2024-10-01"));
        let safe = safe_response_headers(&headers);
        assert_eq!(safe.len(), 2);
        assert_eq!(
            safe.get("x-litellm-model-id").map(String::as_str),
            Some("fixture-model")
        );
        assert_eq!(
            safe.get("openai-version").map(String::as_str),
            Some("2024-10-01")
        );
    }

    #[test]
    fn allowed_header_names_never_contain_forbidden_substrings() {
        // The sole tolerated exception is the `token` substring, and only on
        // the explicit `*-ratelimit-*-tokens` quota counters.
        fn is_explicit_ratelimit_tokens_header(name: &str) -> bool {
            name.strip_suffix("-tokens")
                .and_then(|stem| stem.split_once("-ratelimit-"))
                .is_some_and(|(vendor, metric)| !vendor.is_empty() && !metric.is_empty())
        }

        let allowed = ALLOWED_RESPONSE_HEADER_NAMES
            .iter()
            .chain(ALLOWED_RESPONSE_HEADER_PREFIXES);
        for name in allowed {
            for fragment in FORBIDDEN_HEADER_NAME_SUBSTRINGS {
                if *fragment == "token" && is_explicit_ratelimit_tokens_header(name) {
                    continue;
                }
                assert!(
                    !name.contains(fragment),
                    "allowed name {name} contains forbidden fragment {fragment}"
                );
            }
        }

        // The exception above must never widen: no exact allowlisted name ever
        // carries a hard credential substring.
        for name in ALLOWED_RESPONSE_HEADER_NAMES {
            for fragment in [
                "key",
                "auth",
                "bearer",
                "session",
                "jwt",
                "oauth",
                "hmac",
                "secret",
                "cookie",
                "password",
                "passwd",
                "credential",
                "signature",
            ] {
                assert!(
                    !name.contains(fragment),
                    "allowlisted name {name} contains credential fragment {fragment}"
                );
            }
        }
    }

    #[test]
    fn shorter_prefix_secret_never_leaks_the_longer_secret_suffix() {
        const SHORT_NEEDLE: &str = concat!("fixture", "-tok-", "1234");
        const LONG_NEEDLE: &str = concat!("fixture", "-tok-", "1234", "-live-", "suffix");
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_str(&format!("req-{LONG_NEEDLE}-tail")).unwrap(),
        );
        headers.insert(
            "x-litellm-model-id",
            HeaderValue::from_str(&format!("model-{SHORT_NEEDLE}-only")).unwrap(),
        );
        let safe = safe_response_headers_with_secrets(&headers, &[SHORT_NEEDLE, LONG_NEEDLE]);
        assert_eq!(
            safe.get("x-request-id").map(String::as_str),
            Some("req-[REDACTED]-tail")
        );
        assert_eq!(
            safe.get("x-litellm-model-id").map(String::as_str),
            Some("model-[REDACTED]-only")
        );
        for value in safe.values() {
            assert!(!value.contains("-live-suffix"), "suffix leaked in {value}");
        }
    }

    #[test]
    fn header_flood_cannot_evict_the_request_identifier() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static("req-flood-123"));
        for index in 0..40_u32 {
            let name = HeaderName::from_bytes(format!("openai-aaa-{index:02}").as_bytes()).unwrap();
            headers.insert(name, HeaderValue::from_static("filler"));
        }
        let event =
            LlmHttpResponseEvent::from_response("flood-fixture", "fixture-model", 200, 1, &headers);
        assert_eq!(event.headers.len(), MAX_RESPONSE_HEADERS);
        assert_eq!(event.request_id.as_deref(), Some("req-flood-123"));
        assert_eq!(
            event.headers.get("x-request-id").map(String::as_str),
            Some("req-flood-123")
        );
        assert!(event.headers.contains_key("openai-aaa-00"));
        assert!(event.headers.contains_key("openai-aaa-30"));
        assert!(!event.headers.contains_key("openai-aaa-31"));
        assert!(!event.headers.contains_key("openai-aaa-39"));
    }

    #[test]
    fn empty_x_request_id_falls_back_to_request_id() {
        let mut headers = HeaderMap::new();
        headers.insert("x-request-id", HeaderValue::from_static(""));
        headers.insert("request-id", HeaderValue::from_static("req-fallback-123"));
        let event = LlmHttpResponseEvent::from_response(
            "request-id-fixture",
            "fixture-model",
            200,
            0,
            &headers,
        );
        assert_eq!(event.request_id.as_deref(), Some("req-fallback-123"));
        assert_eq!(
            event.headers.get("x-request-id").map(String::as_str),
            Some("")
        );
        assert_eq!(
            event.headers.get("request-id").map(String::as_str),
            Some("req-fallback-123")
        );

        // When both identifier headers are empty, no request id is reported.
        let mut both_empty = HeaderMap::new();
        both_empty.insert("x-request-id", HeaderValue::from_static(""));
        both_empty.insert("request-id", HeaderValue::from_static(""));
        let event = LlmHttpResponseEvent::from_response(
            "request-id-fixture",
            "fixture-model",
            200,
            0,
            &both_empty,
        );
        assert_eq!(event.request_id, None);
    }

    #[test]
    fn bearer_scheme_secret_scrubs_every_token_variant() {
        const TOKEN: &str = concat!("fixture", "-tok+", "deadbeef");
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_str(&format!("id-{TOKEN}")).unwrap(),
        );
        headers.insert(
            "x-litellm-model-id",
            HeaderValue::from_str(&format!("id-{}", TOKEN.to_uppercase())).unwrap(),
        );
        headers.insert(
            "via",
            HeaderValue::from_str(&format!(
                "url https://proxy.example.invalid/v1?token={}",
                TOKEN.replace('+', "%2B")
            ))
            .unwrap(),
        );
        headers.insert(
            "x-litellm-routing-note",
            HeaderValue::from_str(&format!("routed Bearer {TOKEN} today")).unwrap(),
        );
        let active_secret = format!("  Bearer {TOKEN}  ");
        let safe = safe_response_headers_with_secrets(&headers, &[active_secret.as_str()]);
        assert_eq!(
            safe.get("x-request-id").map(String::as_str),
            Some("id-[REDACTED]")
        );
        assert_eq!(
            safe.get("x-litellm-model-id").map(String::as_str),
            Some("id-[REDACTED]")
        );
        assert_eq!(
            safe.get("via").map(String::as_str),
            Some("url https://proxy.example.invalid/v1?token=[REDACTED]")
        );
        assert_eq!(
            safe.get("x-litellm-routing-note").map(String::as_str),
            Some("routed [REDACTED] today")
        );
    }

    #[test]
    fn basic_scheme_secret_also_scrubs_the_stripped_token() {
        const TOKEN: &str = concat!("fixture", "-basic+", "beef");
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_str(&format!("id-{TOKEN}")).unwrap(),
        );
        let active_secret = format!("Basic {TOKEN}");
        let safe = safe_response_headers_with_secrets(&headers, &[active_secret.as_str()]);
        assert_eq!(
            safe.get("x-request-id").map(String::as_str),
            Some("id-[REDACTED]")
        );
    }

    #[test]
    fn undersized_active_secrets_leave_plain_text_intact() {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_static("abbreviated table leg"),
        );
        let safe = safe_response_headers_with_secrets(&headers, &["ab", "", "   "]);
        assert_eq!(
            safe.get("x-request-id").map(String::as_str),
            Some("abbreviated table leg")
        );
    }

    #[test]
    fn active_secrets_are_trimmed_before_redaction() {
        let padded_secret = concat!("  ", "fixture-tok", "-998877", "\t");
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-request-id",
            HeaderValue::from_static("id-fixture-tok-998877-end"),
        );
        let safe = safe_response_headers_with_secrets(&headers, &[padded_secret]);
        assert_eq!(
            safe.get("x-request-id").map(String::as_str),
            Some("id-[REDACTED]-end")
        );
    }

    #[test]
    fn cloned_observer_registrations_get_independent_guards() {
        const PROVIDER: &str = "guard-independence-fixture";
        let fired = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&fired);
        let observer = LlmHttpResponseObserver::new(move |event| {
            if event.provider == PROVIDER {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        let first_guard = register_llm_http_response_observer(observer.clone());
        let second_guard = register_llm_http_response_observer(observer);

        dispatch_llm_http_response(&fixture_event(PROVIDER));
        assert_eq!(fired.load(Ordering::SeqCst), 2);

        // Dropping the first guard leaves the second registration active.
        drop(first_guard);
        dispatch_llm_http_response(&fixture_event(PROVIDER));
        assert_eq!(fired.load(Ordering::SeqCst), 3);

        drop(second_guard);
        dispatch_llm_http_response(&fixture_event(PROVIDER));
        assert_eq!(fired.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn guard_drop_unregisters_through_a_poisoned_registry_lock() {
        const PROVIDER: &str = "guard-poison-fixture";
        let poisoner = std::thread::spawn(|| {
            let _lock = REGISTERED_OBSERVERS.write().unwrap();
            panic!("poison the observer registry lock");
        });
        assert!(poisoner.join().is_err());

        let fired = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&fired);
        let observer = LlmHttpResponseObserver::new(move |event| {
            if event.provider == PROVIDER {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        let guard = register_llm_http_response_observer(observer);
        dispatch_llm_http_response(&fixture_event(PROVIDER));
        assert_eq!(fired.load(Ordering::SeqCst), 1);

        // Dropping the guard must still unregister through the poisoned lock.
        drop(guard);
        dispatch_llm_http_response(&fixture_event(PROVIDER));
        assert_eq!(fired.load(Ordering::SeqCst), 1);
    }
}
