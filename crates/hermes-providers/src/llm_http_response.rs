//! `llm_http_response` read-only observation of provider HTTP response metadata.
//!
//! Ported from upstream `19bc33670d1` ("feat(plugins): observe model HTTP response
//! metadata"): when the headers of a provider HTTP response arrive — before the body
//! is parsed or streamed, covering error statuses and every retry — registered
//! observers receive one typed, bounded, secret-redacted event. Observers are
//! synchronous, run inline on the request's task, and can never alter or fail the
//! provider call: results are ignored and panics are caught and logged, so a
//! misbehaving observer never aborts the LLM call. The hook name and its policy are
//! mirrored in the `hermes-ecosystem` plugin hook registry, which gates registration
//! on the `Hooks` capability and refuses host-isolated or shell dispatch.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::panic::AssertUnwindSafe;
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
];

/// Exact lowercase response-header names that are safe to expose to observers.
///
/// This is a strict positive allowlist: a header name not listed here (directly or
/// through [`ALLOWED_RESPONSE_HEADER_PREFIXES`]) is dropped fail-closed, even when it
/// carries no credential-shaped substring. Arbitrary provider-debug, routing, and
/// redirect headers such as `location` or `authentication-info` never cross the
/// observer boundary.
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
/// A prefix match is still filtered by [`FORBIDDEN_HEADER_NAME_SUBSTRINGS`], so a
/// future family member that mentions a credential word (for example
/// `x-litellm-api-key` or `openai-token`) is always dropped rather than exposed.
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
/// header collection — only the bounded safe header subset in [`Self::headers`].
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
    /// Any non-empty active secret of at least four bytes echoed inside an otherwise
    /// safe header value (for example an opaque live key returned in `x-request-id`
    /// by a routing proxy) is replaced with `[REDACTED]` before the event is built.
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
            .find_map(|name| safe.get(*name))
            .cloned()
            .filter(|request_id| !request_id.is_empty());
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
/// A header is exposed only when its lowercase name appears in the strict positive
/// allowlist (exact names, or known-safe telemetry prefixes that are additionally
/// free of every forbidden credential-bearing substring), is ASCII, and is at most
/// [`MAX_RESPONSE_HEADER_NAME_BYTES`] bytes; every other name is dropped
/// fail-closed. Its value must be a single visible-ASCII value of at most
/// [`MAX_RESPONSE_HEADER_VALUE_BYTES`] bytes, and is then scrubbed through
/// [`Redactor::redact_file_content`] so credential shapes embedded in otherwise-safe
/// headers (for example a bearer token echoed by a routing proxy) are masked.
/// Repeated, oversized, or non-UTF-8 headers are dropped entirely, and at most
/// [`MAX_RESPONSE_HEADERS`] headers are retained.
#[must_use]
pub fn safe_response_headers(headers: &reqwest::header::HeaderMap) -> BTreeMap<String, String> {
    safe_response_headers_with_secrets(headers, &[])
}

/// Extract the safe response-header subset, additionally scrubbing active secrets.
///
/// Behaves exactly like [`safe_response_headers`] but also masks every non-empty
/// active request credential of at least four bytes that a provider or proxy echoes
/// inside an allowlisted header value.
#[must_use]
pub fn safe_response_headers_with_secrets(
    headers: &reqwest::header::HeaderMap,
    active_secrets: &[&str],
) -> BTreeMap<String, String> {
    let mut collected: BTreeMap<String, Option<String>> = BTreeMap::new();
    for (name, value) in headers {
        let name = name.as_str();
        if !is_exposed_response_header_name(name) {
            continue;
        }
        let text = safe_response_header_value(value, active_secrets);
        match collected.entry(name.to_owned()) {
            Entry::Occupied(mut occupied) => {
                // A repeated header is dropped entirely rather than first-wins.
                *occupied.get_mut() = None;
            }
            Entry::Vacant(vacant) => {
                vacant.insert(text);
            }
        }
    }
    let mut safe = BTreeMap::new();
    for (name, value) in collected {
        if let Some(value) = value
            && safe.len() < MAX_RESPONSE_HEADERS
        {
            safe.insert(name, value);
        }
    }
    safe
}

fn is_exposed_response_header_name(name: &str) -> bool {
    if name.len() > MAX_RESPONSE_HEADER_NAME_BYTES || !name.is_ascii() {
        return false;
    }
    // Exact allowlisted names are trusted even when they mention a credential word
    // (`x-ratelimit-*-tokens`); the forbidden-substring defense below applies to
    // open-ended prefix matches so a future `x-litellm-api-key` can never slip in.
    if ALLOWED_RESPONSE_HEADER_NAMES.contains(&name) {
        return true;
    }
    if FORBIDDEN_HEADER_NAME_SUBSTRINGS
        .iter()
        .any(|fragment| name.contains(fragment))
    {
        return false;
    }
    ALLOWED_RESPONSE_HEADER_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

fn safe_response_header_value(
    value: &reqwest::header::HeaderValue,
    active_secrets: &[&str],
) -> Option<String> {
    if value.len() > MAX_RESPONSE_HEADER_VALUE_BYTES {
        return None;
    }
    // `to_str` rejects non-visible-ASCII bytes, so control characters never pass.
    let text = value.to_str().ok()?;
    let scope = active_secret_scope(active_secrets);
    let mut redacted = text.to_owned();
    for secret in active_secrets {
        if secret.len() >= MIN_LITERAL_SECRET_REDACTION_BYTES {
            redacted = redacted.replace(secret, REDACTED);
        }
    }
    Some(Redactor::redact_file_content(&redacted, scope.as_ref()))
}

fn active_secret_scope(active_secrets: &[&str]) -> Option<hermes_core::SecretScope> {
    if active_secrets.is_empty() {
        return None;
    }
    let mut scope = hermes_core::SecretScope::in_memory();
    for (index, secret) in active_secrets.iter().enumerate() {
        let _ = scope.set(&format!("ACTIVE_CREDENTIAL_{index}"), *secret);
    }
    Some(scope)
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

static REGISTERED_OBSERVERS: LazyLock<RwLock<Vec<LlmHttpResponseObserver>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Handle that removes one process-wide observer registration on drop.
#[derive(Debug)]
pub struct LlmHttpResponseObserverGuard {
    observer: LlmHttpResponseObserver,
}

impl Drop for LlmHttpResponseObserverGuard {
    fn drop(&mut self) {
        let Ok(mut registered) = REGISTERED_OBSERVERS.write() else {
            return;
        };
        registered.retain(|observer| !Arc::ptr_eq(&observer.callback, &self.observer.callback));
    }
}

/// Register a process-wide `llm_http_response` observer.
///
/// The returned guard removes the registration when dropped, so plugins and
/// runtimes can subscribe without changing any provider construction site. The
/// registry lock is never held across an observer callback, so an observer may
/// register or unregister observers of its own.
pub fn register_llm_http_response_observer(
    observer: LlmHttpResponseObserver,
) -> LlmHttpResponseObserverGuard {
    match REGISTERED_OBSERVERS.write() {
        Ok(mut registered) => registered.push(observer.clone()),
        Err(poisoned) => poisoned.into_inner().push(observer.clone()),
    }
    LlmHttpResponseObserverGuard { observer }
}

fn registered_observers() -> Vec<LlmHttpResponseObserver> {
    let registered = match REGISTERED_OBSERVERS.read() {
        Ok(registered) => registered,
        Err(poisoned) => poisoned.into_inner(),
    };
    registered.clone()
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
