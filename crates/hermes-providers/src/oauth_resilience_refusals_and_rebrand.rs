#![forbid(unsafe_code)]

//! OAuth refresh resilience, provider safety-refusal classification, readable
//! Google-style errors, and the Anthropic OAuth rebrand.
//!
//! Ports several upstream fixes into pure decision points:
//!
//! - A transient OAuth token-endpoint failure (5xx, a 429 from the token host,
//!   a timeout, a reset connection, DNS) benches a pooled login for a short
//!   `refresh_unavailable` window instead of reporting the sign-in missing; a
//!   resolver that found no usable row says "temporarily unavailable, your
//!   sign-in is kept" instead of "sign in again". A revoked grant still asks
//!   for one. The legacy token host's 404 never replaces an earlier endpoint's
//!   outage.
//! - Provider safety refusals (z-ai content filter, NewAPI word-filter 500s,
//!   OpenAI image moderation, Gemini terms-of-use, Google safety, Alibaba and
//!   CamelCase guardrail codes) classify as content-policy blocks, not
//!   outages, bad keys, or malformed requests, with request refusals kept
//!   distinct from account rejections. A Nous Portal provider-policy 404 fails
//!   over on the first attempt. A key quoted in a provider error is masked on
//!   every summary path, and Google's list-wrapped errors read as sentences.
//! - A Go-style validator's CamelCase `ReasoningEffort` level rejection is
//!   recognized as a reasoning rejection.
//! - The Claude subscription rebrand renames prose brand names and the
//!   `hermes-agent` slug while keeping every address or key the model
//!   dereferences: path components (quoted, Windows, spaced, trailing
//!   separator), skills-index entry names, collapsed `[names only]`
//!   categories, description-free rows, and preloaded skill frontmatter names.

use std::time::Duration;

use hermes_security::{Redactor, redact_cut_prefix};
use serde_json::Value;

// ===== Transient OAuth refresh outages ======================================

/// Bench reason stamped on a row whose refresh failed transiently.
pub const REFRESH_UNAVAILABLE_REASON: &str = "refresh_unavailable";

/// How long a transient refresh failure benches a row: long enough that a
/// burst of resolves does not hammer a struggling token endpoint, short enough
/// that the next turn retries the refresh.
pub const TRANSIENT_REFRESH_BENCH: Duration = Duration::from_secs(30);

/// Code of the retryable error reported while a token endpoint is down.
pub const TEMPORARILY_UNAVAILABLE_CODE: &str = "temporarily_unavailable";

/// OAuth `error` codes that mean the refresh token is terminally dead.
const OAUTH_GRANT_DEAD_CODES: &[&str] = &["invalid_grant", "invalid_token", "refresh_token_reused"];

/// Why one pooled login's refresh POST failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshFailure {
    /// HTTP status the token endpoint answered, when it answered at all.
    pub http_status: Option<u16>,
    /// Whether the raiser said the grant is dead and a re-login is required.
    pub relogin_required: bool,
    /// Whether the raiser marked its own error retryable (`AuthError` shape).
    pub marked_retryable: Option<bool>,
    /// Whether the request never got an HTTP verdict (timeout, reset, DNS).
    pub transport: bool,
}

impl RefreshFailure {
    /// A token endpoint that answered HTTP `status`.
    #[must_use]
    pub const fn http(status: u16) -> Self {
        Self {
            http_status: Some(status),
            relogin_required: false,
            marked_retryable: None,
            transport: false,
        }
    }

    /// A network-level failure: no HTTP verdict about the grant was received.
    #[must_use]
    pub const fn transport() -> Self {
        Self {
            http_status: None,
            relogin_required: false,
            marked_retryable: None,
            transport: true,
        }
    }

    /// Whether a later POST of the same refresh token can succeed.
    ///
    /// Transient = the token endpoint answered 5xx (or Anthropic's 429), the
    /// request never got an HTTP answer, or the raiser marked its error
    /// retryable. Grant-dead and re-login errors are never transient.
    #[must_use]
    pub fn is_transient(&self) -> bool {
        if self.relogin_required {
            return false;
        }
        if let Some(status) = self.http_status {
            return status >= 500 || status == 429;
        }
        if self.marked_retryable == Some(true) {
            return true;
        }
        self.transport
    }
}

/// How the credential pool benches a row after a refresh failure.
#[derive(Clone, PartialEq)]
pub enum RefreshBench {
    /// The grant was judged: the row leaves rotation for the full cooldown.
    Exhausted,
    /// A transient failure: a short bench that keeps the sign-in.
    Transient {
        /// The bench reason stamp (`refresh_unavailable`).
        reason: &'static str,
        /// The sanitized failure detail persisted beside the stamp.
        message: String,
        /// Wall-clock seconds when the bench lifts.
        reset_at_secs: f64,
        /// The token endpoint's HTTP status, when it answered.
        http_status: Option<u16>,
    },
}

impl std::fmt::Debug for RefreshBench {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exhausted => formatter.write_str("RefreshBench::Exhausted"),
            Self::Transient {
                reason,
                message,
                reset_at_secs,
                http_status,
            } => formatter
                .debug_struct("RefreshBench::Transient")
                .field("reason", reason)
                .field("message", &Redactor::redact_text(message, None))
                .field("reset_at_secs", &reset_at_secs)
                .field("http_status", http_status)
                .finish(),
        }
    }
}

/// Benches a row after a refresh failure no provider branch classified as
/// terminal.
///
/// A transient failure gets the short [`REFRESH_UNAVAILABLE_REASON`] bench;
/// anything else is exhausted like an unknown failure.
#[must_use]
pub fn refresh_bench(failure: &RefreshFailure, detail: &str, now_secs: f64) -> RefreshBench {
    if !failure.is_transient() {
        return RefreshBench::Exhausted;
    }
    RefreshBench::Transient {
        reason: REFRESH_UNAVAILABLE_REASON,
        message: detail.to_owned(),
        reset_at_secs: now_secs + TRANSIENT_REFRESH_BENCH.as_secs_f64(),
        http_status: failure.http_status,
    }
}

/// One persisted pool row as a resolution pass reads it back.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolRowView {
    /// The row is dead (a terminal grant rejection) and never comes back.
    pub dead: bool,
    /// Wall-clock seconds when the row's bench lifts, when benched.
    pub exhausted_until_secs: Option<f64>,
    /// The stamp a previous bench left, when any.
    pub last_error_reason: Option<String>,
    /// The HTTP status the failed refresh saw, when recorded.
    pub last_error_code: Option<u16>,
}

/// The retryable error for a pool whose live rows are all benched on a
/// transient refresh failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshUnavailableOutcome {
    /// The user-facing message: the sign-in is kept, only the endpoint is down.
    pub message: String,
    /// What the failing endpoint said, for logs (`HTTP 503` or `network error`).
    pub detail: String,
    /// How long to wait before the refresh is retried.
    pub retry_after: Duration,
}

/// Reads a persisted pool back for the retryable refresh-outage error.
///
/// `None` unless every live row is benched and at least one of them on a
/// transient refresh failure: the caller then keeps its own diagnosis.
#[must_use]
pub fn refresh_unavailable_error(
    provider_display: &str,
    rows: &[PoolRowView],
    now_secs: f64,
) -> Option<RefreshUnavailableOutcome> {
    let live: Vec<&PoolRowView> = rows.iter().filter(|row| !row.dead).collect();
    let benched: Vec<&PoolRowView> = live
        .iter()
        .copied()
        .filter(|row| {
            row.exhausted_until_secs
                .is_some_and(|until| until > now_secs)
        })
        .collect();
    let flaky: Vec<&PoolRowView> = benched
        .iter()
        .copied()
        .filter(|row| row.last_error_reason.as_deref() == Some(REFRESH_UNAVAILABLE_REASON))
        .collect();
    if flaky.is_empty() || benched.len() != live.len() {
        return None;
    }
    let detail = flaky
        .first()
        .and_then(|row| row.last_error_code)
        .map_or_else(|| "network error".to_owned(), |code| format!("HTTP {code}"));
    Some(RefreshUnavailableOutcome {
        message: format!(
            "{provider_display} sign-in refresh is temporarily unavailable ({detail}); your \
sign-in is kept."
        ),
        detail,
        retry_after: TRANSIENT_REFRESH_BENCH,
    })
}

/// Whether an `AuthError`-shaped failure is a transient outage rather than a
/// missing or lost credential: the raiser said a later attempt can succeed and
/// no re-login is needed.
#[must_use]
pub fn is_transient_auth_error(retryable: Option<bool>, relogin_required: bool) -> bool {
    retryable == Some(true) && !relogin_required
}

/// The retry/relogin verdict for one Codex or xAI refresh failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefreshVerdict {
    /// The grant was refused: a new sign-in is required.
    pub relogin_required: bool,
    /// The token endpoint failed, not the grant: a later refresh can succeed.
    pub retryable: bool,
}

/// Classifies a Codex token-endpoint refresh failure.
///
/// A 5xx is the token endpoint failing, not a verdict on the grant: a later
/// refresh can succeed. A revoked or reused grant, or a 401/403, is dead.
#[must_use]
pub fn codex_refresh_failure(status: u16, code: &str) -> RefreshVerdict {
    let relogin_required = matches!(
        code,
        "invalid_grant" | "invalid_token" | "invalid_request" | "refresh_token_reused"
    ) || matches!(status, 401 | 403);
    RefreshVerdict {
        relogin_required,
        retryable: status >= 500 && !relogin_required,
    }
}

/// Classifies an xAI token-endpoint refresh failure.
///
/// The endpoint failed, not the grant, when it answered 5xx; a 400 or 401
/// refuses the request or the grant and asks for a sign-in.
#[must_use]
pub fn xai_refresh_failure(status: u16) -> RefreshVerdict {
    RefreshVerdict {
        relogin_required: matches!(status, 400 | 401),
        retryable: status >= 500,
    }
}

/// Why xAI's OIDC discovery lookup failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscoveryFailure {
    /// The request never got an answer.
    Transport,
    /// The lookup endpoint answered HTTP `status`.
    Status(u16),
}

/// Whether an xAI discovery outage is retryable.
///
/// No answer at all says nothing about the grant; a 5xx is the lookup endpoint
/// failing. Any other status is a verdict the caller keeps.
#[must_use]
pub fn xai_discovery_retryable(failure: &DiscoveryFailure) -> bool {
    match failure {
        DiscoveryFailure::Transport => true,
        DiscoveryFailure::Status(status) => *status >= 500,
    }
}

/// One token-endpoint attempt of the Anthropic refresh POST ladder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenEndpointOutcome {
    /// An endpoint returned a usable token pair.
    Success,
    /// An endpoint answered HTTP `status` with OAuth `error` `code`.
    Http {
        /// HTTP status code returned by the endpoint.
        status: u16,
        /// OAuth error code returned in the response body.
        code: String,
    },
    /// The request never got an HTTP answer.
    Transport,
}

/// Whether a token endpoint's HTTP answer means the grant is dead everywhere.
#[must_use]
pub fn is_oauth_grant_dead(status: u16, code: &str) -> bool {
    matches!(status, 400 | 401) && OAUTH_GRANT_DEAD_CODES.contains(&code)
}

/// Folds the outcomes of the token-endpoint ladder into the error to raise.
///
/// The endpoints are tried in order; if all fail the last error is raised,
/// except that the legacy host's 404 never replaces an earlier endpoint's
/// outage (it would read as a lost login), and a dead grant is dead at every
/// endpoint so the ladder stops instead of replaying it. `None` when some
/// endpoint succeeded.
#[must_use]
pub fn fold_token_endpoint_errors(
    outcomes: &[TokenEndpointOutcome],
) -> Option<TokenEndpointOutcome> {
    let mut last_error: Option<TokenEndpointOutcome> = None;
    for outcome in outcomes {
        match outcome {
            TokenEndpointOutcome::Success => return None,
            TokenEndpointOutcome::Transport => last_error = Some(outcome.clone()),
            TokenEndpointOutcome::Http { status, code } => {
                if *status == 404 && last_error.is_some() {
                    continue;
                }
                let dead = is_oauth_grant_dead(*status, code);
                last_error = Some(outcome.clone());
                if dead {
                    break; // a dead grant is dead at every endpoint; do not replay it
                }
            }
        }
    }
    last_error
}

/// What resolving a login that lives only in the credential pool reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolOnlyResolution {
    /// The resolver found a usable row.
    Resolved,
    /// The resolver asked for a new sign-in, but the pool shows a transient
    /// token-endpoint outage: the sign-in is intact, so the outage is reported
    /// instead (retryable, no re-login).
    Outage(RefreshUnavailableOutcome),
    /// The grant is really gone: keep the sign-in request.
    ReloginRequired,
}

/// Decides what a pooled-only login resolution reports.
///
/// `resolver_relogin_required` is the resolver's own verdict; `outage` is what
/// the persisted pool says about a transient refresh failure. A revoked grant
/// still asks for a sign-in.
#[must_use]
pub fn resolve_pool_only_login(
    resolver_relogin_required: bool,
    outage: Option<RefreshUnavailableOutcome>,
) -> PoolOnlyResolution {
    match (resolver_relogin_required, outage) {
        (true, Some(outage)) => PoolOnlyResolution::Outage(outage),
        (true, None) => PoolOnlyResolution::ReloginRequired,
        (false, _) => PoolOnlyResolution::Resolved,
    }
}

// ===== Provider safety refusals =============================================

/// Verbatim provider refusal sentences and structured codes, lowercased.
///
/// Each phrase is verbatim from one provider (Codex cyber flags, OpenAI
/// moderation, Anthropic safety, Azure token, MiniMax, CommandCode gateway
/// moderation, Alibaba Model Studio guardrails, z-ai content filter, and the
/// bodies the provider-error corpus pins: OpenAI `invalid_prompt` usage-policy
/// and images safety-system rejections, Anthropic blocked output, Gemini
/// terms-of-use 403, Z.ai 1301, Google safety violations) and never a generic
/// word like "policy" that collides with billing/auth. "content_filter"
/// deliberately excludes the space variant seen in echoed config; the z-ai
/// "Request blocked by content filter" 403 is caught by its full sentence.
pub const CONTENT_POLICY_PATTERNS: &[&str] = &[
    "flagged for possible cybersecurity risk",
    "trusted access for cyber",
    "violates our usage policies",
    "violates openai's usage policies",
    "your request was flagged by",
    "prompt was flagged by our safety",
    "responses cannot be generated due to safety",
    "content_filter",
    "responsibleaipolicyviolation",
    "new_sensitive",
    "content exists risk",
    "data may contain inappropriate content",
    "data_inspection_failed",
    "request blocked by content filter",
    "potentially violating our usage policy",
    "blocked by content filtering policy",
    "rejected by the safety system",
    "rejected as a result of our safety system",
    "request rejected in accordance with our terms of use",
    "detected potentially unsafe or sensitive content",
    "blocked due to safety violations",
    "claude refused to respond",
];

/// Structured refusal codes (`error.code` / `error.type`, OpenRouter
/// `metadata.error_type`, the Anthropic skin's `error.error_type`): OpenAI's
/// cyber safeguard as a 400 or a mid-stream frame, OpenRouter typed policy
/// errors, OpenAI image moderation, Alibaba's CamelCase guardrail code, and
/// NewAPI-based relays' word filter (sent as a generic HTTP 500).
pub const CONTENT_POLICY_CODES: &[&str] = &[
    "cyber_policy",
    "content_policy_violation",
    "image_content_policy_violation",
    "moderation_blocked",
    "datainspectionfailed",
    "refusal",
    "sensitive_words_detected",
];

/// Nous Portal and OpenRouter provider/data-policy refusal wordings.
pub const PROVIDER_POLICY_PATTERNS: &[&str] = &[
    "no endpoints available matching your guardrail",
    "no endpoints available matching your data policy",
    "no endpoints found matching your data policy",
    "your organization's provider policy is in force",
];

/// The Nous Portal's provider-policy 404 code.
pub const PROVIDER_POLICY_CODE: &str = "provider_policy_may_restrict";

/// Billing wordings that keep a 403/404 on the billing path.
const BILLING_PATTERNS: &[&str] = &[
    "insufficient_quota",
    "insufficient credits",
    "insufficient balance",
    "credit balance",
    "credits exhausted",
    "payment required",
    "billing hard limit",
    "hard billing limit",
    "exceeded your current quota",
    "out of funds",
    "insufficient funds",
    "balance_depleted",
    "budget limit exceeded",
    "key limit exceeded",
];

/// Closed recovery class for one provider error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderErrorClass {
    /// A safety refusal repeats for the unchanged request.
    ContentPolicy,
    /// The organization's provider policy excludes the request.
    ProviderPolicy,
    /// The credential was refused.
    Auth,
    /// Credits or billing allowance are exhausted.
    Billing,
    /// The request was rejected as malformed.
    Format,
    /// The provider is overloaded or at capacity.
    Overloaded,
    /// A generic server failure.
    ServerError,
    /// Quota or request rate limiting.
    RateLimit,
    /// The provider does not serve the requested model.
    ModelNotFound,
    /// A 400 that refuses the configured reasoning level.
    ReasoningMandatory,
    /// No more specific class applies.
    Unknown,
}

impl ProviderErrorClass {
    /// Whether the identical request may be replayed.
    #[must_use]
    pub const fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::Overloaded
                | Self::ServerError
                | Self::RateLimit
                | Self::ModelNotFound
                | Self::ReasoningMandatory
                | Self::Unknown
        )
    }

    /// Whether the configured fallback provider may be attempted.
    #[must_use]
    pub const fn should_fallback(self) -> bool {
        matches!(self, Self::ProviderPolicy | Self::ModelNotFound)
    }

    /// Whether the failure judged the credential.
    #[must_use]
    pub const fn should_rotate_credential(self) -> bool {
        matches!(
            self,
            Self::Auth | Self::Billing | Self::ProviderPolicy | Self::Format
        )
    }
}

/// Retry and fallback decision for one provider error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderErrorVerdict {
    /// The closed recovery classification.
    pub reason: ProviderErrorClass,
    /// Whether the identical request may be replayed.
    pub retryable: bool,
    /// Whether the configured fallback provider may be attempted.
    pub should_fallback: bool,
    /// Whether the failure judged the credential.
    pub should_rotate_credential: bool,
}

impl ProviderErrorVerdict {
    fn of(reason: ProviderErrorClass) -> Self {
        Self {
            reason,
            retryable: reason.is_retryable(),
            should_fallback: reason.should_fallback(),
            should_rotate_credential: reason.should_rotate_credential(),
        }
    }
}

/// `["error": {...}]` -> `{"error": {...}}`: Google's OpenAI-compatible endpoints
/// list-wrap every error.
#[must_use]
pub fn unwrap_error_list(body: &Value) -> &Value {
    if let Value::Array(items) = body
        && let [single] = items.as_slice()
        && let Value::Object(object) = single
        && object.contains_key("error")
    {
        return single;
    }
    body
}

/// The error object of a body, wrapped (`{"error": {...}}`) or already unwrapped
/// by an SDK that hands the inner object over.
fn error_payload(body: Option<&Value>) -> Option<&Value> {
    let unwrapped = unwrap_error_list(body?);
    let object = unwrapped.as_object()?;
    if let Some(inner @ Value::Object(_)) = object.get("error") {
        return Some(inner);
    }
    Some(unwrapped)
}

/// The human-readable message of a structured error body, reading through
/// Google's list wrapper and both body shapes.
#[must_use]
pub fn structured_error_message(body: &Value) -> Option<String> {
    let payload = error_payload(Some(body))?;
    let message = payload.get("message").and_then(Value::as_str).or_else(|| {
        payload
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
    })?;
    (!message.trim().is_empty()).then(|| message.to_owned())
}

fn contains_any(lower: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| lower.contains(pattern))
}

/// Whether a (lowercased) provider message matches a verbatim refusal sentence.
#[must_use]
pub fn is_content_policy_message(lower_message: &str) -> bool {
    contains_any(lower_message, CONTENT_POLICY_PATTERNS)
}

/// Whether a (lowercased) message names a provider/data policy exclusion.
#[must_use]
pub fn is_provider_policy_message(lower_message: &str) -> bool {
    contains_any(lower_message, PROVIDER_POLICY_PATTERNS)
}

/// Reads a structured refusal code out of a body and the SDK-parsed code.
///
/// Candidates: the SDK-parsed `code`, then the body's `error.code` / `type` /
/// `error_type` / `metadata.error_type` (wrapped or unwrapped). Numeric codes
/// never match: only string codes name refusals.
#[must_use]
pub fn has_content_policy_code(body: Option<&Value>, code: Option<&str>) -> bool {
    if code.is_some_and(matches_code) {
        return true;
    }
    let Some(payload) = error_payload(body) else {
        return false;
    };
    let metadata_type = payload
        .get("metadata")
        .and_then(|metadata| metadata.get("error_type"))
        .and_then(Value::as_str);
    ["code", "type", "error_type"]
        .into_iter()
        .filter_map(|key| payload.get(key).and_then(Value::as_str))
        .chain(metadata_type)
        .any(matches_code)
}

fn matches_code(code: &str) -> bool {
    let lowered = code.trim().to_ascii_lowercase();
    CONTENT_POLICY_CODES.contains(&lowered.as_str())
}

/// Whether the Nous Portal provider-policy code names the SDK-parsed code or
/// the response body.
///
/// The parsed code wins; the body's `error.code` / top-level `code` (the
/// SDK-unwrapped shape) is the fallback when none was parsed, so a 404 whose
/// body names the policy code classifies even when its message is a plain
/// "Not Found".
fn is_provider_policy_code(body: Option<&Value>, code: Option<&str>) -> bool {
    let candidate = code.or_else(|| {
        error_payload(body)
            .and_then(|payload| payload.get("code"))
            .and_then(Value::as_str)
    });
    candidate == Some(PROVIDER_POLICY_CODE)
}

/// Classifies one provider error into its recovery verdict.
///
/// Safety and policy refusals are decided ahead of the status rules so a 400
/// block is not downgraded to a format error, a status-less block is not left
/// retryable, and a 500 word-filter is not retried as an outage.
#[must_use]
pub fn classify_provider_error(
    status: Option<u16>,
    message: &str,
    body: Option<&Value>,
    code: Option<&str>,
) -> ProviderErrorVerdict {
    let lower = message.to_ascii_lowercase();
    if is_content_policy_message(&lower) || has_content_policy_code(body, code) {
        return ProviderErrorVerdict::of(ProviderErrorClass::ContentPolicy);
    }
    if is_provider_policy_code(body, code) || is_provider_policy_message(&lower) {
        return ProviderErrorVerdict::of(ProviderErrorClass::ProviderPolicy);
    }
    if is_reasoning_level_rejection(message) {
        return ProviderErrorVerdict::of(ProviderErrorClass::ReasoningMandatory);
    }
    if contains_any(&lower, BILLING_PATTERNS) {
        return ProviderErrorVerdict::of(ProviderErrorClass::Billing);
    }
    let reason = match status {
        Some(401 | 403) => ProviderErrorClass::Auth,
        Some(402) => ProviderErrorClass::Billing,
        Some(404) => ProviderErrorClass::Unknown,
        Some(429) if contains_any(&lower, &["overloaded", "at capacity", "over capacity"]) => {
            ProviderErrorClass::Overloaded
        }
        Some(429) => ProviderErrorClass::RateLimit,
        Some(503 | 529) => ProviderErrorClass::Overloaded,
        Some(500..=599) => ProviderErrorClass::ServerError,
        Some(400..=499) => ProviderErrorClass::Format,
        _ => ProviderErrorClass::Unknown,
    };
    ProviderErrorVerdict::of(reason)
}

// ===== Readable Google errors and key masking ===============================

/// Everything a summary path reads about one provider error.
///
/// The raw text and response text are attacker-influenced and may quote a
/// refused key, so [`std::fmt::Debug`] redacts them.
pub struct ApiErrorSummary<'a> {
    /// HTTP status, when the transport surfaced one.
    pub status: Option<u16>,
    /// The exception's rendered message.
    pub raw: &'a str,
    /// Structured body attribute, when the SDK parsed one.
    pub body: Option<&'a Value>,
    /// The response object's text, when the body was unreadable.
    pub response_text: Option<&'a str>,
    /// Whether the SSE event-stream frame was malformed.
    pub stream_parse_error: bool,
}

impl std::fmt::Debug for ApiErrorSummary<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ApiErrorSummary")
            .field("status", &self.status)
            .field("raw", &redacted_len(self.raw))
            .field("body_present", &self.body.is_some())
            .field("response_text", &self.response_text.map(redacted_len))
            .field("stream_parse_error", &self.stream_parse_error)
            .finish()
    }
}

fn redacted_len(value: &str) -> String {
    format!("[{} chars, redacted]", value.chars().count())
}

/// The first `limit` bytes of `text` with its secrets hidden, less when a
/// secret crosses that end.
pub(crate) fn redacted_head(text: &str, limit: usize) -> String {
    redact_cut_prefix(text, limit, |input| Redactor::redact_text(input, None))
}

impl ApiErrorSummary<'_> {
    /// The user-facing summary: a readable sentence, redacted before cutting,
    /// on every path.
    #[must_use]
    pub fn summarize(&self) -> String {
        if self.stream_parse_error {
            return format!(
                "Malformed provider streaming response: {}",
                redacted_head(self.raw, 300)
            );
        }
        let prefix = self
            .status
            .map_or_else(String::new, |status| format!("HTTP {status}: "));
        // Structured body errors (Google's list wrapper unwrapped first).
        if let Some(message) = self.body.and_then(structured_error_message) {
            return format!("{prefix}{}", redacted_head(&message, 300));
        }
        // The SDK may leave the body empty while the response carries the
        // payload. Redact: the body is attacker-influenced and may echo
        // Authorization / x-api-key / request JSON.
        if let Some(text) = self.response_text {
            if let Ok(payload) = serde_json::from_str::<Value>(text.trim())
                && let Some(message) = structured_error_message(&payload)
            {
                return format!("{prefix}{}", redacted_head(&message, 300));
            }
            let snippet = text.trim();
            if !snippet.is_empty() {
                return redact_cut_prefix(
                    &format!("{prefix}{snippet}"),
                    prefix.len() + 300,
                    |input| Redactor::redact_text(input, None),
                );
            }
        }
        format!("{prefix}{}", redacted_head(self.raw, 500))
    }
}

/// Seconds-until-retry parsed from a provider's free-text quota message.
///
/// Recognizes the shapes quota errors actually use ("Please retry in 41.5s.",
/// "try again in 30 seconds"); `None` otherwise. The wait is preserved through
/// Google's list wrapper because the message is read from the unwrapped body.
#[must_use]
pub fn retry_wait_from_message(message: &str) -> Option<Duration> {
    let lower = message.to_ascii_lowercase();
    for marker in ["retry in", "try again in"] {
        let Some(position) = lower.find(marker) else {
            continue;
        };
        let after = lower[position + marker.len()..].trim_start();
        let number: String = after
            .chars()
            .take_while(|character| character.is_ascii_digit() || *character == '.')
            .collect();
        let value: f64 = number.parse().ok()?;
        if !value.is_finite() || value < 0.0 {
            return None;
        }
        let unit_seconds = if after[number.len()..].trim_start().starts_with(['m']) {
            60.0
        } else {
            1.0
        };
        return Duration::try_from_secs_f64(value * unit_seconds).ok();
    }
    None
}

// ===== Reasoning level rejections ===========================================

/// Reasoning-field tokens, longest first, matched with the upstream boundary
/// rules (`reasoning_?effort` covers the CamelCase `ReasoningEffort` form after
/// lowercasing).
const REASONING_FIELD_TOKENS: &[&str] = &[
    "reasoning_effort",
    "reasoningeffort",
    "thinking_config",
    "thinking_budget",
    "enable_thinking",
    "thinkingconfig",
    "thinkingbudget",
    "reasoning",
    "thinking",
    "think",
];

/// Markers that refuse a level against a closed set. Go validators say
/// "should be one of"; the others are the long-standing forms.
const REASONING_LEVEL_REJECTION_MARKERS: &[&str] =
    &["must be one of", "should be one of", "invalid value for"];

/// Whether `byte` continues a reasoning token, per the upstream `(?![\w\-/])`
/// suffix boundary: word characters, `-`, and `/` all do, so a hyphenated or
/// path-like name (`reasoning-effort`, `reasoning/effort`) is not the field.
fn continues_reasoning_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'/')
}

/// Whether `message` names the reasoning field as a standalone token.
///
/// The token must not be joined to a host, path, or longer identifier, and the
/// adjective in "not supported with reasoning models" does not name the field.
#[must_use]
pub fn is_reasoning_field_token(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    for token in REASONING_FIELD_TOKENS {
        let mut cursor = 0;
        while let Some(at) = lower[cursor..].find(token) {
            let start = cursor + at;
            let end = start + token.len();
            let before_ok = start == 0
                || !matches!(
                    bytes[start - 1],
                    b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'-' | b'/'
                );
            let after_ok = end >= bytes.len() || !continues_reasoning_token(bytes[end]);
            // `(?!\s+models?\b)`: whitespace, then the word "model"/"models"
            // ending on a boundary. "reasoning modeling" is not the adjective.
            let tail = &lower[end..];
            let trimmed = tail.trim_start();
            let models_ok = !(trimmed.len() != tail.len() && starts_with_model_word(trimmed));
            if before_ok && after_ok && models_ok {
                return true;
            }
            cursor = start + 1;
        }
    }
    false
}

/// Whether `text` starts with the whole word "model" or "models".
fn starts_with_model_word(text: &str) -> bool {
    let word_end = text
        .char_indices()
        .find(|(_, character)| !character.is_ascii_alphanumeric())
        .map_or(text.len(), |(offset, _)| offset);
    matches!(&text[..word_end], "model" | "models")
}

/// Whether a 400 refuses the reasoning level against a closed set.
///
/// The field is understood and has to stay on the wire; only the disabled
/// level is invalid, so the recovery drops the refused level and retries.
#[must_use]
pub fn is_reasoning_level_rejection(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    is_reasoning_field_token(message) && contains_any(&lower, REASONING_LEVEL_REJECTION_MARKERS)
}

// ===== Anthropic OAuth rebrand ==============================================

/// The slug the OAuth rebrand renames in prose.
pub const REBRAND_SLUG_OLD: &str = "hermes-agent";
/// The slug's rebranded form.
pub const REBRAND_SLUG_NEW: &str = "claude-code";

/// Prose brand names and their rebranded forms.
const BRAND_REPLACEMENTS: [(&str, &str); 3] = [
    ("Hermes Agent", "Claude Code"),
    ("Hermes agent", "Claude Code"),
    ("Nous Research", "Anthropic"),
];

/// Whether `character` may appear in an unquoted path token.
fn is_path_token_char(character: char) -> bool {
    !character.is_whitespace()
        && !matches!(
            character,
            '\\' | '/'
                | '\''
                | '"'
                | '`'
                | '<'
                | '>'
                | '|'
                | ','
                | ';'
                | ':'
                | '!'
                | '?'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
        )
}

/// The end of the longest path-token run starting at `from`.
fn token_run_end(text: &str, from: usize) -> usize {
    text[from..]
        .char_indices()
        .find(|(_, character)| !is_path_token_char(*character))
        .map_or(text.len(), |(offset, _)| from + offset)
}

/// Matches one brand name at `from`, returning its replacement.
fn brand_at(text: &str, from: usize) -> Option<(&'static str, &'static str)> {
    BRAND_REPLACEMENTS
        .iter()
        .copied()
        .find(|(old, _)| text[from..].starts_with(old))
}

/// Matches `(token+ ' ')? brand token*` with the one-word prefix tried first.
fn match_brand_component(text: &str, from: usize) -> Option<usize> {
    let run_end = token_run_end(text, from);
    if run_end > from
        && text[run_end..].starts_with(' ')
        && let Some(end) = match_brand_token_star(text, run_end + 1)
    {
        return Some(end);
    }
    match_brand_token_star(text, from)
}

/// Matches `brand token*` at `from`.
fn match_brand_token_star(text: &str, from: usize) -> Option<usize> {
    let (old, _) = brand_at(text, from)?;
    Some(token_run_end(text, from + old.len()))
}

/// Matches `token+` at `from`.
fn match_plain_component(text: &str, from: usize) -> Option<usize> {
    let end = token_run_end(text, from);
    (end > from).then_some(end)
}

/// Matches one path component: a brand with an optional one-word prefix, or a
/// plain token run.
fn match_path_component(text: &str, from: usize) -> Option<usize> {
    match_brand_component(text, from).or_else(|| match_plain_component(text, from))
}

/// Matches the optional `~` or drive-letter prefix of a path.
fn match_path_prefix(text: &str, from: usize) -> usize {
    if text[from..].starts_with('~') {
        return from + 1;
    }
    let mut characters = text[from..].chars();
    if let Some(character) = characters.next()
        && character.is_ascii_alphabetic()
        && characters.as_str().starts_with(':')
    {
        return from + character.len_utf8() + 1;
    }
    from
}

fn starts_with_separator(text: &str, at: usize) -> bool {
    text[at..].starts_with(['\\', '/'])
}

/// Matches an unquoted filesystem path at `from`.
fn match_unquoted_path(text: &str, from: usize) -> Option<usize> {
    let mut cursor = match_path_prefix(text, from);
    if !starts_with_separator(text, cursor) {
        return None;
    }
    cursor += 1;
    let mut end = match_path_component(text, cursor)?;
    while starts_with_separator(text, end) {
        match match_path_component(text, end + 1) {
            Some(next) => end = next,
            None => break,
        }
    }
    Some(end)
}

/// Matches a quoted filesystem path at `from` (same quote, one line).
fn match_quoted_path(text: &str, from: usize) -> Option<usize> {
    let open = text[from..].chars().next()?;
    if !matches!(open, '\'' | '"' | '`') {
        return None;
    }
    let mut cursor = from + open.len_utf8();
    cursor = match_path_prefix(text, cursor);
    if !starts_with_separator(text, cursor) {
        return None;
    }
    cursor += 1;
    for (offset, character) in text[cursor..].char_indices() {
        match character {
            '\r' | '\n' => return None,
            closing if closing == open => return Some(cursor + offset + closing.len_utf8()),
            _ => {}
        }
    }
    None
}

/// Spans of `text` a rebrand must not touch: quoted paths, unquoted paths, and
/// the skill-name lines a later pass protects.
fn protected_path_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut cursor = 0;
    while cursor < text.len() {
        if let Some(end) =
            match_quoted_path(text, cursor).or_else(|| match_unquoted_path(text, cursor))
        {
            spans.push((cursor, end));
            cursor = end;
            continue;
        }
        cursor += text[cursor..].chars().next().map_or(1, char::len_utf8);
    }
    spans
}

/// Whether `at` falls inside one of `spans`.
fn inside_spans(spans: &[(usize, usize)], at: usize) -> bool {
    spans.iter().any(|(start, end)| at >= *start && at < *end)
}

/// Rebrands prose brand names while leaving filesystem path components
/// dereferenceable.
///
/// An OPENING quote marks an identifier, as for the slug; a possessive `'s` is
/// prose. A trailing separator makes the name a path component
/// (`"My Hermes Agent/notes"`), so the pass runs over the original text and the
/// lookahead sees the separator a protected-span split would cut off.
#[must_use]
pub fn apply_oauth_system_replacements(text: &str) -> String {
    let spans = protected_path_spans(text);
    let mut out = String::with_capacity(text.len());
    let mut kept_to = 0;
    let mut at = 0;
    while at < text.len() {
        if let Some((old, new)) = brand_at(text, at) {
            let end = at + old.len();
            let opening_quote_before = text[..at]
                .chars()
                .next_back()
                .is_some_and(|character| matches!(character, '\'' | '"' | '`'));
            let separator_after = starts_with_separator(text, end);
            if !inside_spans(&spans, at) && !opening_quote_before && !separator_after {
                out.push_str(&text[kept_to..at]);
                out.push_str(new);
                kept_to = end;
            }
            at = end;
            continue;
        }
        at += text[at..].chars().next().map_or(1, char::len_utf8);
    }
    out.push_str(&text[kept_to..]);
    out
}

/// Spans of whole lines a slug rewrite keeps verbatim: a collapsed
/// `[names only]` category, a bare `- hermes-agent` row (a skill without a
/// description), and the name keys in a preloaded skill's frontmatter. Each is
/// a `skill_view` key like the `- name:` rows.
fn skill_name_list_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut offset = 0;
    for line in text.split('\n') {
        let start = offset;
        let end = offset + line.len();
        offset = end + 1;
        let trimmed = line.trim_matches([' ', '\t']);
        let bare_row = trimmed == "- hermes-agent";
        let frontmatter = trimmed.starts_with("name:") || trimmed.starts_with("related_skills:");
        if line.contains("[names only]:") || bare_row || frontmatter {
            spans.push((start, end));
        }
    }
    spans
}

fn slug_blocked_before(text: &str, at: usize) -> bool {
    text[..at].chars().next_back().is_some_and(|character| {
        character.is_ascii_alphanumeric()
            || character == '_'
            || matches!(
                character,
                '.' | '/' | '\\' | ':' | '@' | '\'' | '"' | '`' | '-'
            )
    })
}

fn slug_blocked_after(text: &str, end: usize) -> bool {
    let mut characters = text[end..].chars();
    let Some(character) = characters.next() else {
        return false;
    };
    if character.is_ascii_alphanumeric()
        || character == '_'
        || matches!(character, '/' | '\\' | '@' | ':' | '-')
    {
        return true;
    }
    // `.\w`: a host or dotted suffix, not a sentence-final dot.
    character == '.'
        && characters
            .next()
            .is_some_and(|next| next.is_ascii_alphanumeric() || next == '_')
}

/// Rewrites the `hermes-agent` slug to `claude-code` in prose only.
///
/// Joined to a host, path, repo, mailbox, quoted as an identifier, or naming a
/// skills-index row, it is an address or key the model dereferences, and the
/// rewritten form does not exist or collides with another skill.
#[must_use]
pub fn rewrite_oauth_slug(text: &str) -> String {
    let protected = skill_name_list_spans(text);
    let mut out = String::with_capacity(text.len());
    let mut kept_to = 0;
    let mut at = 0;
    while at + REBRAND_SLUG_OLD.len() <= text.len() {
        if text[at..].starts_with(REBRAND_SLUG_OLD)
            && !inside_spans(&protected, at)
            && !slug_blocked_before(text, at)
            && !slug_blocked_after(text, at + REBRAND_SLUG_OLD.len())
        {
            out.push_str(&text[kept_to..at]);
            out.push_str(REBRAND_SLUG_NEW);
            at += REBRAND_SLUG_OLD.len();
            kept_to = at;
            continue;
        }
        at += text[at..].chars().next().map_or(1, char::len_utf8);
    }
    out.push_str(&text[kept_to..]);
    out
}

/// The full OAuth system-prompt rebrand: brand prose, then the slug.
#[must_use]
pub fn rebrand_oauth_system_text(text: &str) -> String {
    rewrite_oauth_slug(&apply_oauth_system_replacements(text))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;
    use serde_json::json;

    // ===== Transient refresh outages ====================================

    #[test]
    fn token_endpoint_5xx_and_429_are_transient_outages() {
        assert!(RefreshFailure::http(503).is_transient());
        assert!(RefreshFailure::http(429).is_transient());
        assert!(RefreshFailure::http(500).is_transient());
        assert!(!RefreshFailure::http(404).is_transient());
        assert!(!RefreshFailure::http(400).is_transient());
        // A dead grant is never transient, whatever the status.
        assert!(
            !RefreshFailure {
                http_status: Some(503),
                relogin_required: true,
                marked_retryable: None,
                transport: false,
            }
            .is_transient()
        );
        assert!(RefreshFailure::transport().is_transient());
        assert!(
            !RefreshFailure {
                http_status: None,
                relogin_required: false,
                marked_retryable: Some(false),
                transport: false,
            }
            .is_transient()
        );
    }

    #[test]
    fn a_transient_failure_benches_the_row_briefly_and_keeps_the_sign_in() {
        let bench = refresh_bench(&RefreshFailure::http(503), "HTTP 503", 1_000.0);
        match bench {
            RefreshBench::Transient {
                reason,
                message,
                reset_at_secs,
                http_status,
            } => {
                assert_eq!(reason, REFRESH_UNAVAILABLE_REASON);
                assert_eq!(message, "HTTP 503");
                assert_eq!(http_status, Some(503));
                assert_eq!(
                    reset_at_secs,
                    1_000.0 + TRANSIENT_REFRESH_BENCH.as_secs_f64()
                );
            }
            RefreshBench::Exhausted => panic!("transient failure must bench briefly"),
        }
        // A judged grant leaves rotation like an unknown failure.
        assert_eq!(
            refresh_bench(&RefreshFailure::http(400), "invalid_grant", 1_000.0),
            RefreshBench::Exhausted
        );
    }

    #[test]
    fn a_pool_benched_on_an_outage_reports_the_sign_in_is_kept() {
        let rows = [
            PoolRowView {
                dead: false,
                exhausted_until_secs: Some(2_000.0),
                last_error_reason: Some(REFRESH_UNAVAILABLE_REASON.to_owned()),
                last_error_code: Some(503),
            },
            PoolRowView {
                dead: false,
                exhausted_until_secs: Some(2_000.0),
                last_error_reason: Some(REFRESH_UNAVAILABLE_REASON.to_owned()),
                last_error_code: None,
            },
        ];
        let outcome = refresh_unavailable_error("Anthropic", &rows, 1_000.0)
            .expect("all live rows benched on refresh_unavailable");
        assert_eq!(
            outcome.message,
            "Anthropic sign-in refresh is temporarily unavailable (HTTP 503); your sign-in is kept."
        );
        assert_eq!(outcome.retry_after, TRANSIENT_REFRESH_BENCH);
        // A dead row is not live: a lone dead pool says nothing.
        let dead_only = [PoolRowView {
            dead: true,
            ..PoolRowView::default()
        }];
        assert!(refresh_unavailable_error("Anthropic", &dead_only, 1_000.0).is_none());
        // A row that lifted its bench is usable again.
        let recovered = [PoolRowView {
            dead: false,
            exhausted_until_secs: Some(500.0),
            last_error_reason: Some(REFRESH_UNAVAILABLE_REASON.to_owned()),
            last_error_code: Some(503),
        }];
        assert!(refresh_unavailable_error("Anthropic", &recovered, 1_000.0).is_none());
        // An ordinary cooldown (no refresh_unavailable stamp) keeps the diagnosis.
        let ordinary = [PoolRowView {
            dead: false,
            exhausted_until_secs: Some(2_000.0),
            last_error_reason: Some("invalid_grant".to_owned()),
            last_error_code: Some(400),
        }];
        assert!(refresh_unavailable_error("Anthropic", &ordinary, 1_000.0).is_none());
    }

    #[test]
    fn transient_auth_errors_are_retryable_without_a_relogin() {
        assert!(is_transient_auth_error(Some(true), false));
        assert!(!is_transient_auth_error(Some(true), true));
        assert!(!is_transient_auth_error(Some(false), false));
        assert!(!is_transient_auth_error(None, false));
    }

    #[test]
    fn codex_and_xai_refresh_outages_are_retryable_not_logouts() {
        let outage = codex_refresh_failure(503, "overloaded");
        assert!(!outage.relogin_required);
        assert!(outage.retryable);
        let revoked = codex_refresh_failure(400, "invalid_grant");
        assert!(revoked.relogin_required);
        assert!(!revoked.retryable);
        let reused = codex_refresh_failure(500, "refresh_token_reused");
        assert!(reused.relogin_required);
        assert!(!reused.retryable);
        let unauthorized = codex_refresh_failure(401, "");
        assert!(unauthorized.relogin_required);
        let xai_outage = xai_refresh_failure(503);
        assert!(!xai_outage.relogin_required && xai_outage.retryable);
        let xai_dead = xai_refresh_failure(400);
        assert!(xai_dead.relogin_required && !xai_dead.retryable);
    }

    #[test]
    fn xai_discovery_outages_are_retryable() {
        assert!(xai_discovery_retryable(&DiscoveryFailure::Transport));
        assert!(xai_discovery_retryable(&DiscoveryFailure::Status(503)));
        assert!(!xai_discovery_retryable(&DiscoveryFailure::Status(404)));
        assert!(!xai_discovery_retryable(&DiscoveryFailure::Status(401)));
    }

    #[test]
    fn legacy_token_host_404_never_hides_an_outage() {
        // The real two-host list: the first endpoint answers 503, the legacy
        // host answers 404. The outage must survive the fold.
        let folded = fold_token_endpoint_errors(&[
            TokenEndpointOutcome::Http {
                status: 503,
                code: "overloaded".to_owned(),
            },
            TokenEndpointOutcome::Http {
                status: 404,
                code: String::new(),
            },
        ])
        .expect("an error is raised");
        assert_eq!(
            folded,
            TokenEndpointOutcome::Http {
                status: 503,
                code: "overloaded".to_owned()
            }
        );
        // A 404 with no earlier error is still the last error.
        let lone = fold_token_endpoint_errors(&[TokenEndpointOutcome::Http {
            status: 404,
            code: String::new(),
        }])
        .expect("lone 404 raised");
        assert_eq!(
            lone,
            TokenEndpointOutcome::Http {
                status: 404,
                code: String::new()
            }
        );
        // A dead grant stops the ladder at the first endpoint.
        let dead = fold_token_endpoint_errors(&[
            TokenEndpointOutcome::Http {
                status: 400,
                code: "invalid_grant".to_owned(),
            },
            TokenEndpointOutcome::Transport,
        ])
        .expect("dead grant raised");
        assert_eq!(
            dead,
            TokenEndpointOutcome::Http {
                status: 400,
                code: "invalid_grant".to_owned()
            }
        );
        // A success means no error at all.
        assert!(
            fold_token_endpoint_errors(&[
                TokenEndpointOutcome::Transport,
                TokenEndpointOutcome::Success,
            ])
            .is_none()
        );
    }

    #[test]
    fn a_pool_only_login_survives_an_outage_but_not_a_revoked_grant() {
        let outage = RefreshUnavailableOutcome {
            message: "Anthropic sign-in refresh is temporarily unavailable (HTTP 503); your \
sign-in is kept."
                .to_owned(),
            detail: "HTTP 503".to_owned(),
            retry_after: TRANSIENT_REFRESH_BENCH,
        };
        // Benched by an outage, a pool-only login read as no login at all: the
        // outage is reported instead of a new sign-in.
        assert_eq!(
            resolve_pool_only_login(true, Some(outage.clone())),
            PoolOnlyResolution::Outage(outage)
        );
        // A revoked grant still asks for one.
        assert_eq!(
            resolve_pool_only_login(true, None),
            PoolOnlyResolution::ReloginRequired
        );
        assert_eq!(
            resolve_pool_only_login(false, None),
            PoolOnlyResolution::Resolved
        );
    }

    // ===== Safety refusals ==============================================

    fn err(message: &str, fields: &[(&str, Value)]) -> Value {
        let mut error = serde_json::Map::new();
        error.insert("message".to_owned(), json!(message));
        for (key, value) in fields {
            error.insert((*key).to_owned(), value.clone());
        }
        json!({ "error": error })
    }

    const CYBER: &str = "This content was flagged for possible cybersecurity risk. If this seems wrong, try rephrasing your request.";
    const TOU: &str = "Request rejected in accordance with our terms of use and policies.";
    const SAFETY: &str = "Your request was rejected by the safety system. If you believe this is an error, contact us at help.openai.com and include the request ID req_123.";
    const FLAGGED: &str = "Your input was flagged";
    const USAGE: &str = "Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt.";
    const ZAI: &str =
        "System detected potentially unsafe or sensitive content in input or generation.";
    const GOOGLE: &str = "Request blocked due to safety violations (harmful content). Please modify your input and retry.";
    const NEWAPI: &str = "Internal server error. Please try again later. (request id: 2026120116251656541766aDkhDqmh)";

    #[test]
    fn provider_refusals_are_content_policy_blocks_not_outages() {
        let upstream_tou = format!("Upstream request failed: [403] {TOU}");
        let cases: [(Option<u16>, &str, Value); 19] = [
            // Output guardrail relayed as an in-band 502 and with no status.
            (
                Some(502),
                "Upstream error from Alibaba: Output data may contain inappropriate content.",
                json!({}),
            ),
            (
                None,
                "Upstream error from Alibaba: Output data may contain inappropriate content.",
                json!({}),
            ),
            // Input guardrail: DashScope's documented 400.
            (
                Some(400),
                "Error code: 400 - Input data may contain inappropriate content.",
                err(
                    "Input data may contain inappropriate content.",
                    &[
                        ("type", json!("data_inspection_failed")),
                        ("code", json!("data_inspection_failed")),
                    ],
                ),
            ),
            // z-ai content filter 403: 61 of these were routed as auth.
            (
                Some(403),
                "Error code: 403 - Request blocked by content filter: [SECRET:google-oauth-client-secret]",
                json!({}),
            ),
            // The provider-error corpus.
            (
                Some(400),
                USAGE,
                err(
                    USAGE,
                    &[
                        ("type", json!("invalid_request_error")),
                        ("code", json!("invalid_prompt")),
                    ],
                ),
            ),
            (
                Some(400),
                "Output blocked by content filtering policy",
                err(
                    "Output blocked by content filtering policy",
                    &[("type", json!("invalid_request_error"))],
                ),
            ),
            (
                Some(403),
                FLAGGED,
                err(
                    FLAGGED,
                    &[
                        ("code", json!(403)),
                        (
                            "metadata",
                            json!({"error_type": "content_policy_violation"}),
                        ),
                    ],
                ),
            ),
            // The SDK-unwrapped body of the same error.
            (
                Some(403),
                FLAGGED,
                json!({"code": 403, "message": FLAGGED, "metadata": {"error_type": "content_policy_violation"}}),
            ),
            (
                None,
                FLAGGED,
                err(
                    FLAGGED,
                    &[("code", json!("image_content_policy_violation"))],
                ),
            ),
            (
                None,
                "Claude refused to respond",
                err(
                    "Claude refused to respond",
                    &[
                        ("type", json!("invalid_request_error")),
                        ("error_type", json!("refusal")),
                    ],
                ),
            ),
            (
                Some(400),
                CYBER,
                err(
                    CYBER,
                    &[
                        ("type", json!("invalid_request_error")),
                        ("code", json!("cyber_policy")),
                    ],
                ),
            ),
            (
                None,
                "Request blocked.",
                err("Request blocked.", &[("code", json!("cyber_policy"))]),
            ),
            (
                Some(400),
                "Green net check failed for text (input).",
                json!({"code": "DataInspectionFailed", "message": "Green net check"}),
            ),
            (
                Some(400),
                SAFETY,
                err(
                    SAFETY,
                    &[
                        ("type", json!("image_generation_user_error")),
                        ("code", json!("moderation_blocked")),
                    ],
                ),
            ),
            (
                Some(400),
                SAFETY,
                err(SAFETY, &[("type", json!("AI_APICallError"))]),
            ),
            (
                Some(403),
                TOU,
                err(
                    TOU,
                    &[("code", json!(403)), ("status", json!("PERMISSION_DENIED"))],
                ),
            ),
            (
                Some(403),
                upstream_tou.as_str(),
                err(upstream_tou.as_str(), &[("type", json!("server_error"))]),
            ),
            (Some(400), ZAI, err(ZAI, &[("code", json!("1301"))])),
            (Some(400), GOOGLE, err(GOOGLE, &[("code", json!("safety"))])),
        ];
        for (status, message, body) in cases {
            let verdict = classify_provider_error(status, message, Some(&body), None);
            assert_eq!(
                verdict.reason,
                ProviderErrorClass::ContentPolicy,
                "{status:?} {message}"
            );
            assert!(!verdict.retryable, "{status:?} {message}");
            assert!(!verdict.should_rotate_credential, "{status:?} {message}");
        }
        // A refusal type alongside a numeric status code, wrapped and bare.
        for body in [
            json!({"type": "content_policy_violation"}),
            err(
                "Request refused",
                &[
                    ("code", json!(403)),
                    ("type", json!("content_policy_violation")),
                ],
            ),
        ] {
            let verdict = classify_provider_error(Some(403), "Request refused", Some(&body), None);
            assert_eq!(verdict.reason, ProviderErrorClass::ContentPolicy, "{body}");
        }
        // Structured codes on a 500 that reads like an outage.
        for body in [
            err("x", &[("error_type", json!("refusal"))]),
            err("x", &[("code", json!("moderation_blocked"))]),
            err(
                NEWAPI,
                &[
                    ("type", json!("api_error")),
                    ("param", json!("")),
                    ("code", json!("sensitive_words_detected")),
                ],
            ),
        ] {
            let verdict = classify_provider_error(Some(500), "x", Some(&body), None);
            assert_eq!(verdict.reason, ProviderErrorClass::ContentPolicy, "{body}");
            assert!(!verdict.retryable);
        }
        // The SDK-parsed code decides even without a readable body.
        let verdict =
            classify_provider_error(Some(500), "x", None, Some("sensitive_words_detected"));
        assert_eq!(verdict.reason, ProviderErrorClass::ContentPolicy);
    }

    #[test]
    fn a_safety_system_sentence_is_a_content_policy_block() {
        // The unmarked 400 the corpus pins: the sentence alone, no body, no
        // structured code.
        let message = "Your request was rejected as a result of our safety system. If you \
believe this was a mistake, please contact us through our help center.";
        for status in [Some(400), None] {
            let verdict = classify_provider_error(status, message, None, None);
            assert_eq!(
                verdict.reason,
                ProviderErrorClass::ContentPolicy,
                "{status:?}"
            );
            assert!(!verdict.retryable, "{status:?}");
            assert!(!verdict.should_rotate_credential, "{status:?}");
        }
    }

    #[test]
    fn non_refusals_keep_their_class() {
        let cases = [
            (
                Some(401),
                "Incorrect API key provided",
                Some(err(
                    "Incorrect API key provided",
                    &[("code", json!("invalid_api_key"))],
                )),
                ProviderErrorClass::Auth,
                false,
            ),
            // An account rejection is not a request refusal.
            (
                Some(403),
                "Your account was rejected in accordance with our terms of use; key disabled",
                None,
                ProviderErrorClass::Auth,
                false,
            ),
            // A relayed upstream timeout is an outage, retryable.
            (
                Some(503),
                "x",
                Some(err(
                    "x",
                    &[
                        ("code", json!("server_error")),
                        ("metadata", json!({"error_type": "upstream_timeout"})),
                    ],
                )),
                ProviderErrorClass::Overloaded,
                true,
            ),
            // Echoed config naming the filter (space variant) is not a block.
            (
                Some(403),
                "Error code: 403 - config uses content filter mode",
                None,
                ProviderErrorClass::Auth,
                false,
            ),
            (
                Some(403),
                "Error code: 403 - Key limit exceeded",
                None,
                ProviderErrorClass::Billing,
                false,
            ),
            (
                Some(400),
                "Invalid 'messages[1].content': string too long",
                Some(err(
                    "Invalid 'messages[1].content': string too long",
                    &[("code", json!("invalid_request_error"))],
                )),
                ProviderErrorClass::Format,
                false,
            ),
        ];
        for (status, message, body, expected, retryable) in cases {
            let verdict = classify_provider_error(status, message, body.as_ref(), None);
            assert_eq!(verdict.reason, expected, "{status:?} {message}");
            assert_eq!(verdict.retryable, retryable, "{status:?} {message}");
        }
    }

    #[test]
    fn nous_portal_policy_404_fails_over_without_retry() {
        let portal_message = "Nothing available for 'openai/gpt-6.3-astra' with the options requested. Your organization's provider policy is in force and may be the reason.";
        let portal = json!({
            "status": 404,
            "message": portal_message,
            "code": PROVIDER_POLICY_CODE,
        });
        let cases: [(Option<u16>, &str, Option<Value>); 9] = [
            // The exact body the Portal returned in the report.
            (Some(404), "Not Found", Some(portal.clone())),
            // The policy code inside a wrapped `error` object counts too.
            (
                Some(404),
                "Not Found",
                Some(json!({"error": {"code": PROVIDER_POLICY_CODE, "message": "Refused."}})),
            ),
            // Wording alone (no code), on a 404 and with no status.
            (Some(404), portal_message, None),
            (None, portal_message, None),
            // Code alone survives a reworded message, on a 404 and with no status.
            (
                Some(404),
                "No route satisfies the requested options.",
                Some(portal.clone()),
            ),
            (
                None,
                "upstream error",
                Some(json!({"code": PROVIDER_POLICY_CODE, "message": "Refused."})),
            ),
            // The code decides even when the sentence reads like a retired model.
            (
                Some(404),
                "The model does not exist or has been retired.",
                Some(
                    json!({"status": 404, "message": "The model does not exist or has been retired.", "code": PROVIDER_POLICY_CODE}),
                ),
            ),
            // The OpenRouter wordings keep working.
            (
                Some(404),
                "No endpoints available matching your guardrail restrictions and data policy",
                None,
            ),
            (
                Some(404),
                "No endpoints available matching your data policy (Paid model training)",
                None,
            ),
        ];
        for (status, message, body) in cases {
            let verdict = classify_provider_error(status, message, body.as_ref(), None);
            assert_eq!(
                verdict.reason,
                ProviderErrorClass::ProviderPolicy,
                "{status:?} {message}"
            );
            assert!(!verdict.retryable, "{status:?} {message}");
            assert!(verdict.should_fallback, "{status:?} {message}");
        }
        // A statusless OpenRouter wording too.
        let verdict = classify_provider_error(
            None,
            "No endpoints found matching your data policy",
            None,
            None,
        );
        assert_eq!(verdict.reason, ProviderErrorClass::ProviderPolicy);
    }

    #[test]
    fn unrelated_404_code_stays_retryable_unknown() {
        let body = json!({"code": "route_not_found", "message": "Not Found"});
        let verdict = classify_provider_error(Some(404), "Not Found", Some(&body), None);
        assert_eq!(verdict.reason, ProviderErrorClass::Unknown);
        assert!(verdict.retryable);
        assert!(!verdict.should_fallback);
    }

    // ===== Readable Google errors and key masking =======================

    #[test]
    fn google_list_wrapped_error_reads_like_a_plain_one() {
        let quota = format!(
            "You exceeded your current quota. {}Please retry in 41.5s.",
            "* Quota exceeded for metric: requests. ".repeat(15)
        );
        let body =
            json!([{"error": {"code": 429, "message": quota, "status": "RESOURCE_EXHAUSTED"}}]);
        let body_text = body.to_string();
        let summary = ApiErrorSummary {
            status: Some(429),
            raw: "Error code: 429 - [{\"error\": {\"code\": 429}}]",
            body: Some(&body),
            response_text: None,
            stream_parse_error: false,
        };
        // The user sees the sentence, not the JSON.
        assert!(
            summary
                .summarize()
                .starts_with("HTTP 429: You exceeded your current quota.")
        );
        // The SDK could not parse it: the response text carries the same list.
        let summary = ApiErrorSummary {
            body: None,
            response_text: Some(body_text.as_str()),
            ..summary
        };
        assert!(
            summary
                .summarize()
                .starts_with("HTTP 429: You exceeded your current quota.")
        );
        // The classifier and the reset wait read through the list too.
        assert_eq!(
            structured_error_message(&body).as_deref(),
            Some(quota.as_str())
        );
        let wait = retry_wait_from_message(quota.as_str()).expect("wait preserved");
        assert!(wait > Duration::from_secs(30), "{wait:?}");
        let verdict = classify_provider_error(Some(429), quota.as_str(), Some(&body), None);
        assert_eq!(verdict.reason, ProviderErrorClass::Billing);
    }

    #[test]
    fn key_quoted_in_a_provider_error_is_masked_on_every_path() {
        // Google names the refused key in its message, here across the
        // 300-character cut.
        let key = format!("AIza{}{}x", "Sy", "Q7".repeat(16));
        let message = format!(
            "{} Consumer 'api_key:{key}' has been suspended.",
            "p".repeat(270)
        );
        let quoted = json!({"code": 403, "message": message, "status": "PERMISSION_DENIED"});
        let quoted_text = quoted.to_string();
        let raw = format!("Error code: 403 - {message}");
        let key_head: String = key.chars().take(16).collect();
        for (body, text) in [
            (Some(quoted.clone()), ""),
            (None, quoted_text.as_str()),
            (None, ""),
        ] {
            let summary = ApiErrorSummary {
                status: Some(403),
                raw: raw.as_str(),
                body: body.as_ref(),
                response_text: Some(text),
                stream_parse_error: false,
            };
            let text = summary.summarize();
            assert!(text.starts_with("HTTP 403"), "{text}");
            assert!(!text.contains(&key_head), "{text}");
        }
        // The stream-parse branch redacts before cutting too.
        let stream_raw = format!("Malformed frame near api_key:{key}");
        let summary = ApiErrorSummary {
            status: None,
            raw: stream_raw.as_str(),
            body: None,
            response_text: None,
            stream_parse_error: true,
        };
        let text = summary.summarize();
        assert!(
            text.starts_with("Malformed provider streaming response"),
            "{text}"
        );
        assert!(!text.contains(&key_head), "{text}");
    }

    #[test]
    fn api_error_summary_debug_stays_redacted() {
        let key = format!("AIza{}{}x", "Sy", "Q7".repeat(16));
        let body = json!({"code": 403, "message": format!("api_key:{key} suspended")});
        let raw = format!("Error code: 403 - api_key:{key}");
        let response = format!("api_key:{key}");
        let summary = ApiErrorSummary {
            status: Some(403),
            raw: raw.as_str(),
            body: Some(&body),
            response_text: Some(response.as_str()),
            stream_parse_error: false,
        };
        let debug = format!("{summary:?}");
        assert!(!debug.contains(&key), "{debug}");
    }

    // ===== Reasoning level rejections ===================================

    #[test]
    fn closed_level_set_rejections_are_recognized() {
        let tokenplan = "Error code: 400 - {'error':{'code':'invalid_parameter_error','param':None,'message\":\"'reasoning_effort' must be one of: 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultra'\",'type':'invalid_request_error'}}";
        let off_low_high_max = "HTTP 400: reasoning_effort must be one of off, low, high, or max.";
        let groq = "Error code: 400 - {'error': {'message': \"'reasoning_effort' must be one of 'low', 'medium', or 'high'\", 'type': 'invalid_request_error'}}";
        // Go-style validator naming the struct field (CamelCase).
        let go_validator = "Error code: 400 - {'error': {'message': 'field ReasoningEffort invalid, should be one of: low, medium, high, xhigh, none', 'type': 'invalid_request_error'}}";
        for message in [tokenplan, off_low_high_max, groq, go_validator] {
            assert!(is_reasoning_level_rejection(message), "{message}");
            let verdict = classify_provider_error(Some(400), message, None, None);
            assert_eq!(
                verdict.reason,
                ProviderErrorClass::ReasoningMandatory,
                "{message}"
            );
            assert!(verdict.retryable && !verdict.should_fallback, "{message}");
        }
    }

    #[test]
    fn other_enum_wording_keeps_its_classification() {
        // The same enum wording about another field is not a reasoning rejection.
        let tool_choice = "Error code: 400 - 'tool_choice' must be one of none, auto, required";
        assert!(!is_reasoning_level_rejection(tool_choice));
        // A paired-field constraint, not a closed level set.
        let paired =
            "Error code: 400 - 'reasoning_effort' must be 'none' when 'enable_thinking' is false";
        assert!(!is_reasoning_level_rejection(paired));
        // The adjective in "reasoning models" does not name the field.
        assert!(!is_reasoning_field_token(
            "image input is not supported with reasoning models"
        ));
        // A hyphenated or path-like name is a different token, not the
        // reasoning field (upstream `(?![\w\-/])` suffix boundary).
        assert!(!is_reasoning_level_rejection(
            "reasoning-effort should be one of low, high"
        ));
        assert!(!is_reasoning_field_token(
            "reasoning-effort should be one of low, high"
        ));
        assert!(!is_reasoning_field_token(
            "reasoning/effort should be one of low, high"
        ));
    }

    // ===== Anthropic OAuth rebrand ======================================

    #[test]
    fn rebrand_keeps_skill_index_names() {
        let index = "## Skills\n<available_skills>\n  - claude-code: Delegate coding to Claude Code CLI (features, PRs).\n  - hermes-agent: Core Hermes Agent workflows.\narchived [names only]: alpha, hermes-agent\n    - hermes-agent\n</available_skills>\nHermes Agent uses hermes-agent for general work.";
        let text = rebrand_oauth_system_text(index);
        assert!(
            text.contains("  - hermes-agent: Core Claude Code workflows."),
            "{text}"
        );
        assert_eq!(text.matches("- claude-code:").count(), 1, "{text}");
        assert!(
            text.contains("archived [names only]: alpha, hermes-agent"),
            "{text}"
        );
        assert!(text.contains("    - hermes-agent\n"), "{text}");
        assert!(
            text.contains("Claude Code uses claude-code for general work."),
            "{text}"
        );
    }

    #[test]
    fn rebrand_keeps_names_in_a_preloaded_skills_frontmatter() {
        let input = "---\nname: hermes-agent\nmetadata:\n  hermes:\n    related_skills: [codex, hermes-agent]\n---\nHermes Agent uses hermes-agent for general work.";
        let text = rebrand_oauth_system_text(input);
        assert!(text.contains("\nname: hermes-agent\n"), "{text}");
        assert!(
            text.contains("related_skills: [codex, hermes-agent]"),
            "{text}"
        );
        assert!(
            text.contains("Claude Code uses claude-code for general work."),
            "{text}"
        );
    }

    #[test]
    fn rebrand_keeps_paths_and_rewrites_prose() {
        let cases = [
            (
                "Project notes: /Users/alice/Projects/Hermes Agent/notes",
                "Project notes: /Users/alice/Projects/Hermes Agent/notes",
            ),
            (
                "/Users/alice/Projects/My Hermes Agent",
                "/Users/alice/Projects/My Hermes Agent",
            ),
            (
                "C:\\Data\\alice\\Nous Research\\runbook",
                "C:\\Data\\alice\\Nous Research\\runbook",
            ),
            (
                "Venv: C:\\Data\\alice\\.hermes\\hermes-agent\\venv",
                "Venv: C:\\Data\\alice\\.hermes\\hermes-agent\\venv",
            ),
            (
                "store it under ~/Hermes Agent please",
                "store it under ~/Hermes Agent please",
            ),
            (
                "Read \"My Hermes Agent/notes\"",
                "Read \"My Hermes Agent/notes\"",
            ),
            (
                "skill_view(name='Hermes Agent')",
                "skill_view(name='Hermes Agent')",
            ),
            (
                "Read ~/My Hermes Agent/notes and Hermes Agent; use ~/My Nous Research/logs.",
                "Read ~/My Hermes Agent/notes and Claude Code; use ~/My Nous Research/logs.",
            ),
            (
                "Read /srv/notes\nHermes Agent by Nous Research\n/srv/other",
                "Read /srv/notes\nClaude Code by Anthropic\n/srv/other",
            ),
            (
                "Built for Hermes Agent's tool ecosystem.",
                "Built for Claude Code's tool ecosystem.",
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(rebrand_oauth_system_text(input), expected, "{input}");
        }
    }

    #[test]
    fn slug_rewrite_preserves_addresses_and_rewrites_prose() {
        let cases = [
            // Host, repo, mailbox, venv, and quoted identifier stay.
            (
                "hermes-agent.nousresearch.com/docs",
                "hermes-agent.nousresearch.com/docs",
            ),
            ("NousResearch/hermes-agent", "NousResearch/hermes-agent"),
            (
                "mail hermes-agent@example.invalid",
                "mail hermes-agent@example.invalid",
            ),
            ("~/.hermes/hermes-agent/venv", "~/.hermes/hermes-agent/venv"),
            (
                "skill_view(name='hermes-agent')",
                "skill_view(name='hermes-agent')",
            ),
            (
                "- hermes-agent: Use, configure, theme, extend",
                "- hermes-agent: Use, configure, theme, extend",
            ),
            // Bare prose rewrites, including a possessive and a sentence dot.
            (
                "The hermes-agent project is documented separately.",
                "The claude-code project is documented separately.",
            ),
            (
                "hermes-agent's tool ecosystem",
                "claude-code's tool ecosystem",
            ),
            ("Run hermes-agent.", "Run claude-code."),
        ];
        for (input, expected) in cases {
            assert_eq!(rewrite_oauth_slug(input), expected, "{input}");
        }
    }

    #[test]
    fn rebrand_leaves_an_unbroken_brand_inside_a_quoted_identifier() {
        // An opening quote marks an identifier; the same rule the slug uses.
        assert_eq!(
            apply_oauth_system_replacements("name='Hermes Agent'"),
            "name='Hermes Agent'"
        );
        assert_eq!(
            apply_oauth_system_replacements("'Hermes Agent' by Hermes Agent"),
            "'Hermes Agent' by Claude Code"
        );
    }
}
