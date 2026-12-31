//! Privacy-safe provider failure classification and turn-scoped attempt accounting.

use std::borrow::Cow;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_core::HermesError;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::{Rfc2822, Rfc3339};

use crate::router::ProviderRoute;
use crate::types::ProviderError;

static NEXT_PROVIDER_TURN_ID: AtomicU64 = AtomicU64::new(1);

tokio::task_local! {
    static ACTIVE_PROVIDER_TURN: Option<ProviderTurnTracker>;
}

/// Closed, provider-neutral classification of a failed logical provider request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderFailureClass {
    /// The provider advertised a transient request or quota rate limit.
    RateLimit,
    /// The credential has exhausted its credits or billing allowance.
    Billing,
    /// Authentication remained rejected after the bounded credential retry.
    AuthPermanent,
    /// Authentication or authorization was rejected.
    Auth,
    /// The provider returned an internal server failure.
    ServerError,
    /// The provider reported that it was overloaded or at capacity.
    Overloaded,
    /// The request or response timed out.
    Timeout,
    /// The request exceeded the model's usable context.
    ContextOverflow,
    /// The provider does not serve the requested model.
    #[serde(rename = "model_not_found")]
    ModelNotFound,
    /// The provider returned an HTTP 200 safety or content-policy refusal.
    #[serde(rename = "content_policy_blocked")]
    ContentPolicy,
    /// The provider rejected the number of images carried by one request.
    TooManyImages,
    /// The provider rejected the request as malformed.
    #[serde(rename = "format_error")]
    Format,
    /// The HTTP transport failed before producing a usable response.
    Transport,
    /// The provider response violated its wire protocol or schema.
    Protocol,
    /// The caller cancelled the provider request.
    Cancelled,
    /// A security boundary refused the provider request target.
    Blocked,
    /// No more specific closed class applies.
    Unknown,
}

impl ProviderFailureClass {
    /// Return the stable upstream-compatible reason string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RateLimit => "rate_limit",
            Self::Billing => "billing",
            Self::AuthPermanent => "auth_permanent",
            Self::Auth => "auth",
            Self::ServerError => "server_error",
            Self::Overloaded => "overloaded",
            Self::Timeout => "timeout",
            Self::ContextOverflow => "context_overflow",
            Self::ModelNotFound => "model_not_found",
            Self::ContentPolicy => "content_policy_blocked",
            Self::TooManyImages => "too_many_images",
            Self::Format => "format_error",
            Self::Transport => "transport",
            Self::Protocol => "protocol",
            Self::Cancelled => "cancelled",
            Self::Blocked => "blocked",
            Self::Unknown => "unknown",
        }
    }

    /// Return whether another request can recover without changing the request's meaning.
    #[must_use]
    pub const fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::RateLimit
                | Self::ServerError
                | Self::Overloaded
                | Self::Timeout
                | Self::ContextOverflow
                | Self::Transport
                | Self::Unknown
        )
    }

    /// Return whether the failed request actually judged the credential.
    ///
    /// A timeout, rate limit, overload, or server error never tested the
    /// credential: a proxy or auth edge relayed its own upstream failure, so
    /// forcing a refresh or sign-in would redeem a single-use refresh token
    /// for a failure the login never had. Every other class is a verdict on
    /// the request or credential and may drive credential recovery.
    #[must_use]
    pub const fn credential_was_judged(self) -> bool {
        !matches!(
            self,
            Self::Timeout | Self::RateLimit | Self::Overloaded | Self::ServerError
        )
    }

    /// Classify a provider transport error without retaining its message.
    #[must_use]
    pub fn from_provider_error(error: &ProviderError) -> Self {
        match error {
            ProviderError::RateLimited { message, .. } => classify_status(429, message),
            ProviderError::Auth(message) => classify_status(401, message),
            ProviderError::Http(message) => parse_http_status(message).map_or_else(
                || classify_transport(message, true),
                |status| classify_status(status, message),
            ),
            ProviderError::InvalidResponse(_) | ProviderError::Protocol(_) => Self::Protocol,
            ProviderError::Cancelled(_) => Self::Cancelled,
            ProviderError::Ssrf(_) => Self::Blocked,
        }
    }

    /// Classify the public agent error when a custom provider did not report a typed verdict.
    #[must_use]
    pub fn from_agent_error(error: &HermesError) -> Option<Self> {
        match error {
            HermesError::Provider(message) => Some(parse_http_status(message).map_or_else(
                || classify_transport(message, false),
                |status| classify_status(status, message),
            )),
            HermesError::Protocol(_) => Some(Self::Protocol),
            HermesError::Timeout(_) => Some(Self::Timeout),
            HermesError::Cancelled(_)
            | HermesError::Config(_)
            | HermesError::Validation(_)
            | HermesError::NotFound(_)
            | HermesError::Storage(_)
            | HermesError::Security(_)
            | HermesError::Tool(_)
            | HermesError::Conflict(_)
            | HermesError::Serialization(_)
            | HermesError::Io(_) => None,
        }
    }
}

/// Return whether a public agent error names a classified provider HTTP status.
///
/// Every transport wraps an unsuccessful HTTP response as `HTTP <status>: <body>`
/// only after its own retry and classification machinery has run. Such an error
/// has therefore already been handled at the provider boundary, and an outer
/// retry loop must not re-issue the request on top of that spent budget.
#[must_use]
pub fn names_http_status(error: &HermesError) -> bool {
    matches!(error, HermesError::Provider(message) if parse_http_status(message).is_some())
}

/// The four structured values exposed for one terminal provider failure.
///
/// This type deliberately has no message, body, transcript, endpoint, or credential field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderFailureVerdict {
    /// Closed failure classification.
    pub failure_class: ProviderFailureClass,
    /// Retry verdict derived from [`ProviderFailureClass`], not provider prose.
    pub failure_retryable: bool,
    /// Unix epoch seconds advertised through `Retry-After`, when present.
    pub failure_resets_at: Option<u64>,
    /// Failed logical requests on the current route visit in this turn.
    pub failure_attempts: u32,
}

impl ProviderFailureVerdict {
    fn new(
        failure_class: ProviderFailureClass,
        failure_resets_at: Option<u64>,
        failure_attempts: u32,
    ) -> Self {
        Self {
            failure_class,
            failure_retryable: failure_class.is_retryable(),
            failure_resets_at,
            failure_attempts,
        }
    }
}

/// Optional form of the four failure fields used by turn-end observers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnFailureFields {
    /// Present only for a terminal provider failure or HTTP 200 safety refusal.
    pub failure_class: Option<ProviderFailureClass>,
    /// The closed class's retry verdict, or `None` outside terminal provider failure.
    pub failure_retryable: Option<bool>,
    /// Advertised reset epoch, or `None` when unavailable or inapplicable.
    pub failure_resets_at: Option<u64>,
    /// Failed attempts on the terminal route visit, or `None` when inapplicable.
    pub failure_attempts: Option<u32>,
}

impl TurnFailureFields {
    /// Construct the all-`None` payload required for non-provider turn exits.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// Copy only the four typed values from a terminal provider verdict.
    #[must_use]
    pub fn from_verdict(verdict: &ProviderFailureVerdict) -> Self {
        Self {
            failure_class: Some(verdict.failure_class),
            failure_retryable: Some(verdict.failure_retryable),
            failure_resets_at: verdict.failure_resets_at,
            failure_attempts: Some(verdict.failure_attempts),
        }
    }

    /// Return whether every field is absent.
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.failure_class.is_none()
            && self.failure_retryable.is_none()
            && self.failure_resets_at.is_none()
            && self.failure_attempts.is_none()
    }
}

/// Failed logical requests for one `(turn, route visit)` pair.
///
/// Retry budgets may reset freely without affecting this counter. Recording a
/// different turn or route visit resets it; saturating arithmetic avoids overflow.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RouteAttemptTally {
    turn_id: Option<u64>,
    route_visit: Option<u64>,
    failed_attempts: u32,
}

impl RouteAttemptTally {
    /// Record one failed logical request and return the tally for this route visit.
    pub fn record(&mut self, turn_id: u64, route_visit: u64) -> u32 {
        if self.turn_id != Some(turn_id) || self.route_visit != Some(route_visit) {
            self.turn_id = Some(turn_id);
            self.route_visit = Some(route_visit);
            self.failed_attempts = 0;
        }
        self.failed_attempts = self.failed_attempts.saturating_add(1);
        self.failed_attempts
    }

    /// Return the current failed-request count.
    #[must_use]
    pub const fn failed_attempts(&self) -> u32 {
        self.failed_attempts
    }

    /// Return the current turn identifier, if any request has been recorded.
    #[must_use]
    pub const fn turn_id(&self) -> Option<u64> {
        self.turn_id
    }

    /// Return the current route visit, if any request has been recorded.
    #[must_use]
    pub const fn route_visit(&self) -> Option<u64> {
        self.route_visit
    }
}

#[derive(Debug)]
struct ProviderTurnState {
    turn_id: u64,
    route: Option<ProviderRoute>,
    route_visit: u64,
    tally: RouteAttemptTally,
    latest: Option<ProviderFailureVerdict>,
    terminal: Option<ProviderFailureVerdict>,
    revision: u64,
}

/// Mutable failure state scoped to exactly one agent turn.
///
/// Clones refer to the same turn. A delegated child receives a fresh tracker,
/// so sibling, parent, and child route tallies cannot affect one another.
#[derive(Debug, Clone)]
pub struct ProviderTurnTracker {
    inner: Arc<Mutex<ProviderTurnState>>,
}

impl Default for ProviderTurnTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ProviderTurnTracker {
    /// Create an independent turn tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(ProviderTurnState {
                turn_id: NEXT_PROVIDER_TURN_ID.fetch_add(1, Ordering::Relaxed),
                route: None,
                route_visit: 0,
                tally: RouteAttemptTally::default(),
                latest: None,
                terminal: None,
                revision: 0,
            })),
        }
    }

    fn state(&self) -> MutexGuard<'_, ProviderTurnState> {
        match self.inner.lock() {
            Ok(state) => state,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record a failed logical request, including an HTTP 200 refusal.
    ///
    /// Both transport errors and refusals use this one method so a refusal adds
    /// exactly one attempt after any preceding failure on the same route.
    pub fn record_failure(
        &self,
        route: &ProviderRoute,
        failure_class: ProviderFailureClass,
        failure_resets_at: Option<u64>,
    ) -> u32 {
        let mut state = self.state();
        if state.route.as_ref() != Some(route) {
            state.route = Some(route.clone());
            state.route_visit = state.route_visit.saturating_add(1);
        }
        let turn_id = state.turn_id;
        let route_visit = state.route_visit;
        let failure_attempts = state.tally.record(turn_id, route_visit);
        let verdict =
            ProviderFailureVerdict::new(failure_class, failure_resets_at, failure_attempts);
        state.latest = Some(verdict.clone());
        state.terminal = None;
        state.revision = state.revision.saturating_add(1);
        failure_attempts
    }

    /// Record a failure with a relative `Retry-After` duration converted immediately to epoch time.
    pub fn record_failure_with_retry_after(
        &self,
        route: &ProviderRoute,
        failure_class: ProviderFailureClass,
        retry_after: Option<Duration>,
    ) -> u32 {
        self.record_failure(
            route,
            failure_class,
            retry_after.and_then(epoch_seconds_after),
        )
    }

    /// Return the most recent failure verdict, including transient attempts.
    #[must_use]
    pub fn latest_failure(&self) -> Option<ProviderFailureVerdict> {
        self.state().latest.clone()
    }

    /// Return a monotonically increasing count of recorded failed attempts.
    #[must_use]
    pub fn failure_revision(&self) -> u64 {
        self.state().revision
    }

    /// Mark the verdict that caused the current turn to terminate.
    pub fn set_terminal_failure(&self, failure: Option<ProviderFailureVerdict>) {
        self.state().terminal = failure;
    }

    /// Return failure fields only after the agent correlates a terminal provider result.
    #[must_use]
    pub fn terminal_failure(&self) -> Option<ProviderFailureVerdict> {
        self.state().terminal.clone()
    }
}

/// Install a fresh provider tracker for one future and restore the outer scope afterward.
pub async fn scope_provider_turn<F>(tracker: ProviderTurnTracker, future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_PROVIDER_TURN.scope(Some(tracker), future).await
}

/// Exclude auxiliary or delegated work from an enclosing provider tracker.
pub async fn scope_without_provider_turn<F>(future: F) -> F::Output
where
    F: Future,
{
    ACTIVE_PROVIDER_TURN.scope(None, future).await
}

/// Return the provider tracker installed for the current turn.
#[must_use]
pub fn current_provider_turn() -> Option<ProviderTurnTracker> {
    ACTIVE_PROVIDER_TURN.try_with(Clone::clone).ok().flatten()
}

/// Upper bound for a provider-advertised retry or reset delay.
pub const MAX_ADVERTISED_RETRY_AFTER_SECS: u64 = 3600;

const MAX_ADVERTISED_RETRY_AFTER: Duration = Duration::from_secs(MAX_ADVERTISED_RETRY_AFTER_SECS);

pub(crate) fn advertised_reset_at(headers: &HeaderMap) -> Option<u64> {
    let raw = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(seconds) = raw.parse::<f64>() {
        if !seconds.is_finite() || seconds.is_sign_negative() {
            return None;
        }
        let delay = Duration::try_from_secs_f64(seconds)
            .map_or(MAX_ADVERTISED_RETRY_AFTER, |delay| {
                delay.min(MAX_ADVERTISED_RETRY_AFTER)
            });
        return epoch_seconds_after(delay);
    }
    let timestamp = OffsetDateTime::parse(raw, &Rfc2822).ok()?.unix_timestamp();
    let timestamp = u64::try_from(timestamp).ok()?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    Some(timestamp.min(now.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS)))
}

fn epoch_seconds_after(delay: Duration) -> Option<u64> {
    let delay = delay.min(MAX_ADVERTISED_RETRY_AFTER);
    let reset = SystemTime::now().checked_add(delay)?;
    let seconds = reset
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs();
    i64::try_from(seconds).ok()?;
    Some(seconds)
}

fn parse_http_status(message: &str) -> Option<u16> {
    let suffix = message.strip_prefix("HTTP ")?;
    let digits_end = suffix.bytes().take_while(u8::is_ascii_digit).count();
    if digits_end == 0 {
        return None;
    }
    let code = suffix.get(..digits_end)?.parse::<u16>().ok()?;
    (100..=599).contains(&code).then_some(code)
}

const CONTEXT_OVERFLOW_PATTERNS: [&str; 10] = [
    "context length",
    "context window",
    "maximum context",
    "too many tokens",
    "token limit",
    "request_too_large",
    "payload too large",
    "prompt is too long",
    // Some gateways reject an oversized prompt as "Input too long: model
    // context limit 1048576 tokens exceeded" or "This text request is too
    // large for the model's configured input limit". Both are a request-size
    // overflow that compaction clears, never a malformed request.
    "input too long: model context limit",
    "configured input limit",
];

const RESPONSE_SIZE_PREFIX_EXCLUSIONS: [&str; 6] = [
    "tool ",
    "function ",
    "function_response.",
    "request/",
    "request and ",
    "request or ",
];

/// Replace response-only size phrases with one space while preserving excluded and unmatched text.
#[must_use]
pub fn mask_response_size_phrases(message: &str) -> Cow<'_, str> {
    let mut masked: Option<String> = None;
    let mut copied_through = 0;
    for (start, _) in message.match_indices("response") {
        if start < copied_through {
            continue;
        }
        let Some(end) = response_size_match_end(message, start) else {
            continue;
        };
        let output = masked.get_or_insert_with(|| String::with_capacity(message.len()));
        output.push_str(&message[copied_through..start]);
        output.push(' ');
        copied_through = end;
    }
    if let Some(mut output) = masked {
        output.push_str(&message[copied_through..]);
        Cow::Owned(output)
    } else {
        Cow::Borrowed(message)
    }
}

fn response_size_match_end(message: &str, start: usize) -> Option<usize> {
    let prefix = &message[..start];
    if prefix.chars().next_back().is_some_and(is_word_character)
        || RESPONSE_SIZE_PREFIX_EXCLUSIONS
            .iter()
            .any(|exclusion| prefix.ends_with(exclusion))
    {
        return None;
    }
    let mut rest = &message[start + "response".len()..];
    if let Some(after_colon) = rest.strip_prefix(':') {
        rest = after_colon.trim_start_matches(char::is_whitespace);
    } else {
        rest = skip_required_regex_whitespace(rest)?;
    }
    if let Some(after_decoded) = rest.strip_prefix("decoded")
        && let Some(after_whitespace) = skip_required_regex_whitespace(after_decoded)
    {
        rest = after_whitespace;
    }
    let subject = [
        "content-length",
        "content length",
        "payload",
        "body",
        "size",
    ]
    .into_iter()
    .find(|subject| rest.starts_with(subject))?;
    let end = message.len() - rest.len() + subject.len();
    if message[end..].chars().next().is_some_and(is_word_character) {
        return None;
    }
    Some(response_overflow_end(message, end).unwrap_or(end))
}

fn response_overflow_end(message: &str, subject_end: usize) -> Option<usize> {
    let mut rest = &message[subject_end..];
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest)
        && let Some(after_size) = after_whitespace.strip_prefix("size")
    {
        rest = after_size;
    }
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest)
        && let Some(after_is) = after_whitespace.strip_prefix("is")
    {
        rest = after_is;
    }
    if let Some(after_whitespace) = skip_required_regex_whitespace(rest) {
        let digits_end = after_whitespace
            .find(|character: char| !character.is_numeric())
            .unwrap_or(after_whitespace.len());
        if digits_end > 0 {
            rest = &after_whitespace[digits_end..];
        }
    }
    let rest = skip_required_regex_whitespace(rest)?;
    for phrase in [
        "too large",
        "too big",
        "exceeds the limit",
        "exceed the limit",
        "exceeds",
        "exceed",
    ] {
        if let Some(after_phrase) = rest.strip_prefix(phrase)
            && !after_phrase.chars().next().is_some_and(is_word_character)
        {
            return Some(message.len() - after_phrase.len());
        }
    }
    None
}

fn skip_required_regex_whitespace(text: &str) -> Option<&str> {
    let trimmed = text.trim_start_matches(char::is_whitespace);
    (trimmed.len() != text.len()).then_some(trimmed)
}

fn is_word_character(character: char) -> bool {
    character == '_' || character.is_alphanumeric()
}

fn names_image_count_limit(message: &str) -> bool {
    if names_byte_quantity(message) || message.contains("quota") || message.contains("daily limit")
    {
        return false;
    }
    if message.contains("too_many_images")
        || message.contains("too much media")
        || message.contains("too many images")
        || message.contains("data-uri per request")
    {
        return true;
    }
    if (message.contains("image count") || message.contains("images count"))
        && message.contains("exceed")
    {
        return true;
    }
    if message.contains("request contains")
        && message.contains(" images")
        && message.contains("exceeding")
    {
        return true;
    }
    if message.contains("number of")
        && message.contains("image")
        && !contains_any(
            message,
            &[
                "image token",
                "image pixel",
                "image patch",
                "image generation",
            ],
        )
        && message.contains("exceed")
        && contains_any(message, &["maximum", "max ", "limit"])
    {
        return true;
    }
    if contains_any(
        message,
        &[
            "maximum allowed number of images",
            "maximum allowed count of images",
            "max allowed number of images",
            "max allowed count of images",
            "maximum number of images",
            "images exceed the api limit",
            "image exceeds the api limit",
            "images exceeded the api limit",
            "image exceeded the api limit",
            "a request may include one image",
            "may be provided in one prompt",
            "only supports one image",
            "only support one image",
        ],
    ) {
        return true;
    }
    for marker in [
        "at most ",
        "no more than ",
        "only supports ",
        "only support ",
    ] {
        let mut rest = message;
        while let Some(found) = rest.find(marker) {
            let after = &rest[found + marker.len()..];
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after[digits..].contains(" image") {
                return true;
            }
            rest = after;
        }
    }
    false
}

fn classify_transport(message: &str, transport_fallback: bool) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    let size_text = mask_response_size_phrases(&message);
    if contains_any(&message, &["timed out", "timeout", "deadline exceeded"]) {
        ProviderFailureClass::Timeout
    } else if names_image_count_limit(&message) {
        ProviderFailureClass::TooManyImages
    } else if contains_any(size_text.as_ref(), &CONTEXT_OVERFLOW_PATTERNS)
        || is_hosted_byte_cap(size_text.as_ref())
    {
        ProviderFailureClass::ContextOverflow
    } else if transport_fallback {
        ProviderFailureClass::Transport
    } else {
        ProviderFailureClass::Unknown
    }
}

const MODEL_NOT_FOUND_PATTERNS: [&str; 11] = [
    "is not a valid model",
    "invalid model",
    "model not found",
    "model_not_found",
    "does not exist",
    "no such model",
    "unknown model",
    "unsupported model",
    "no endpoints found that support tool use",
    "openrouter catalog",
    "is no longer free",
];

/// Return whether a provider message says that the requested model is unavailable.
#[must_use]
pub fn names_missing_model(message: &str) -> bool {
    names_missing_model_lower(&message.to_ascii_lowercase())
}

fn names_missing_model_lower(message: &str) -> bool {
    contains_any(message, &MODEL_NOT_FOUND_PATTERNS) || names_quoted_missing_model(message)
}

fn names_quoted_missing_model(message: &str) -> bool {
    message.match_indices("model").any(|(offset, _)| {
        let preceded_by_word = message[..offset]
            .chars()
            .next_back()
            .is_some_and(|character| character == '_' || character.is_alphanumeric());
        !preceded_by_word && quoted_missing_model_suffix(&message[offset + "model".len()..])
    })
}

fn quoted_missing_model_suffix(text: &str) -> bool {
    let Some(text) = skip_required_ascii_whitespace(text) else {
        return false;
    };
    let Some(quote) = text.chars().next() else {
        return false;
    };
    if !matches!(quote, '\'' | '"' | '`') {
        return false;
    }
    let text = &text[quote.len_utf8()..];
    let Some(closing_quote) = text.find(['\'', '"', '`']) else {
        return false;
    };
    if closing_quote == 0 {
        return false;
    }
    let Some(mut text) = skip_required_ascii_whitespace(&text[closing_quote + 1..]) else {
        return false;
    };
    if let Some(after_was) = text.strip_prefix("was")
        && let Some(after_space) = skip_required_ascii_whitespace(after_was)
    {
        text = after_space;
    }
    let Some(text) = text.strip_prefix("not") else {
        return false;
    };
    skip_required_ascii_whitespace(text).is_some_and(|text| text.starts_with("found"))
}

fn skip_required_ascii_whitespace(text: &str) -> Option<&str> {
    let trimmed = text.trim_start_matches(|character: char| {
        matches!(character, ' ' | '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r')
    });
    (trimmed.len() != text.len()).then_some(trimmed)
}

fn classify_status(status: u16, message: &str) -> ProviderFailureClass {
    let message = message.to_ascii_lowercase();
    let size_text = mask_response_size_phrases(&message);
    if contains_any(
        &message,
        &[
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
        ],
    ) {
        return ProviderFailureClass::Billing;
    }
    if contains_any(
        &message,
        &[
            "content_filter",
            "content policy",
            "content_policy",
            "safety filter",
            "safety system",
            "guardrail_intervened",
            "request refused due to safety",
        ],
    ) {
        return ProviderFailureClass::ContentPolicy;
    }
    if matches!(status, 400 | 413 | 422) && names_image_count_limit(&message) {
        return ProviderFailureClass::TooManyImages;
    }
    // Token-cap wording is a context overflow only where the status itself
    // describes a request problem. A 429 naming a token limit is still TPM
    // throttling, and 401/403/5xx keep their authentication and server
    // classes even when the body mentions tokens.
    if matches!(status, 400 | 413 | 422)
        && contains_any(size_text.as_ref(), &CONTEXT_OVERFLOW_PATTERNS)
    {
        return ProviderFailureClass::ContextOverflow;
    }
    match status {
        402 => ProviderFailureClass::Billing,
        401 => classify_401(&message),
        403 => ProviderFailureClass::Auth,
        408 => ProviderFailureClass::Timeout,
        400 if is_hosted_byte_cap(size_text.as_ref()) => ProviderFailureClass::ContextOverflow,
        400 | 404 if names_missing_model_lower(&message) => ProviderFailureClass::ModelNotFound,
        413 => classify_413(&message),
        429 if contains_any(&message, &["overloaded", "at capacity", "over capacity"]) => {
            ProviderFailureClass::Overloaded
        }
        429 => ProviderFailureClass::RateLimit,
        503 | 529 => ProviderFailureClass::Overloaded,
        500..=599 => ProviderFailureClass::ServerError,
        400..=499 => ProviderFailureClass::Format,
        _ => ProviderFailureClass::Unknown,
    }
}

/// Wording showing that a usage limit lifts on its own, which makes it a
/// periodic throttle rather than a spent balance.
///
/// Z.AI and other gateways state the reset as "resets until" or "rests until"
/// a timestamp; those phrasings reopen the limit, so they are transient signals
/// rather than permanent billing failures.
pub const USAGE_LIMIT_TRANSIENT_SIGNALS: [&str; 16] = [
    "try again",
    "retry",
    "resets at",
    "reset at",
    "resets until",
    "rests until",
    "reset in",
    "resets in",
    "reset after",
    "available in",
    "wait",
    "requests remaining",
    "periodic",
    "window",
    "per minute",
    "per second",
];

/// Body fields naming when a limit reopens, read on the body and its error object.
pub const USAGE_LIMIT_RESET_FIELDS: [&str; 4] =
    ["resets_in_seconds", "resets_at", "reset_at", "retry_after"];

/// Whether a usage-limit failure names a reset that reopens the limit, so the
/// limit is a periodic throttle rather than a spent balance.
///
/// Reads the message without regard to case, the reset fields of the body and
/// of its nested `error` object, and the `Retry-After` header, so a gateway
/// that states the reset only in a structured field still counts.
#[must_use]
pub fn usage_limit_has_transient_signal(
    message: &str,
    body: Option<&Value>,
    headers: Option<&HeaderMap>,
) -> bool {
    let lower = message.to_ascii_lowercase();
    if USAGE_LIMIT_TRANSIENT_SIGNALS
        .iter()
        .any(|signal| lower.contains(signal))
    {
        return true;
    }
    if let Some(body) = body {
        let payload = crate::oauth_resilience_refusals_and_rebrand::unwrap_error_list(body);
        let body_object = payload.as_object();
        let error_object = body_object
            .and_then(|object| object.get("error"))
            .and_then(Value::as_object);
        let scopes = [body_object, error_object];
        let names_reset = scopes.into_iter().flatten().any(|scope| {
            USAGE_LIMIT_RESET_FIELDS
                .iter()
                .any(|field| scope.get(*field).is_some_and(names_a_reset))
        });
        if names_reset {
            return true;
        }
    }
    headers.is_some_and(|headers| headers.get(RETRY_AFTER).is_some())
}

/// Whether a reset field names a reset: any value but null or an empty string.
fn names_a_reset(value: &Value) -> bool {
    !(value.is_null() || value.as_str() == Some(""))
}

/// Google's sentence for a monthly spending cap.
const GOOGLE_SPENDING_CAP: &str = "has exceeded its monthly spending cap";
/// Daily Google quotas reset at midnight Pacific time; in summer this is one hour late.
const GOOGLE_PACIFIC_MIDNIGHT_UTC: u64 = 8 * 3600;
/// Seconds in a day.
const GOOGLE_DAY: u64 = 86_400;
/// A plan upgrade can bring a model back, so a zero allowance is not the year an entitlement bench lasts.
const GOOGLE_NO_ALLOWANCE_REST: u64 = 3600;

/// Which structured wall a provider 429 names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateLimitWallKind {
    /// Google's daily quota for the requested model, reopening at Pacific midnight.
    GooglePerDay,
    /// Google's plan grants no allowance for the requested model.
    GoogleZeroAllowance,
    /// Google's billing account reached its monthly spending cap.
    GoogleSpendingCap,
    /// Mistral's plan leaves the requested model out.
    MistralZeroAllowance,
}

/// A structured 429 wall whose recovery policy the closed failure class cannot carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateLimitWall {
    /// Which structured wall the provider named.
    pub kind: RateLimitWallKind,
    /// The closed failure class the wall maps to.
    pub class: ProviderFailureClass,
    /// Whether the identical request may be replayed before the wall lifts.
    pub retryable: bool,
    /// Whether the wall refuses one model rather than the whole credential.
    pub model_only: bool,
    /// Whether the wall judged the credential, so rotation or a bench may help.
    pub credential_judged: bool,
    /// RFC 3339 instant when the wall reopens, when known.
    pub reset_at: Option<String>,
}

/// Which limit a Google 429 names, read from its structured details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoogleQuotaWall {
    /// Which structured wall the details name.
    pub kind: RateLimitWallKind,
    /// The closed failure class the wall maps to.
    ///
    /// A model the plan does not include maps to [`ProviderFailureClass::Billing`]
    /// because the closed taxonomy has no entitlement class: it is refused
    /// immediately either way, and `model_credits` keeps the distinction.
    pub class: ProviderFailureClass,
    /// Whether the wall refuses one model rather than the whole credential.
    pub model_credits: bool,
    /// RFC 3339 instant when the wall reopens, when known.
    pub reset_at: Option<String>,
}

impl GoogleQuotaWall {
    /// Convert the Google-specific wall to the shared recovery policy.
    fn into_rate_limit_wall(self) -> RateLimitWall {
        RateLimitWall {
            kind: self.kind,
            class: self.class,
            retryable: false,
            model_only: self.model_credits,
            credential_judged: !self.model_credits,
            reset_at: self.reset_at,
        }
    }
}

/// The wall of a Google 429 that a short wait does not clear, else `None`.
///
/// Google answers every limit with HTTP 429, `RESOURCE_EXHAUSTED`, and nearly
/// the same sentence, and puts a wait of seconds beside all of them. Only
/// `google.rpc.QuotaFailure` tells a minute window from a day's allowance or
/// from a model the plan does not include; the monthly spending cap arrives
/// with no details at all. `payload` is the error object and `message` is
/// matched case-insensitively.
#[must_use]
pub fn google_quota_wall(payload: &Value, message: &str) -> Option<GoogleQuotaWall> {
    let message = message.to_ascii_lowercase();
    let object = payload.as_object()?;
    if object.get("status").and_then(Value::as_str) != Some("RESOURCE_EXHAUSTED") {
        return None;
    }
    if message.contains(GOOGLE_SPENDING_CAP) {
        return Some(GoogleQuotaWall {
            kind: RateLimitWallKind::GoogleSpendingCap,
            class: ProviderFailureClass::Billing,
            model_credits: false,
            reset_at: None,
        });
    }
    let details = object.get("details").and_then(Value::as_array)?;
    let violations: Vec<&Value> = details
        .iter()
        .filter(|detail| {
            detail
                .get("@type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind.ends_with("/google.rpc.QuotaFailure"))
        })
        .filter_map(|detail| detail.get("violations"))
        .filter_map(Value::as_array)
        .flatten()
        .filter(|violation| violation.is_object())
        .collect();
    let per_model: Vec<&Value> = violations
        .iter()
        .copied()
        .filter(|violation| quota_id_names(violation, "PerModel"))
        .collect();
    let now = epoch_now_seconds();
    if per_model
        .iter()
        .any(|violation| zero_allowance(violation, &message))
    {
        return Some(GoogleQuotaWall {
            kind: RateLimitWallKind::GoogleZeroAllowance,
            class: ProviderFailureClass::Billing,
            model_credits: true,
            reset_at: Some(format_reset_at(
                now.saturating_add(GOOGLE_NO_ALLOWANCE_REST),
            )),
        });
    }
    if violations
        .iter()
        .any(|violation| quota_id_names(violation, "PerDay"))
    {
        let since_midnight = now.saturating_sub(GOOGLE_PACIFIC_MIDNIGHT_UTC) % GOOGLE_DAY;
        return Some(GoogleQuotaWall {
            kind: RateLimitWallKind::GooglePerDay,
            class: ProviderFailureClass::RateLimit,
            model_credits: true,
            reset_at: Some(format_reset_at(
                now.saturating_add(GOOGLE_DAY.saturating_sub(since_midnight)),
            )),
        });
    }
    None
}

/// Whether a quota violation's id names `name`.
fn quota_id_names(violation: &Value, name: &str) -> bool {
    violation
        .get("quotaId")
        .and_then(Value::as_str)
        .is_some_and(|quota_id| quota_id.contains(name))
}

fn zero_allowance(violation: &Value, message: &str) -> bool {
    match violation.get("quotaValue") {
        Some(value) => {
            value.as_str() == Some("0") || value.as_u64() == Some(0) || value.as_i64() == Some(0)
        }
        None => message.contains("limit: 0,"),
    }
}

fn epoch_now_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// Render a Unix epoch second as the RFC 3339 instant a wall reopens.
fn format_reset_at(epoch_seconds: u64) -> String {
    let Ok(seconds) = i64::try_from(epoch_seconds) else {
        return epoch_seconds.to_string();
    };
    let Ok(instant) = OffsetDateTime::from_unix_timestamp(seconds) else {
        return epoch_seconds.to_string();
    };
    instant
        .format(&Rfc3339)
        .unwrap_or_else(|_| epoch_seconds.to_string())
}

/// Header prefix of the requests-or-tokens-per-window counters.
const MODEL_LIMIT_HEADER_PREFIX: &str = "x-ratelimit-limit-";
/// Window suffixes a model allowance counter may carry.
const MODEL_LIMIT_WINDOWS: [&str; 5] = ["second", "minute", "hour", "day", "month"];

fn is_model_limit_header(name: &str) -> bool {
    let Some(rest) = name.strip_prefix(MODEL_LIMIT_HEADER_PREFIX) else {
        return false;
    };
    let (base, window) = match rest.split_once('-') {
        Some((base, window)) => (base, Some(window)),
        None => (rest, None),
    };
    matches!(base, "req" | "requests" | "tokens")
        && window.is_none_or(|window| MODEL_LIMIT_WINDOWS.contains(&window))
}

/// Whether a 429's headers grant zero requests or tokens: no wait refills an
/// allowance the plan never had.
#[must_use]
pub fn zero_model_allowance(headers: &HeaderMap) -> bool {
    headers.iter().any(|(name, value)| {
        is_model_limit_header(name.as_str())
            && value.to_str().is_ok_and(|value| value.trim() == "0")
    })
}

/// Classify a 429 that carries structured details a short wait cannot clear.
///
/// Returns `None` when the ordinary rate-limit classification applies. A
/// Mistral plan that leaves the model out (code `1300` with a zero allowance
/// header) and a Google quota wall are refused immediately instead of burning
/// a short-wait retry budget, and the returned [`RateLimitWall`] keeps the
/// retry, model-only, credential, and reset facts the closed failure class
/// cannot carry.
#[must_use]
pub fn classify_rate_limit_wall(
    code: Option<&str>,
    headers: Option<&HeaderMap>,
    payload: Option<&Value>,
    message: &str,
) -> Option<RateLimitWall> {
    if code == Some("1300") && headers.is_some_and(zero_model_allowance) {
        return Some(RateLimitWall {
            kind: RateLimitWallKind::MistralZeroAllowance,
            class: ProviderFailureClass::Billing,
            retryable: false,
            model_only: true,
            credential_judged: false,
            reset_at: None,
        });
    }
    let payload = payload?;
    google_quota_wall(payload, message).map(GoogleQuotaWall::into_rate_limit_wall)
}

/// Socket-level wording a proxy uses when it never reached its upstream.
///
/// A self-hosted proxy reports its own connect failure with a client-auth
/// status, for example `401 {"error": {"message": "Authentication Error,
/// All connection attempts failed"}}`. The credential was never evaluated,
/// so the refusal must stay retryable instead of driving key rotation.
const CONNECT_REFUSAL_PATTERNS: [&str; 10] = [
    "all connection attempts failed",
    "connection refused",
    "connectionrefused",
    "econnrefused",
    "connection aborted",
    "connection reset by peer",
    "no route to host",
    "network is unreachable",
    "network unreachable",
    "upstream connect error",
];

/// Verbs that may introduce a connect failure in a relayed 401 body.
const CONNECT_VERBS: [&str; 6] = [
    "cannot",
    "can't",
    "could not",
    "couldn't",
    "unable to",
    "failed to",
];

/// Objects of a connect failure that name the proxy's upstream rather than a
/// credential.
const CONNECT_TARGETS: [&str; 7] = [
    "upstream",
    "backend",
    "host",
    "server",
    "origin",
    "endpoint",
    "deployment",
];

/// Credential wording that keeps a 401 an auth verdict even when the body also
/// relays a status.
const CREDENTIAL_VERDICT_WORDS: [&str; 6] = [
    "revoked",
    "invalid api key",
    "invalid_api_key",
    "invalid token",
    "expired",
    "deactivated",
];

/// Status markers an auth edge uses to relay its own upstream failure in a 401.
const AUTH_FAILURE_MARKERS: [&str; 2] = ["authentication failed", "failed to authenticate"];

fn classify_401(message: &str) -> ProviderFailureClass {
    // Explicit credential rejection wins over every connect-flavored phrase:
    // an auth edge may append its own upstream failure to a real key verdict,
    // and that verdict must still drive credential recovery.
    if contains_any(message, &CREDENTIAL_VERDICT_WORDS) {
        return ProviderFailureClass::Auth;
    }
    if is_connect_flavored_refusal(message) {
        return ProviderFailureClass::Timeout;
    }
    if let Some(status) = wrapped_auth_status(message) {
        return match status {
            429 => ProviderFailureClass::RateLimit,
            503 | 529 => ProviderFailureClass::Overloaded,
            504 | 522 | 524 => ProviderFailureClass::Timeout,
            500..=599 => ProviderFailureClass::ServerError,
            _ => ProviderFailureClass::Auth,
        };
    }
    if message.contains("too many concurrent requests") {
        ProviderFailureClass::Overloaded
    } else {
        ProviderFailureClass::Auth
    }
}

/// Return whether one provider status and body actually judged the credential.
///
/// A 401 that relays an upstream timeout, throttle, overload, or server error
/// never tested the credential and must not drive reload, rotation, or
/// benching. Explicit credential-rejection wording inside such a response
/// still counts as a verdict.
#[must_use]
pub(crate) fn credential_was_judged(status: u16, message: &str) -> bool {
    classify_status(status, message).credential_was_judged()
}

/// Whether a content-screening sentence is NVIDIA's hosted refusal of a reasoning field.
///
/// The wording is otherwise indistinguishable from a real policy refusal, so only the exact
/// `integrate.api.nvidia.com` host can authorize a repaired retry. Lookalike hosts and relays never
/// qualify, even on a subdomain or with the official host embedded in userinfo or a path.
#[must_use]
pub fn is_nvidia_reasoning_rejection(message: &str, base_url: &str) -> bool {
    if !message
        .to_ascii_lowercase()
        .contains("input rejected by content safety screening")
    {
        return false;
    }
    url::Url::parse(base_url.trim()).is_ok_and(|url| {
        url.host_str().is_some_and(|host| {
            host.trim_end_matches('.')
                .eq_ignore_ascii_case("integrate.api.nvidia.com")
        })
    })
}

fn is_connect_flavored_refusal(message: &str) -> bool {
    contains_any(message, &CONNECT_REFUSAL_PATTERNS) || names_unreachable_connect_target(message)
}

fn names_unreachable_connect_target(message: &str) -> bool {
    for verb in CONNECT_VERBS {
        let mut offset = 0_usize;
        while let Some(found) = message[offset..].find(verb) {
            let start = offset.saturating_add(found).saturating_add(verb.len());
            if let Some(rest) = message.get(start..)
                && let Some(rest) = rest.trim_start().strip_prefix("connect")
                && let Some(rest) = rest.trim_start().strip_prefix("to")
            {
                let target = rest.trim_start();
                let target = target.strip_prefix("the ").unwrap_or(target);
                if CONNECT_TARGETS
                    .iter()
                    .any(|candidate| starts_with_word(target, candidate))
                {
                    return true;
                }
            }
            offset = start;
            if offset >= message.len() {
                break;
            }
        }
    }
    false
}

fn starts_with_word(text: &str, word: &str) -> bool {
    text.strip_prefix(word).is_some_and(|rest| {
        rest.chars()
            .next()
            .is_none_or(|character| !is_word_character(character))
    })
}

/// Read the upstream status an auth edge put inside a 401 body.
///
/// Accepted shapes are `authentication failed (status=503)` and
/// `failed to authenticate (status: 504)`, with an optional `http` prefix in
/// front of `status`. Only 429 and exact three-digit 5xx values match, so a
/// five-digit `status=5000` stays an auth refusal.
fn wrapped_auth_status(message: &str) -> Option<u16> {
    for marker in AUTH_FAILURE_MARKERS {
        let mut offset = 0_usize;
        while let Some(found) = message[offset..].find(marker) {
            let start = offset.saturating_add(found).saturating_add(marker.len());
            if let Some(status) = parse_wrapped_status(message.get(start..)?) {
                return Some(status);
            }
            offset = start;
            if offset >= message.len() {
                break;
            }
        }
    }
    None
}

fn parse_wrapped_status(text: &str) -> Option<u16> {
    let text = text.trim_start();
    let text = text.strip_prefix('(')?.trim_start();
    let text = text.strip_prefix("http").map_or(text, |rest| {
        if rest.chars().next().is_some_and(char::is_whitespace) {
            rest.trim_start()
        } else {
            text
        }
    });
    let text = if let Some(rest) = text.strip_prefix("status") {
        let rest = rest.trim_start();
        let rest = rest.strip_prefix(':').or_else(|| rest.strip_prefix('='))?;
        rest.trim_start()
    } else {
        text
    };
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    if digits != 3 {
        return None;
    }
    let status = text.get(..digits)?.parse::<u16>().ok()?;
    let after = text.get(digits..)?.trim_start();
    if !after.starts_with(')') {
        return None;
    }
    matches!(status, 429 | 500..=599).then_some(status)
}

fn contains_any(message: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|pattern| message.contains(pattern))
}

/// Byte-size units recognized inside size-cap wording.
const BYTE_UNITS: [&str; 8] = ["byte", "bytes", "kb", "kib", "mb", "mib", "gb", "gib"];

/// Body-too-large phrases that keep a size-capped error on the byte path.
///
/// Mirrors the upstream payload patterns minus `"error code: 413"`, which rides on
/// every proxied 413, including pure throttles.
const PAYLOAD_TOO_LARGE_PHRASES: [&str; 5] = [
    "request entity too large",
    "payload too large",
    "request_too_large",
    "request exceeds the maximum size",
    "make sure your payload is below",
];

/// Throttle wording that routes a 413 to backoff instead of a size cap.
///
/// `try again in` demands a time qualifier such as "try again in a few
/// minutes", so generic retry advice like "try again with a smaller request"
/// is treated as a size cap rather than a throttle, and `throttl` stems over
/// "throttle", "throttled", and "throttling".
const THROTTLE_PHRASES: [&str; 12] = [
    "rate limit",
    "rate_limit",
    "rate limited",
    "rate-limited",
    "too many requests",
    "try again in",
    "slow down",
    "quota exceeded",
    "exceeded your quota",
    "requests per minute",
    "requests per second",
    "throttl",
];

/// Route an HTTP 413 by what it caps instead of always treating it as bytes.
///
/// A 413 names a size, not which one: byte quantities, payload phrases, and
/// token-cap or TPM wording classify as `ContextOverflow` (Groq reports
/// per-request TPM oversize as a 413) even when throttle prose rides along,
/// while throttle wording - rate limits, request frequency, quotas, "slow
/// down", or time-qualified retry advice such as "try again in a few
/// minutes" - classifies as `RateLimit`. Every other 413, including generic
/// "try again" advice, names neither a cap nor a throttle and falls back to
/// `ContextOverflow` as a byte cap.
fn classify_413(message: &str) -> ProviderFailureClass {
    if names_byte_quantity(message)
        || contains_any(message, &PAYLOAD_TOO_LARGE_PHRASES)
        || names_token_cap(message)
    {
        ProviderFailureClass::ContextOverflow
    } else if contains_any(message, &THROTTLE_PHRASES) {
        ProviderFailureClass::RateLimit
    } else {
        ProviderFailureClass::ContextOverflow
    }
}

/// Return whether a 400 or status-less message reports a whole-body byte cap.
///
/// Hosted gateways enforce byte caps with a 400 instead of a 413: "The message
/// size (30037042 bytes) exceeds 30.000MB limit.", Anthropic's re-wrapped
/// "Request exceeds the maximum size", NVIDIA NIM's "make sure your payload is
/// below 26214400 bytes", and proxies embedding "decoded body exceeds N
/// bytes". The `message size` wording is anchored to `the` so system, tool,
/// and image message length caps stay format errors, token-cap wording keeps
/// its own class, and non-byte `maximum size of N <unit>` caps are excluded.
/// Response-qualified subjects remain only for tool, function, and shared
/// request/response caps after response-only phrases have been masked.
fn is_hosted_byte_cap(message: &str) -> bool {
    if contains_any(
        message,
        &[
            "request body too large",
            "response size exceeds",
            "response body exceeds",
            "response payload exceeds",
            "response content-length exceeds",
            "response content length exceeds",
        ],
    ) {
        return true;
    }
    if message.contains("the message size (")
        && message.contains("exceeds")
        && names_byte_quantity(message)
    {
        return true;
    }
    if message.contains("request exceeds the maximum size")
        && !names_token_cap(message)
        && !names_non_byte_max_size(message)
    {
        return true;
    }
    if message.contains("make sure your payload is below") && message.contains("byte") {
        return true;
    }
    (message.contains("decoded body exceeds") || message.contains("request body exceeds"))
        && names_byte_quantity(message)
}

/// Return whether the message names a byte quantity such as `26214400 bytes`,
/// `25MB`, or `30.000 mb`, so a size-capped error that counts bytes stays on
/// the byte path even when token or throttle prose rides along.
fn names_byte_quantity(message: &str) -> bool {
    let mut previous_was_number = false;
    for raw in message.split_whitespace() {
        let token = trim_punctuation(raw);
        if token.is_empty() {
            continue;
        }
        if is_numbered_byte_unit(token) || (is_byte_unit(token) && previous_was_number) {
            return true;
        }
        previous_was_number = is_plain_number(token);
    }
    false
}

/// Return whether the message carries explicit token-cap or TPM wording:
/// a counted cap like `8k tokens`, `token(s) limit`, `too many tokens`,
/// `prompt is too long`, context-size phrasing, or Groq TPM markers.
fn names_token_cap(message: &str) -> bool {
    contains_any(
        message,
        &[
            "(tpm)",
            "tokens per minute",
            "tokens/min",
            "token limit",
            "tokens limit",
            "too many tokens",
            "prompt is too long",
            "context length",
            "context size",
            "maximum context",
        ],
    ) || names_token_count(message)
}

/// Return whether the message counts tokens with a number, like
/// `250000 tokens` or `max size: 8k tokens`.
fn names_token_count(message: &str) -> bool {
    let mut previous_was_count = false;
    for raw in message.split_whitespace() {
        let token = trim_punctuation(raw);
        if token.is_empty() {
            continue;
        }
        if (token == "token" || token == "tokens") && previous_was_count {
            return true;
        }
        previous_was_count = is_numeric_count(token);
    }
    false
}

/// Return whether a `maximum size` phrase caps something other than body
/// bytes, like `maximum size of 100 tools` or `maximum size allowed for
/// max_tokens`.
fn names_non_byte_max_size(message: &str) -> bool {
    if message.contains("maximum size allowed for") {
        return true;
    }
    let mut rest = message;
    while let Some(found) = rest.find("maximum size of ") {
        let after = &rest[found + "maximum size of ".len()..];
        let number_end = after
            .find(|character: char| !matches!(character, '0'..='9' | ',' | '.'))
            .unwrap_or(after.len());
        let unit: String = after[number_end..]
            .trim_start()
            .chars()
            .take_while(char::is_ascii_alphanumeric)
            .collect();
        if number_end > 0 && !unit.is_empty() && !is_byte_unit(&unit) {
            return true;
        }
        rest = &rest[found + 1..];
    }
    false
}

/// Trim ASCII punctuation from both ends of a whitespace-separated token.
fn trim_punctuation(token: &str) -> &str {
    token.trim_matches(|character: char| !character.is_ascii_alphanumeric())
}

/// Return whether `token` is exactly a byte unit such as `bytes` or `mb`.
fn is_byte_unit(token: &str) -> bool {
    BYTE_UNITS.contains(&token)
}

/// Return whether `token` is a number immediately followed by a byte unit,
/// like `25MB` or `30.000kb`.
fn is_numbered_byte_unit(token: &str) -> bool {
    BYTE_UNITS
        .iter()
        .any(|unit| token.strip_suffix(unit).is_some_and(is_plain_number))
}

/// Return whether `token` is a plain numeric count like `4096` or `1,000,000`.
fn is_plain_number(token: &str) -> bool {
    !token.is_empty()
        && token.chars().any(|character| character.is_ascii_digit())
        && token
            .chars()
            .all(|character| character.is_ascii_digit() || matches!(character, ',' | '.'))
}

/// Return whether `token` is a numeric count optionally suffixed with one
/// `k`/`m` magnitude marker, like `4096`, `1,000,000`, or `8k`.
fn is_numeric_count(token: &str) -> bool {
    let body = token
        .strip_suffix(|character: char| matches!(character, 'k' | 'm'))
        .unwrap_or(token);
    is_plain_number(body)
}

const CDN_ERROR_SCAN_LIMIT: usize = 8 * 1024;

fn cdn_scan_prefix(body: &str) -> &str {
    let mut end = body.len().min(CDN_ERROR_SCAN_LIMIT);
    while end > 0 && !body.is_char_boundary(end) {
        end -= 1;
    }
    body.get(..end).unwrap_or_default()
}

const CDN_PAGE_MARKERS: [&str; 19] = [
    "cloudflare",
    "cf-ray",
    "cf-error",
    "akamai",
    "fastly",
    "cloudfront",
    "x-amz-cf-id",
    "x-cache",
    "x-served-by",
    "bad gateway",
    "gateway time-out",
    "gateway timeout",
    "service temporarily unavailable",
    "service unavailable",
    "origin is unreachable",
    "web server is down",
    "the origin web server",
    "request could not be satisfied",
    "error code: 5",
];

const HTML_PAGE_MARKERS: [&str; 5] = ["<html", "<!doctype html", "<head", "<body", "<title"];

/// Return whether a response is a transient CDN or edge error page.
///
/// Detection is limited to server/edge statuses (`>= 500`, excluding the
/// provider-overload `503`/`529`), a bounded UTF-8-aligned prefix of the body,
/// and either a structured JSON `cloudflare_error: true` marker or an HTML page
/// with a known edge-vendor marker. An arbitrarily large response is never fully
/// scanned or copied, and a JSON string field cannot spoof the structured marker.
#[must_use]
pub fn is_cdn_error_page(status: u16, content_type: Option<&str>, body: &str) -> bool {
    if !(500..600).contains(&status) || matches!(status, 503 | 529) {
        return false;
    }
    let prefix = cdn_scan_prefix(body).as_bytes();
    if json_cloudflare_error(prefix) {
        return true;
    }
    if let Some(content_type) = content_type
        && !is_html_content_type(content_type)
    {
        return false;
    }
    looks_like_html_page(prefix)
        && CDN_PAGE_MARKERS
            .iter()
            .any(|marker| contains_ascii_ignore_case(prefix, marker.as_bytes()))
}

fn json_cloudflare_error(prefix: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(prefix) else {
        return false;
    };
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(text.trim())
    else {
        return false;
    };
    map.get("cloudflare_error")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
        || map
            .get("error")
            .and_then(serde_json::Value::as_object)
            .and_then(|error| error.get("cloudflare_error"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
}

fn is_html_content_type(content_type: &str) -> bool {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or(content_type)
        .trim();
    mime.eq_ignore_ascii_case("text/html") || mime.eq_ignore_ascii_case("application/xhtml+xml")
}

fn looks_like_html_page(prefix: &[u8]) -> bool {
    let Some(start) = prefix.iter().position(|byte| !byte.is_ascii_whitespace()) else {
        return false;
    };
    prefix[start] == b'<'
        && HTML_PAGE_MARKERS
            .iter()
            .any(|marker| contains_ascii_ignore_case(prefix, marker.as_bytes()))
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack.len() >= needle.len()
        && haystack
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Per-turn accounting for the single fast retry of a CDN error page.
///
/// This is owned by one turn and shared through an [`std::sync::Arc`] across
/// that turn's requests; it is never global, so one turn cannot spend another
/// turn's retry. The atomic keeps it lock-free and cheap to share.
#[derive(Debug, Default)]
pub struct TurnFastRetryState {
    used: AtomicBool,
}

impl TurnFastRetryState {
    /// Create a fresh per-turn tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            used: AtomicBool::new(false),
        }
    }

    /// Return whether this turn already spent its fast retry.
    #[must_use]
    pub fn used(&self) -> bool {
        self.used.load(Ordering::SeqCst)
    }

    /// Return the turn to its initial state.
    pub fn reset(&self) {
        self.used.store(false, Ordering::SeqCst);
    }

    fn try_consume(&self) -> bool {
        self.used
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }
}

impl PartialEq for TurnFastRetryState {
    fn eq(&self, other: &Self) -> bool {
        self.used() == other.used()
    }
}

impl Eq for TurnFastRetryState {}

/// Decide whether a watched turn should make its one fast retry of a CDN page.
///
/// The retry fires at most once per turn, only for a watched turn on a genuine
/// CDN error page. Cloudflare echoes the page's own `retry_after` in a
/// `Retry-After` header; a header that is absent or exactly equal to the body's
/// value is that boilerplate. A header that differs from the body's value (or
/// any header when the body carries no matching value) is the origin's own
/// cooldown and is honoured without spending the turn's retry.
pub fn should_fast_retry_cdn_error(
    state: &TurnFastRetryState,
    status: u16,
    content_type: Option<&str>,
    body: &str,
    retry_after: Option<Duration>,
    watched: bool,
) -> bool {
    if !watched || state.used() || !is_cdn_error_page(status, content_type, body) {
        return false;
    }
    if let Some(header) = retry_after
        && body_retry_after(body) != Some(header)
    {
        return false;
    }
    state.try_consume()
}

fn body_retry_after(body: &str) -> Option<Duration> {
    let text = cdn_scan_prefix(body);
    if let Ok(serde_json::Value::Object(map)) =
        serde_json::from_str::<serde_json::Value>(text.trim())
        && let Some(seconds) = map.get("retry_after")
        && let Some(duration) = json_seconds(seconds)
    {
        return Some(duration);
    }
    html_retry_after_hint(text)
}

fn json_seconds(value: &serde_json::Value) -> Option<Duration> {
    let seconds = value
        .as_f64()
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)?;
    Duration::try_from_secs_f64(seconds).ok()
}

fn html_retry_after_hint(text: &str) -> Option<Duration> {
    const HINT: &str = "retry-after";
    let lower = text.to_ascii_lowercase();
    for (found, _) in lower.match_indices(HINT) {
        let hint_end = found + HINT.len();
        if hint_end > text.len() || !text.is_char_boundary(hint_end) {
            continue;
        }
        let Some(after_hint) = text.get(hint_end..) else {
            continue;
        };
        let rest = after_hint.trim_start();
        let rest = rest
            .strip_prefix(':')
            .or_else(|| rest.strip_prefix('='))
            .map_or(rest, str::trim_start);
        let number: String = rest
            .chars()
            .take_while(|character| character.is_ascii_digit() || *character == '.')
            .collect();
        if let Ok(seconds) = number.parse::<f64>()
            && seconds.is_finite()
            && seconds >= 0.0
            && let Ok(duration) = Duration::try_from_secs_f64(seconds)
        {
            return Some(duration);
        }
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn nvidia_screening_wording_is_a_reasoning_rejection_only_on_the_exact_host() {
        let message = "Error code: 422 - input rejected by content safety screening";
        for url in [
            "https://integrate.api.nvidia.com/v1",
            "https://INTEGRATE.API.NVIDIA.COM./v1/chat/completions",
        ] {
            assert!(is_nvidia_reasoning_rejection(message, url), "{url}");
        }
        for url in [
            "https://relay.example/v1",
            "https://integrate.api.nvidia.com.evil.example/v1",
            "https://evil.example/integrate.api.nvidia.com/v1",
            "https://integrate.api.nvidia.com@evil.example/v1",
        ] {
            assert!(!is_nvidia_reasoning_rejection(message, url), "{url}");
        }
        assert!(!is_nvidia_reasoning_rejection(
            "ordinary validation failure",
            "https://integrate.api.nvidia.com/v1"
        ));
    }

    #[test]
    fn closed_taxonomy_has_stable_strings_and_retry_verdicts() {
        let cases = [
            (ProviderFailureClass::RateLimit, "rate_limit", true),
            (ProviderFailureClass::Billing, "billing", false),
            (ProviderFailureClass::AuthPermanent, "auth_permanent", false),
            (ProviderFailureClass::Auth, "auth", false),
            (ProviderFailureClass::ServerError, "server_error", true),
            (ProviderFailureClass::Overloaded, "overloaded", true),
            (ProviderFailureClass::Timeout, "timeout", true),
            (
                ProviderFailureClass::ContextOverflow,
                "context_overflow",
                true,
            ),
            (
                ProviderFailureClass::ModelNotFound,
                "model_not_found",
                false,
            ),
            (
                ProviderFailureClass::ContentPolicy,
                "content_policy_blocked",
                false,
            ),
            (
                ProviderFailureClass::TooManyImages,
                "too_many_images",
                false,
            ),
            (ProviderFailureClass::Format, "format_error", false),
            (ProviderFailureClass::Transport, "transport", true),
            (ProviderFailureClass::Protocol, "protocol", false),
            (ProviderFailureClass::Cancelled, "cancelled", false),
            (ProviderFailureClass::Blocked, "blocked", false),
            (ProviderFailureClass::Unknown, "unknown", true),
        ];
        for (class, reason, retryable) in cases {
            assert_eq!(class.as_str(), reason);
            assert_eq!(class.is_retryable(), retryable);
            assert_eq!(
                serde_json::to_string(&class).unwrap(),
                format!("\"{reason}\"")
            );
            assert_eq!(
                serde_json::from_str::<ProviderFailureClass>(&format!("\"{reason}\"")).unwrap(),
                class
            );
        }
    }

    #[test]
    fn image_count_rejections_are_terminal_and_other_image_caps_stay_distinct() {
        for message in [
            "Too many images in request: 31 > 30",
            "Too much media",
            "Image count 5 exceeds limit 2 per request.",
            "Image count exceeds limit: 101 (max: 100)",
            "this model takes at most 4 new images per turn",
            "Total number of images exceeds the maximum allowed of 20.",
            "this model only supports one image while more than one image requested",
            "At most 0 image(s) may be provided in one prompt.",
            "Exceeded limit on max data-uri per request: 250",
        ] {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire.clone())),
                ProviderFailureClass::TooManyImages,
                "{message}"
            );
            assert!(
                !ProviderFailureClass::from_provider_error(&ProviderError::Http(wire))
                    .is_retryable()
            );
        }
        for message in [
            "image exceeds 10 MB maximum",
            "too much media: max 10 MB",
            "too many images: 10MB",
            "too many images for your daily quota",
            "too many images for your daily limit",
            "the number of image tokens (9000) exceeds the maximum allowed",
            "Image total pixels exceeds maximum allowed size",
            "too many PDF pages: max 100",
            "You've reached your image generation limit.",
            "You have reached your daily limit of 10 images.",
        ] {
            let wire = format!("HTTP 400: {message}");
            assert_ne!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::TooManyImages,
                "{message}"
            );
        }
    }

    #[test]
    fn missing_model_matcher_covers_upstream_phrases_case_insensitively() {
        for phrase in MODEL_NOT_FOUND_PATTERNS {
            let message = format!("provider: {}", phrase.to_ascii_uppercase());
            assert!(names_missing_model(&message), "{message}");
        }
        assert!(crate::diagnostics::names_missing_model(
            "MODEL `foo` WAS NOT FOUND"
        ));
    }

    #[test]
    fn quoted_missing_models_classify_as_model_not_found() {
        assert_eq!(
            ProviderFailureClass::ModelNotFound.as_str(),
            "model_not_found"
        );
        assert!(!ProviderFailureClass::ModelNotFound.is_retryable());

        let cases = [
            (400, "model 'Big-33B-Q4_K_M' not found"),
            (400, "model 'Inkling-2-Mini-UD-IQ3_XXS' not found"),
            (404, "model \"llama3.1-8b\" not found, try pulling it first"),
            (400, "model `foo` was not found"),
            (400, "model\t'foo'\r\nwas\nnot\tfound"),
        ];
        for (status, message) in cases {
            assert!(names_missing_model(message), "{message}");
            let wire = format!("HTTP {status}: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ModelNotFound,
                "{message}"
            );
        }
    }

    #[test]
    fn quoted_non_models_and_malformed_ids_stay_format_errors() {
        let cases = [
            (400, "tool 'browser_click' not found"),
            (400, "remodel 'x' not found"),
            (400, "model '' not found"),
            (404, "not found"),
            (400, "_model 'x' not found"),
            (400, "model 'x'not found"),
            (400, "model\u{a0}'x' not found"),
        ];
        for (status, message) in cases {
            let wire = format!("HTTP {status}: {message}");
            assert!(!names_missing_model(&wire), "{wire}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::Format,
                "{message}"
            );
        }
    }

    #[test]
    fn missing_model_does_not_override_more_specific_classes() {
        let cases = [
            (
                "insufficient_quota: model 'x' not found",
                ProviderFailureClass::Billing,
            ),
            (
                "content_filter: model 'x' not found",
                ProviderFailureClass::ContentPolicy,
            ),
            (
                "context length exceeded: model 'x' not found",
                ProviderFailureClass::ContextOverflow,
            ),
        ];
        for (message, expected) in cases {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "{message}"
            );
        }
    }

    #[test]
    fn status_classification_covers_terminal_provider_families() {
        let cases = [
            (402, "payment required", ProviderFailureClass::Billing),
            (429, "slow down", ProviderFailureClass::RateLimit),
            (429, "overloaded", ProviderFailureClass::Overloaded),
            (401, "bad key", ProviderFailureClass::Auth),
            (503, "busy", ProviderFailureClass::Overloaded),
            (500, "broken", ProviderFailureClass::ServerError),
            (408, "late", ProviderFailureClass::Timeout),
            (413, "", ProviderFailureClass::ContextOverflow),
            (
                413,
                "request entity too large",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                400,
                "context length exceeded",
                ProviderFailureClass::ContextOverflow,
            ),
            (400, "bad request", ProviderFailureClass::Format),
            (400, "content_filter", ProviderFailureClass::ContentPolicy),
        ];
        for (status, message, expected) in cases {
            let wire = format!("HTTP {status}: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected
            );
        }
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(
                "request failed: connection reset".to_owned()
            )),
            ProviderFailureClass::Transport
        );
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(
                "request failed: operation timed out".to_owned()
            )),
            ProviderFailureClass::Timeout
        );
    }

    #[test]
    fn input_limit_rejections_compress_instead_of_failing_as_format_errors() {
        let cases = [
            "Error code: 400 - [BadRequestError] Input too long: model context limit 1048576 tokens exceeded",
            "Error code: 400 - This text request is too large for the model's configured input limit.",
        ];
        for message in cases {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire.clone())),
                ProviderFailureClass::ContextOverflow,
                "{wire}"
            );
            // A status-less transport message with the same wording classifies the same way.
            assert_eq!(
                ProviderFailureClass::from_agent_error(&HermesError::Provider(message.to_owned())),
                Some(ProviderFailureClass::ContextOverflow),
                "{message}"
            );
        }
        // Any other 400 stays a format error.
        let wire = "HTTP 400: Error code: 400 - unsupported parameter: 'temperature'";
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(wire.to_owned())),
            ProviderFailureClass::Format
        );
    }

    #[test]
    fn parse_http_status_accepts_reason_phrases_and_rejects_out_of_range() {
        assert_eq!(
            parse_http_status("HTTP 429 Too Many Requests: slow down"),
            Some(429)
        );
        assert_eq!(parse_http_status("HTTP 401 Unauthorized"), Some(401));
        assert_eq!(parse_http_status("HTTP 413: too large"), Some(413));
        assert_eq!(parse_http_status("HTTP 99 Too Few"), None);
        assert_eq!(parse_http_status("HTTP 600 Too Many"), None);
        assert_eq!(parse_http_status("HTTP nope"), None);
        assert_eq!(parse_http_status("HTTP 4xx"), None);
        assert_eq!(parse_http_status("429 Too Many Requests: slow down"), None);
    }

    #[test]
    fn http_status_predicate_names_only_status_carrying_provider_errors() {
        for message in [
            "HTTP 429 Too Many Requests: slow down",
            "HTTP 503: overloaded",
            "HTTP 401: authentication failed",
        ] {
            assert!(
                names_http_status(&HermesError::Provider(message.to_owned())),
                "{message}"
            );
        }
        for error in [
            HermesError::Provider("transient transport drop".to_owned()),
            HermesError::Provider("request failed: connection reset".to_owned()),
            HermesError::Protocol("broken stream".to_owned()),
            HermesError::Timeout("request timed out".to_owned()),
            HermesError::Cancelled("stop requested".to_owned()),
        ] {
            assert!(!names_http_status(&error), "{error}");
        }
    }

    #[test]
    fn token_limit_wording_keeps_status_specific_classes() {
        let cases = [
            (
                400,
                "token limit exceeded",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                413,
                "too many tokens",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                422,
                "token limit exceeded",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                429,
                "token limit exceeded; try again in 20s",
                ProviderFailureClass::RateLimit,
            ),
            (
                429,
                "too many tokens per minute",
                ProviderFailureClass::RateLimit,
            ),
            (401, "token limit exceeded", ProviderFailureClass::Auth),
            (403, "too many tokens", ProviderFailureClass::Auth),
            (402, "token limit exceeded", ProviderFailureClass::Billing),
            (
                500,
                "token limit exceeded",
                ProviderFailureClass::ServerError,
            ),
            (503, "too many tokens", ProviderFailureClass::Overloaded),
        ];
        for (status, message, expected) in cases {
            let wire = format!("HTTP {status}: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "{status} {message}"
            );
        }
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(
                "HTTP 429 Too Many Requests: token limit exceeded".to_owned()
            )),
            ProviderFailureClass::RateLimit
        );
    }

    #[test]
    fn validation_errors_are_not_classified_as_retryable_transport() {
        assert_eq!(
            ProviderFailureClass::from_agent_error(&HermesError::Validation(
                "image detail must be 'auto', 'low', or 'high'".to_owned()
            )),
            None
        );
    }

    #[test]
    fn ssrf_and_cancelled_failures_are_not_retryable() {
        let cases = [
            (
                ProviderError::Ssrf("blocked target".to_owned()),
                ProviderFailureClass::Blocked,
            ),
            (
                ProviderError::Cancelled("cancelled before send".to_owned()),
                ProviderFailureClass::Cancelled,
            ),
        ];
        for (error, expected) in cases {
            let class = ProviderFailureClass::from_provider_error(&error);
            assert_eq!(class, expected);
            assert!(!class.is_retryable(), "{error}");
            let verdict = ProviderFailureVerdict::new(class, None, 1);
            assert!(!verdict.failure_retryable, "{error}");
        }
    }

    #[test]
    fn http_413_routes_by_what_it_caps() {
        let cases = [
            // A 413 naming bytes stays a byte cap even with token or throttle prose.
            (
                "Request Entity Too Large",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "413 Request Entity Too Large. Please reduce the size and try again in a few minutes.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large. Max body size is 20MB (about 1,000,000 tokens).",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "413 Request Entity Too Large. Tip: large images use ~1600 tokens; reduce image size.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request body too large (25MB > 20MB). Reduce images or tokens.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "request exceeds the maximum size",
                ProviderFailureClass::ContextOverflow,
            ),
            // Token-cap / TPM wording compacts instead of shrinking images.
            (
                "prompt is too long: 250000 tokens > 200000 maximum",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request body too large. Max size: 8k tokens.",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large for model `llama-3.3-70b-versatile` on tokens per minute (TPM): \
                 Limit 6000, Requested 7934, please reduce your message size (code: rate_limit_exceeded)",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Request too large (TPM): Limit 6000, Requested 7934",
                ProviderFailureClass::ContextOverflow,
            ),
            (
                "Payload size exceeds the token limit of 8192",
                ProviderFailureClass::ContextOverflow,
            ),
            // Pure throttle wording backs off instead of shrinking a single body.
            (
                "Rate limit exceeded: too many requests, try again in 20s",
                ProviderFailureClass::RateLimit,
            ),
            // Fallback: a 413 with no recognized wording is treated as bytes.
            (
                "Error code: 413 - {\"error\": \"request too large\", \"max_tokens\": 4096}",
                ProviderFailureClass::ContextOverflow,
            ),
        ];
        for (message, expected) in cases {
            let wire = format!("HTTP 413: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "413 message: {message}"
            );
        }
    }

    #[test]
    fn http_413_backs_off_only_for_throttle_wording() {
        // Generic "try again" advice signals no cap and no throttle, so it
        // falls back to the byte-cap class instead of backing off.
        let generic = "The request is too large. Please try again with a smaller request.";
        assert_eq!(classify_413(generic), ProviderFailureClass::ContextOverflow);
        let wire = format!("HTTP 413: {generic}");
        assert_eq!(
            ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
            ProviderFailureClass::ContextOverflow
        );
        // Time-qualified retry advice and explicit throttle wording still
        // back off.
        for message in [
            "Request Entity Too Large ... try again in a few minutes",
            "rate limit exceeded",
            "too many requests",
            "requests per minute exceeded",
            "requests per second exceeded",
            "request throttled",
            "please slow down",
        ] {
            assert_eq!(
                classify_413(message),
                ProviderFailureClass::RateLimit,
                "413 throttle wording: {message}"
            );
        }
    }

    #[test]
    fn hosted_400_byte_caps_recover_instead_of_failing_the_turn() {
        let byte_caps = [
            "The message size (30037042 bytes) exceeds 30.000MB limit.",
            "Request exceeds the maximum size",
            "Please make sure your payload is below 26214400 bytes in size. For larger payloads, \
             please use the Assets API.",
            "Upstream request failed: [invalid_request_error] decoded body exceeds 50331648 bytes",
        ];
        for message in byte_caps {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ContextOverflow,
                "hosted 400 byte cap: {message}"
            );
            // Status-less re-wraps reach the same recovery through the transport path.
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(message.to_owned())),
                ProviderFailureClass::ContextOverflow,
                "status-less byte cap: {message}"
            );
        }

        let not_byte_caps = [
            (
                "system message size exceeds 32 kb",
                ProviderFailureClass::Format,
            ),
            (
                "tool message size exceeds 1 kb limit",
                ProviderFailureClass::Format,
            ),
            (
                "image message size exceeds 5 mb",
                ProviderFailureClass::Format,
            ),
            (
                "message size exceeds 1000 characters",
                ProviderFailureClass::Format,
            ),
            (
                "Request exceeds the maximum size of 100 tools",
                ProviderFailureClass::Format,
            ),
            (
                "request exceeds the maximum size allowed for max_tokens",
                ProviderFailureClass::Format,
            ),
            (
                "response body exceeds 50331648 bytes",
                ProviderFailureClass::Format,
            ),
        ];
        for (message, expected) in not_byte_caps {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                expected,
                "non-body 400 cap: {message}"
            );
        }
    }

    #[test]
    fn response_size_errors_do_not_trigger_request_compression() {
        for message in [
            "Response payload too large",
            "Response size exceeds the limit of 8000 bytes",
            "Response body is larger than the maximum allowed size",
            "Response: body size exceeds 50331648 bytes",
            "Response content-length exceeds 50331648 bytes",
            "Response content-length exceeds the limit of 50331648 bytes",
            "Response content-length 50331649 exceeds 50331648 bytes",
            "Response content-length 50331649 exceeds the limit of 50331648 bytes",
            "Response  decoded body exceeds 50331648 bytes",
        ] {
            for (wire, expected) in [
                (message.to_owned(), ProviderFailureClass::Transport),
                (format!("HTTP 400: {message}"), ProviderFailureClass::Format),
            ] {
                assert_eq!(
                    ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                    expected,
                    "response-only cap: {message}"
                );
            }
            for mixed in [
                format!("{message}; prompt is too long"),
                format!("{message}; request body too large"),
            ] {
                for wire in [mixed.clone(), format!("HTTP 400: {mixed}")] {
                    assert_eq!(
                        ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                        ProviderFailureClass::ContextOverflow,
                        "mixed cap: {mixed}"
                    );
                }
            }
        }
    }

    #[test]
    fn request_history_response_caps_still_compress() {
        for message in [
            "MCP tool response payload too large",
            "function response size exceeds the limit",
            "function_response.response payload exceeds the limit of 1048576 bytes",
            "The request/response size exceeds the limit",
            "request and response size exceeds the limit",
            "request or response size exceeds the limit",
        ] {
            for wire in [message.to_owned(), format!("HTTP 400: {message}")] {
                assert_eq!(
                    ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                    ProviderFailureClass::ContextOverflow,
                    "request-history cap: {message}"
                );
            }
        }
    }

    #[test]
    fn response_size_mask_is_utf8_safe_and_matches_upstream_boundaries() {
        assert_eq!(mask_response_size_phrases(""), "");
        for (message, expected) in [
            ("🦀 雪; response body too large; λ", "🦀 雪;  ; λ"),
            ("response\u{a0}decoded\u{2003}content length too large", " "),
            ("response:size 42 exceeds the limit", " "),
            ("response payload too big", " "),
            (
                "response body is larger than the maximum allowed size",
                "  is larger than the maximum allowed size",
            ),
            ("preresponse size too large", "preresponse size too large"),
            ("response sizes too large", "response sizes too large"),
            ("response_body too large", "response_body too large"),
            ("\0🦀\u{200b}", "\0🦀\u{200b}"),
        ] {
            assert_eq!(mask_response_size_phrases(message), expected, "{message:?}");
        }
        for prefix in [
            "tool ",
            "function ",
            "function_response.",
            "request/",
            "request and ",
            "request or ",
        ] {
            let message = format!("{prefix}response size exceeds the limit");
            let masked = mask_response_size_phrases(&message);
            assert_eq!(masked.as_ref(), message.as_str());
        }
    }

    #[test]
    fn explicit_token_cap_400_is_context_overflow() {
        for message in [
            "Payload size exceeds the token limit of 8192",
            "Request body too large: too many tokens",
        ] {
            let wire = format!("HTTP 400: {message}");
            assert_eq!(
                ProviderFailureClass::from_provider_error(&ProviderError::Http(wire)),
                ProviderFailureClass::ContextOverflow,
                "token cap 400: {message}"
            );
        }
    }

    #[test]
    fn tally_outlives_retry_resets_and_restarts_only_for_turn_or_route_visit() {
        let mut tally = RouteAttemptTally::default();
        assert_eq!(tally.record(10, 3), 1);
        assert_eq!(tally.record(10, 3), 2);
        assert_eq!(tally.record(10, 3), 3);
        assert_eq!(tally.failed_attempts(), 3);
        assert_eq!(tally.record(10, 4), 1);
        assert_eq!(tally.record(10, 3), 1);
        assert_eq!(tally.record(11, 3), 1);
        assert_eq!(tally.turn_id(), Some(11));
        assert_eq!(tally.route_visit(), Some(3));
    }

    #[test]
    fn verdict_contains_only_typed_failure_values() {
        let tracker = ProviderTurnTracker::new();
        let route = ProviderRoute::new("test", "model");
        tracker.record_failure(&route, ProviderFailureClass::RateLimit, Some(1_234));
        tracker.record_failure(&route, ProviderFailureClass::ContentPolicy, None);
        let verdict = tracker.latest_failure().unwrap();
        let fields = TurnFailureFields::from_verdict(&verdict);
        assert_eq!(fields.failure_attempts, Some(2));
        assert_eq!(
            fields.failure_class,
            Some(ProviderFailureClass::ContentPolicy)
        );
        assert_eq!(fields.failure_retryable, Some(false));
        assert_eq!(fields.failure_resets_at, None);
        let encoded = serde_json::to_string(&fields).unwrap();
        assert!(!encoded.contains("provider-body-marker"));
        assert_eq!(
            encoded,
            "{\"failure_class\":\"content_policy_blocked\",\"failure_retryable\":false,\"failure_resets_at\":null,\"failure_attempts\":2}"
        );
    }

    #[test]
    fn advertised_reset_is_capped_to_the_retry_after_ceiling() {
        let mut headers = HeaderMap::new();
        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        for extreme in [
            "172800",
            "18446744073709551615",
            "9223372036854775807",
            "1e300",
        ] {
            headers.insert(RETRY_AFTER, extreme.parse().unwrap());
            let reset = advertised_reset_at(&headers).unwrap();
            assert!(
                reset >= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS - 1),
                "{extreme}"
            );
            assert!(
                reset <= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS + 1),
                "{extreme}"
            );
        }

        let date = OffsetDateTime::now_utc() + time::Duration::seconds(1_800);
        headers.insert(RETRY_AFTER, date.format(&Rfc2822).unwrap().parse().unwrap());
        assert_eq!(
            advertised_reset_at(&headers),
            Some(u64::try_from(date.unix_timestamp()).unwrap())
        );

        let far_date = OffsetDateTime::now_utc() + time::Duration::seconds(172_800);
        headers.insert(
            RETRY_AFTER,
            far_date.format(&Rfc2822).unwrap().parse().unwrap(),
        );
        let reset = advertised_reset_at(&headers).unwrap();
        assert!(reset >= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS - 1));
        assert!(reset <= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS + 1));

        for invalid in ["-1", "NaN", "inf"] {
            headers.insert(RETRY_AFTER, invalid.parse().unwrap());
            assert_eq!(
                advertised_reset_at(&headers),
                None,
                "invalid Retry-After must not fabricate a reset: {invalid}"
            );
        }

        let reset = epoch_seconds_after(Duration::from_secs(u64::MAX)).unwrap();
        assert!(reset >= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS - 1));
        assert!(reset <= before.saturating_add(MAX_ADVERTISED_RETRY_AFTER_SECS + 1));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn nested_tracker_does_not_modify_parent_tally() {
        let parent = ProviderTurnTracker::new();
        let parent_route = ProviderRoute::new("parent", "model");
        scope_provider_turn(parent.clone(), async {
            parent.record_failure(&parent_route, ProviderFailureClass::RateLimit, None);
            let child = ProviderTurnTracker::new();
            scope_provider_turn(child.clone(), async {
                child.record_failure(
                    &ProviderRoute::new("child", "model"),
                    ProviderFailureClass::ContentPolicy,
                    None,
                );
            })
            .await;
            parent.record_failure(&parent_route, ProviderFailureClass::ContentPolicy, None);
        })
        .await;
        assert_eq!(parent.latest_failure().unwrap().failure_attempts, 2);
    }

    #[test]
    fn html_retry_after_hint_scans_every_match() {
        assert_eq!(
            html_retry_after_hint("x retry-after: abc retry-after: 5"),
            Some(Duration::from_secs(5))
        );
    }

    #[test]
    fn html_retry_after_hint_uses_multibyte_safe_offsets() {
        assert_eq!(
            html_retry_after_hint("éé retry-after: bad éé retry-after: 7"),
            Some(Duration::from_secs(7))
        );
    }

    const CLOUDFLARE_PAGE: &str = "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head>\
<body><h1>502 Bad Gateway</h1><p>cloudflare</p><p>Retry-After: 30</p></body></html>";

    const CLOUDFLARE_PAGE_WITHOUT_RETRY_AFTER: &str = "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head>\
<body><h1>502 Bad Gateway</h1><p>cloudflare</p></body></html>";

    #[test]
    fn cdn_error_pages_are_html_server_errors_only() {
        for status in [502, 504, 520, 522, 530] {
            assert!(
                is_cdn_error_page(status, Some("text/html; charset=UTF-8"), CLOUDFLARE_PAGE),
                "{status}"
            );
        }
        for (status, content_type, body) in [
            (400, Some("text/html"), CLOUDFLARE_PAGE),
            (429, Some("text/html"), CLOUDFLARE_PAGE),
            (503, Some("text/html"), CLOUDFLARE_PAGE),
            (529, Some("text/html"), CLOUDFLARE_PAGE),
            (502, Some("application/json"), CLOUDFLARE_PAGE),
            (502, Some("text/html"), "{\"error\":\"bad gateway\"}"),
            (502, None, "{\"error\":\"bad gateway\"}"),
            (
                502,
                Some("text/html"),
                "<html><body>origin ok</body></html>",
            ),
            (
                502,
                Some("text/html"),
                "<html><head><title>Error 500</title></head></html>",
            ),
        ] {
            assert!(
                !is_cdn_error_page(status, content_type, body),
                "{status} {content_type:?}"
            );
        }
    }

    #[test]
    fn cloudflare_json_pages_require_the_structured_flag() {
        for body in [
            "{\"cloudflare_error\":true,\"retryable\":true,\"retry_after\":60}",
            "{\"error\":{\"cloudflare_error\":true}}",
        ] {
            assert!(
                is_cdn_error_page(502, Some("application/json"), body),
                "{body}"
            );
        }
        for body in [
            "{\"error\":\"cloudflare_error: true\"}",
            "{\"message\":\"bad gateway 'cloudflare_error': true\"}",
            "{\"cloudflare_error\":false}",
        ] {
            assert!(
                !is_cdn_error_page(502, Some("application/json"), body),
                "{body}"
            );
        }
        assert!(!is_cdn_error_page(
            503,
            Some("application/json"),
            "{\"cloudflare_error\":true}"
        ));
        assert!(!is_cdn_error_page(
            529,
            Some("application/json"),
            "{\"cloudflare_error\":true}"
        ));
    }

    #[test]
    fn cdn_error_pages_recognize_common_edge_vendors() {
        for body in [
            "<html><body>Akamai Reference #18.abc</body></html>",
            "<html><body>Fastly error: unknown domain</body></html>",
            "<html><body>CloudFront: request could not be satisfied</body></html>",
            "<!doctype html><title>Access blocked</title><body>cf-error-details</body>",
        ] {
            assert!(is_cdn_error_page(502, Some("text/html"), body), "{body}");
        }
    }

    #[test]
    fn watched_turn_gets_one_fast_retry_of_a_cloudflare_page() {
        let state = TurnFastRetryState::new();
        assert!(!state.used());
        assert!(should_fast_retry_cdn_error(
            &state,
            502,
            Some("text/html"),
            CLOUDFLARE_PAGE,
            Some(Duration::from_secs(30)),
            true,
        ));
        assert!(state.used());
        assert!(!should_fast_retry_cdn_error(
            &state,
            522,
            Some("text/html"),
            CLOUDFLARE_PAGE,
            None,
            true,
        ));
        state.reset();
        assert!(!should_fast_retry_cdn_error(
            &state,
            520,
            Some("text/html"),
            CLOUDFLARE_PAGE,
            Some(Duration::from_secs(30)),
            false,
        ));
        assert!(!state.used());
        assert!(should_fast_retry_cdn_error(
            &state,
            520,
            Some("text/html"),
            CLOUDFLARE_PAGE,
            Some(Duration::from_secs(30)),
            true,
        ));
    }

    #[test]
    fn origin_retry_after_that_differs_from_the_page_is_honoured_without_spending() {
        let state = TurnFastRetryState::new();
        assert!(!should_fast_retry_cdn_error(
            &state,
            502,
            Some("text/html"),
            CLOUDFLARE_PAGE,
            Some(Duration::from_secs(120)),
            true,
        ));
        assert!(!state.used());
        assert!(!should_fast_retry_cdn_error(
            &state,
            502,
            Some("text/html"),
            CLOUDFLARE_PAGE_WITHOUT_RETRY_AFTER,
            Some(Duration::from_secs(30)),
            true,
        ));
        assert!(!state.used());
        assert!(should_fast_retry_cdn_error(
            &state,
            502,
            Some("application/json"),
            "{\"cloudflare_error\":true,\"retry_after\":30}",
            Some(Duration::from_secs(30)),
            true,
        ));
        assert!(state.used());
    }

    #[test]
    fn json_rate_limits_and_server_errors_are_never_fast_retried() {
        for (status, body) in [
            (429, "{\"error\":\"rate limit\",\"retry_after\":60}"),
            (500, "{\"error\":\"internal server error\"}"),
            (503, "{\"error\":\"overloaded\"}"),
            (
                529,
                "{\"error\":{\"type\":\"overloaded_error\"},\"retry_after\":60}",
            ),
        ] {
            let state = TurnFastRetryState::new();
            assert!(
                !should_fast_retry_cdn_error(
                    &state,
                    status,
                    Some("application/json"),
                    body,
                    Some(Duration::from_secs(60)),
                    true,
                ),
                "{status}"
            );
            assert!(!state.used());
        }
    }

    #[test]
    fn cdn_scan_prefix_preserves_utf8_at_the_limit() {
        let mut body = String::from("<html><body>cloudflare bad gateway Retry-After: 17 ");
        let padding = CDN_ERROR_SCAN_LIMIT - body.len() - 1;
        body.push_str(&" ".repeat(padding));
        body.push('é');
        body.push_str("</body></html>");

        assert!(!body.is_char_boundary(CDN_ERROR_SCAN_LIMIT));
        let prefix = cdn_scan_prefix(&body);
        assert_eq!(prefix.len(), CDN_ERROR_SCAN_LIMIT - 1);
        assert!(std::str::from_utf8(prefix.as_bytes()).is_ok());
        assert!(is_cdn_error_page(502, Some("text/html"), &body));
        assert_eq!(body_retry_after(&body), Some(Duration::from_secs(17)));
    }

    #[test]
    fn huge_bodies_are_scanned_only_in_a_bounded_prefix() {
        let mut body = String::from("<html><body>");
        body.push_str(&"x".repeat(CDN_ERROR_SCAN_LIMIT));
        body.push_str("cloudflare bad gateway</body></html>");
        assert!(!is_cdn_error_page(502, Some("text/html"), &body));

        let mut bounded = CLOUDFLARE_PAGE.to_owned();
        bounded.push_str(&"y".repeat(4 * 1024 * 1024));
        assert!(is_cdn_error_page(502, Some("text/html"), &bounded));
    }

    #[test]
    fn usage_limit_reset_phrasings_are_transient_signals() {
        for message in [
            "usage limit reached, resets until 2026-12-31 10:00:00",
            "quota exceeded, Resets until 2026-12-31T10:00:00Z",
            "quota exceeded, rests until 2026-12-31T10:00:00Z",
            "limit exceeded, Reset at 15:00 UTC",
            "usage limit, try again in 5 minutes",
        ] {
            assert!(
                usage_limit_has_transient_signal(message, None, None),
                "{message}"
            );
        }
        assert!(!usage_limit_has_transient_signal(
            "insufficient credits: your balance is depleted",
            None,
            None
        ));
        let body = json!({"error": {"resets_at": 1_800_000_000}});
        assert!(usage_limit_has_transient_signal("quota", Some(&body), None));
        // A top-level reset counts even when a nested error object is present.
        let body = json!({"resets_in_seconds": 30, "error": {"message": "quota"}});
        assert!(usage_limit_has_transient_signal("quota", Some(&body), None));
        let empty = json!({"reset_at": "", "error": {"resets_at": null}});
        assert!(!usage_limit_has_transient_signal(
            "quota",
            Some(&empty),
            None
        ));
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, "30".parse().unwrap());
        assert!(usage_limit_has_transient_signal(
            "quota",
            None,
            Some(&headers)
        ));
    }

    #[test]
    fn google_quota_walls_are_classified_from_their_structured_details() {
        let spending = json!({
            "status": "RESOURCE_EXHAUSTED",
            "message": "Your project has exceeded its monthly spending cap.",
        });
        let wall = google_quota_wall(
            &spending,
            "your project has exceeded its monthly spending cap.",
        )
        .unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GoogleSpendingCap);
        assert_eq!(wall.class, ProviderFailureClass::Billing);
        assert!(!wall.model_credits);
        assert_eq!(wall.reset_at, None);

        let per_day = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "generativelanguage.googleapis.com/PerDay", "quotaValue": 10}],
            }],
        });
        let wall = google_quota_wall(&per_day, "quota exceeded").unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GooglePerDay);
        assert_eq!(wall.class, ProviderFailureClass::RateLimit);
        assert!(wall.model_credits);
        assert!(wall.reset_at.is_some());

        let per_model_zero = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "generativelanguage.googleapis.com/PerModel", "quotaValue": 0}],
            }],
        });
        let wall = google_quota_wall(&per_model_zero, "quota exceeded").unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GoogleZeroAllowance);
        assert_eq!(wall.class, ProviderFailureClass::Billing);
        assert!(wall.model_credits);
        assert!(wall.reset_at.is_some());

        let per_day_with_model_marker = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "generativelanguage.googleapis.com/PerDayPerProjectPerModel", "quotaValue": 10}],
            }],
        });
        let wall = google_quota_wall(&per_day_with_model_marker, "quota exceeded").unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GooglePerDay);
        assert_eq!(wall.class, ProviderFailureClass::RateLimit);

        let unstated_zero = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "generativelanguage.googleapis.com/PerModel"}],
            }],
        });
        assert!(google_quota_wall(&unstated_zero, "limit: 0, model: gemini").is_some());
        assert_eq!(google_quota_wall(&unstated_zero, "quota exceeded"), None);

        let minute = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "generativelanguage.googleapis.com/PerMinute", "quotaValue": 5}],
            }],
        });
        assert_eq!(google_quota_wall(&minute, "quota exceeded"), None);
        assert_eq!(
            google_quota_wall(&json!({"status": "OK"}), "quota exceeded"),
            None
        );
    }

    #[test]
    fn zero_allowance_headers_refuse_a_model_without_throttling() {
        let mut headers = HeaderMap::new();
        headers.insert("x-ratelimit-limit-req-minute", "0".parse().unwrap());
        assert!(zero_model_allowance(&headers));
        let wall =
            classify_rate_limit_wall(Some("1300"), Some(&headers), None, "slow down").unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::MistralZeroAllowance);
        assert_eq!(wall.class, ProviderFailureClass::Billing);
        assert!(!wall.retryable);
        assert!(wall.model_only);
        assert!(!wall.credential_judged);
        assert_eq!(wall.reset_at, None);
        assert_eq!(
            classify_rate_limit_wall(Some("1300"), None, None, "slow down"),
            None
        );
        let mut other = HeaderMap::new();
        other.insert("x-ratelimit-limit-audio-seconds", "0".parse().unwrap());
        other.insert("x-ratelimit-limit-tokens-month", "12".parse().unwrap());
        assert!(!zero_model_allowance(&other));
        assert_eq!(
            classify_rate_limit_wall(Some("1300"), Some(&other), None, "slow down"),
            None
        );
    }

    #[test]
    fn a_google_wall_classifies_without_burning_the_short_wait_budget() {
        let payload = json!({
            "status": "RESOURCE_EXHAUSTED",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "aiplatform.googleapis.com/PerDay", "quotaValue": 1}],
            }],
        });
        let wall = classify_rate_limit_wall(None, None, Some(&payload), "quota exceeded").unwrap();
        assert_eq!(wall.kind, RateLimitWallKind::GooglePerDay);
        assert_eq!(wall.class, ProviderFailureClass::RateLimit);
        assert!(!wall.retryable);
        assert!(wall.model_only);
        assert!(!wall.credential_judged);
        assert!(wall.reset_at.is_some());
        assert_eq!(
            classify_rate_limit_wall(None, None, None, "slow down"),
            None
        );
    }
}
