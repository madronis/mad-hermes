#![forbid(unsafe_code)]

//! MCP connect rate-limit (`Retry-After`) latching and missing-permission
//! reporting for tool calls.
//!
//! Ports the connect-phase 429 semantics and the 403 `insufficient_scope`
//! reporting of the upstream MCP client:
//!
//! - A remote server behind a throttle answers a connect burst with HTTP 429.
//!   A 429 says nothing about protocol or transport support, so it never
//!   triggers the discover-to-initialize or Streamable HTTP-to-SSE fallback;
//!   the connect fails as rate limited, naming the status, the URL, and the
//!   wait the server's `Retry-After` asked for.
//! - The rejection recorder ignores session-termination `DELETE` responses,
//!   late successful responses, and the SDK's optional background `GET` stream
//!   once a 429 is recorded, so a throttled request's 429 survives teardown and
//!   a late 2xx cannot erase it; clearing happens only at the handshake and
//!   discovery lifecycle points. `Retry-After` is clamped to the
//!   parked self-probe interval once, at record time, so every later wait,
//!   error text, and connect cooldown agrees.
//! - The 429 that failed a connect attempt is latched for the whole connect
//!   phase (handshake through `tools/list`, first connect and every reconnect
//!   alike) and cleared when a phase succeeds or the attempt fails for another
//!   reason, so a live session's tool-call 429 never relabels a later network
//!   drop. A retry-after wait ends only when the server's configured endpoint
//!   changes, and a cooldown extended by a `Retry-After` does not hold a
//!   different endpoint.
//! - A tool call a server refused with 403 `insufficient_scope` reports which
//!   scope is missing and which commands grant it, never reports a call that
//!   timed out while waiting for approval as one that did not run, and never
//!   puts server-written scope names through a shell command unfiltered.

use std::collections::BTreeMap;
use std::time::Duration;

use hermes_security::Redactor;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;

/// The one `Retry-After` cap shared by every wait, error text, and cooldown.
pub const PARKED_RETRY_INTERVAL: Duration = Duration::from_secs(300);

/// Ceiling of a connect attempt's exponential backoff.
pub const MAX_BACKOFF_SECONDS: Duration = Duration::from_secs(60);

/// First geometric cooldown step after a failed connect.
pub const CONNECT_RETRY_BASE_BACKOFF: Duration = Duration::from_secs(30);

/// Ceiling of the geometric cooldown after failed connects.
pub const CONNECT_RETRY_MAX_BACKOFF: Duration = Duration::from_secs(600);

/// Default connect timeout when a server config names none.
pub const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(60);

/// Initial connect attempts made before a failure becomes permanent.
pub const MAX_INITIAL_CONNECT_RETRIES: u32 = 3;

/// Park reason whose revival wakes at the latched `Retry-After` instead of the
/// parked self-probe interval. Any other park keeps the normal interval, so a
/// short `Retry-After` cannot drive a tight retry loop.
pub const RATE_LIMITED_PARK_REASON: &str = "after a rate-limited initial connection";

/// Longest scope string a challenge may name before it is treated as noise.
const MAX_PLAIN_SCOPE_CHARS: usize = 1_000;

/// How much of a `Retry-After` wait counts as "still pending" for the error
/// text. A shorter remainder reads as "no wait named".
const NAMED_WAIT_MINIMUM: Duration = Duration::from_millis(500);

/// Parses a `Retry-After` header value into seconds, clamped at zero.
///
/// Accepts delta-seconds and an HTTP-date. `None` when the value is absent,
/// empty, or unparseable.
#[must_use]
pub fn parse_retry_after(value: Option<&str>) -> Option<f64> {
    let raw = value?.trim();
    if raw.is_empty() {
        return None;
    }
    if let Ok(seconds) = raw.parse::<f64>() {
        return seconds.is_finite().then(|| seconds.max(0.0));
    }
    let when = OffsetDateTime::parse(raw, &Rfc2822).ok()?;
    let now = OffsetDateTime::now_utc();
    Some((when - now).as_seconds_f64().max(0.0))
}

/// The monotonic deadline a 429's `Retry-After` names, clamped once at
/// [`PARKED_RETRY_INTERVAL`].
#[must_use]
pub fn retry_after_deadline(wait_secs: Option<f64>, now_secs: f64) -> Option<f64> {
    wait_secs.map(|seconds| now_secs + seconds.min(parked_retry_interval_secs()))
}

/// [`PARKED_RETRY_INTERVAL`] as seconds, for `f64` deadline arithmetic.
#[must_use]
pub const fn parked_retry_interval_secs() -> f64 {
    300.0
}

/// One HTTP rejection the Streamable HTTP client observed, already sanitized.
///
/// The URL and body arrive redacted from the wire; [`std::fmt::Debug`] never
/// shows them again.
#[derive(Clone, Default, PartialEq)]
pub struct HttpRejection {
    /// Response status code.
    pub status: u16,
    /// Request method, uppercased.
    pub method: String,
    /// Request URL as shown to users (credentials stripped).
    pub url: String,
    /// Sanitized response body head.
    pub body: String,
    /// Monotonic deadline the 429's `Retry-After` named, when present.
    pub retry_at: Option<f64>,
}

impl std::fmt::Debug for HttpRejection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HttpRejection")
            .field("status", &self.status)
            .field("method", &self.method)
            .field("url", &redacted_len(&self.url))
            .field("body", &redacted_len(&self.body))
            .field("retry_at_set", &self.retry_at.is_some())
            .finish()
    }
}

/// A diagnostics placeholder that keeps only a value's length.
fn redacted_len(value: &str) -> String {
    format!("[{} chars, redacted]", value.chars().count())
}

/// One recorded response handed to the rejection recorder.
///
/// The URL and body arrive redacted from the wire; [`std::fmt::Debug`] never
/// shows them again.
#[derive(Clone, Copy)]
pub struct RecordedResponse<'a> {
    /// Response status code.
    pub status: u16,
    /// Request method.
    pub method: &'a str,
    /// Request URL as shown to users.
    pub url: &'a str,
    /// Sanitized response body head.
    pub body: &'a str,
    /// Parsed `Retry-After` seconds, when the response named one.
    pub retry_after_secs: Option<f64>,
    /// Monotonic clock reading the response arrived at.
    pub now_secs: f64,
}

impl std::fmt::Debug for RecordedResponse<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RecordedResponse")
            .field("status", &self.status)
            .field("method", &self.method)
            .field("url", &redacted_len(self.url))
            .field("body", &redacted_len(self.body))
            .field("retry_after_secs", &self.retry_after_secs)
            .field("now_secs", &self.now_secs)
            .finish()
    }
}

impl HttpRejection {
    /// Records one response with the recorder's rules.
    ///
    /// A success never replaces what is recorded: a late 2xx from a teardown
    /// or background leg cannot erase the rejection of the request that
    /// failed, and clearing happens only at the handshake and discovery
    /// lifecycle points. A session-termination `DELETE` is best effort and
    /// runs during teardown after the request that failed, so its answer
    /// never replaces that request's rejection either. The SDK's optional
    /// background `GET` stream (servers without one answer 405) may likewise
    /// not replace a recorded 429, while a `GET` refusal with no 429 before it
    /// is still recorded for the SSE transport. A 429 stores its clamped
    /// `Retry-After` deadline.
    pub fn record(&mut self, response: RecordedResponse<'_>) {
        if response.status < 400 {
            return;
        }
        if response.method.eq_ignore_ascii_case("DELETE") {
            return;
        }
        if response.method.eq_ignore_ascii_case("GET") && self.status == 429 {
            return;
        }
        let retry_at = if response.status == 429 {
            retry_after_deadline(response.retry_after_secs, response.now_secs)
        } else {
            None
        };
        *self = Self {
            status: response.status,
            method: response.method.to_ascii_uppercase(),
            url: response.url.to_owned(),
            body: response.body.to_owned(),
            retry_at,
        };
    }
}

/// The rate-limit error for a connect a throttled host refused.
///
/// A 429 says nothing about protocol or transport support, so no fallback runs.
/// The message names the status, the URL, and the remaining wait.
#[derive(Clone, PartialEq, Eq)]
pub struct McpRateLimitedError {
    message: String,
    retry_after: Option<Duration>,
}

impl McpRateLimitedError {
    /// Builds the error for one recorded 429 rejection.
    #[must_use]
    pub fn new(server_name: &str, rejection: &HttpRejection, wait: Option<Duration>) -> Self {
        let body = if rejection.body.is_empty() {
            String::new()
        } else {
            format!(": {}", rejection.body)
        };
        let wait_text = match wait {
            Some(wait) if wait >= NAMED_WAIT_MINIMUM => {
                format!("; retrying in {}s as its Retry-After asks", wait.as_secs())
            }
            _ => String::new(),
        };
        Self {
            message: format!(
                "MCP server '{server_name}': rate limited (HTTP 429 from {} {}{body}){wait_text}",
                rejection.method, rejection.url
            ),
            retry_after: wait,
        }
    }

    /// The wait the server's `Retry-After` asked for, already capped.
    #[must_use]
    pub const fn retry_after(&self) -> Option<Duration> {
        self.retry_after
    }
}

impl std::fmt::Display for McpRateLimitedError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::fmt::Debug for McpRateLimitedError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpRateLimitedError")
            .field("message", &Redactor::redact_text(&self.message, None))
            .field("retry_after", &self.retry_after)
            .finish()
    }
}

impl std::error::Error for McpRateLimitedError {}

/// Connect-phase rate-limit state for one MCP server task.
///
/// Holds the last HTTP rejection the recorder saw and the 429 latched as the
/// cause of the last failed connect. Every `Retry-After` wait reads the latch,
/// never the live rejection, which also records 429s a live session's tool
/// calls get.
#[derive(Clone, Default, PartialEq)]
pub struct ConnectRateLimit {
    server_name: String,
    rejection: HttpRejection,
    latched: Option<HttpRejection>,
    in_connect_attempt: bool,
}

impl std::fmt::Debug for ConnectRateLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConnectRateLimit")
            .field("server_name", &self.server_name)
            .field("rejection", &self.rejection)
            .field("latched", &self.latched)
            .field("in_connect_attempt", &self.in_connect_attempt)
            .finish()
    }
}

impl ConnectRateLimit {
    /// State for one server task.
    #[must_use]
    pub fn new(server_name: impl Into<String>) -> Self {
        Self {
            server_name: server_name.into(),
            ..Self::default()
        }
    }

    /// Records one HTTP response with the recorder's rules.
    pub fn record(&mut self, response: RecordedResponse<'_>) {
        self.rejection.record(response);
    }

    /// Marks the connect phase entered, so 429s latch as connect failures.
    pub fn enter_connect_attempt(&mut self) {
        self.in_connect_attempt = true;
    }

    /// Marks the connect phase left, so live tool-call 429s no longer latch.
    pub fn exit_connect_attempt(&mut self) {
        self.in_connect_attempt = false;
    }

    /// Clears the recorder after the handshake succeeded: what a request
    /// before it was refused with caused nothing after it, and an earlier
    /// attempt's 429 has cleared (a new 429 is recorded and latched again).
    pub fn note_handshake_succeeded(&mut self) {
        self.rejection = HttpRejection::default();
        self.latched = None;
    }

    /// Clears the recorder and the latch after discovery succeeded: the connect
    /// phase is over.
    pub fn note_discovery_succeeded(&mut self) {
        self.rejection = HttpRejection::default();
        self.latched = None;
    }

    /// Clears the latch when a connect attempt failed for another reason: no
    /// `Retry-After` is honoured for a failure the 429 did not cause.
    pub fn note_attempt_failed_without_rate_limit(&mut self) {
        self.latched = None;
    }

    /// Whether the last recorded rejection was a 429.
    #[must_use]
    pub const fn rate_limited(&self) -> bool {
        self.rejection.status == 429
    }

    /// Seconds left on the latched 429's `Retry-After`; `None` when no connect
    /// was rate limited with a wait. The recorder already capped the deadline.
    #[must_use]
    pub fn rate_limit_wait(&self, now_secs: f64) -> Option<Duration> {
        let rejection = self.latched.as_ref()?;
        let retry_at = rejection.retry_at?;
        Some(seconds_from(now_secs, retry_at))
    }

    /// The connect error for a 429 that failed this attempt's connect phase
    /// (handshake through `tools/list`, first connect and every reconnect
    /// alike), latching it for the reconnect waits. `None` outside a connect
    /// attempt or when the last rejection was not a 429.
    pub fn rate_limit_failure(&mut self, now_secs: f64) -> Option<McpRateLimitedError> {
        if !self.in_connect_attempt || !self.rate_limited() {
            return None;
        }
        self.latched = Some(self.rejection.clone());
        self.rate_limit_error(now_secs)
    }

    /// The rate-limit error for the last failed connect, with what is left of
    /// its wait. While a connect is still running (a timeout cut it short
    /// before it could fail), the 429 that connect phase got is read live.
    #[must_use]
    pub fn rate_limit_error(&self, now_secs: f64) -> Option<McpRateLimitedError> {
        let live = self.latched.is_none() && self.in_connect_attempt && self.rate_limited();
        let rejection = if live {
            &self.rejection
        } else {
            self.latched.as_ref()?
        };
        let wait = rejection
            .retry_at
            .map(|retry_at| seconds_from(now_secs, retry_at));
        Some(McpRateLimitedError::new(&self.server_name, rejection, wait))
    }

    /// Drops the latched 429 when the configured endpoint changed: its wait
    /// belonged to the old endpoint. `true` when the latch was dropped.
    #[must_use]
    pub fn drop_rate_limit_if_endpoint_changed(&mut self, configured_url: Option<&str>) -> bool {
        let Some(configured_url) = configured_url else {
            return false;
        };
        let changed = self
            .latched
            .as_ref()
            .is_some_and(|latched| latched.url != configured_url);
        if changed {
            self.latched = None;
        }
        changed
    }

    /// The endpoint URL the latched 429 came from, when one is latched.
    #[must_use]
    pub fn latched_endpoint(&self) -> Option<&str> {
        self.latched
            .as_ref()
            .map(|rejection| rejection.url.as_str())
    }
}

fn seconds_from(now_secs: f64, retry_at: f64) -> Duration {
    Duration::try_from_secs_f64((retry_at - now_secs).max(0.0)).unwrap_or(Duration::ZERO)
}

/// What a backoff sleep should do before the next connect attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackoffDecision {
    /// Wait out what is left of the latched `Retry-After` first; the server
    /// asked every client to hold off.
    WaitOutRateLimit,
    /// Sleep the given backoff, interruptible by a reconnect signal.
    Sleep(Duration),
}

/// Decides one backoff sleep.
///
/// A `Retry-After` longer than the computed backoff takes precedence: the sleep
/// waits the rate limit out and the caller doubles its backoff instead of
/// retrying into the throttle.
#[must_use]
pub fn backoff_sleep_decision(
    rate_limit_wait: Option<Duration>,
    backoff: Duration,
) -> BackoffDecision {
    match rate_limit_wait {
        Some(wait) if wait > backoff => BackoffDecision::WaitOutRateLimit,
        _ => BackoffDecision::Sleep(backoff),
    }
}

/// Whether a reconnect signal that ended a backoff must still wait out the
/// `Retry-After`: a signal ends the backoff early, never a shorter Retry-After.
#[must_use]
pub fn reconnect_signal_still_waits(rate_limit_wait: Option<Duration>) -> bool {
    rate_limit_wait.is_some_and(|wait| wait > Duration::ZERO)
}

/// Whether a rate-limited connect parks instead of retrying.
///
/// `wait` is what is left of the `Retry-After`, `connect_timeout` the caller's
/// budget, and `elapsed` the time already spent since the connect budget
/// started (before the HTTP preflight). An expired `Retry-After` (zero or a
/// past date) never takes the parking branch.
#[must_use]
pub fn parks_past_connect_timeout(
    wait: Option<Duration>,
    connect_timeout: Duration,
    elapsed: Duration,
) -> bool {
    let Some(wait) = wait else {
        return false;
    };
    if wait.is_zero() {
        return false;
    }
    let remaining = connect_timeout.saturating_sub(elapsed);
    wait > remaining
}

/// The timeout a parked revival waits for.
///
/// A park for [`RATE_LIMITED_PARK_REASON`] wakes when the latched `Retry-After`
/// ends: the wake is the server's schedule, not a failed probe. An expired or
/// absent wait (the remainder clamps to zero once the deadline passes) keeps
/// the normal parked self-probe interval instead of waking immediately, and
/// every other park keeps it too.
#[must_use]
pub fn park_probe_timeout(
    revival_reason: &str,
    rate_limit_wait: Option<Duration>,
    normal_interval: Duration,
) -> Duration {
    if revival_reason == RATE_LIMITED_PARK_REASON {
        return match rate_limit_wait {
            Some(wait) if !wait.is_zero() => wait,
            _ => normal_interval,
        };
    }
    normal_interval
}

/// Whether a scheduled rate-limit wake counts as a failed self-probe.
///
/// The wake is the server's schedule, so it does not grow the self-probe
/// backoff; only ordinary probe timeouts do. A wait that already expired (zero)
/// or none scheduled revives on the ordinary probe interval, so that wake
/// counts normally.
#[must_use]
pub fn scheduled_wake_counts_as_probe(
    revival_reason: &str,
    scheduled_wait: Option<Duration>,
    outcome_self_probe: bool,
) -> bool {
    let scheduled = revival_reason == RATE_LIMITED_PARK_REASON
        && scheduled_wait.is_some_and(|wait| !wait.is_zero());
    !(scheduled && outcome_self_probe)
}

/// Whether a 429 may fall back from `server/discover` to a legacy initialize.
///
/// A 429 is a throttle, not a protocol rejection: no fallback runs.
#[must_use]
pub fn discover_fallback_allowed(rejection_status: Option<u16>) -> bool {
    rejection_status != Some(429)
}

/// Whether a throttled SSE leg keeps the Streamable-HTTP-refused latch.
///
/// A throttled SSE leg still proved Streamable HTTP is refused, so the retry
/// after the wait goes straight to SSE instead of sending the rate-limited host
/// another doomed POST. Any other SSE-leg rejection clears the latch.
#[must_use]
pub fn sse_fallback_kept(rejection: Option<&McpRateLimitedError>) -> bool {
    rejection.is_some()
}

/// Connect-failure cooldowns, keyed by server name, extended by a 429's
/// `Retry-After` and scoped to the endpoint that asked for it.
///
/// A rate-limited server's `retry_after` extends the geometric backoff so no
/// discovery pass or lazy connect asks again before then. That extension
/// remembers the endpoint that asked for it: it does not hold a different one.
/// Ordinary failure cooldowns are unchanged and hold whatever endpoint the
/// configuration names now.
#[derive(Clone, Default)]
pub struct ConnectRetryCooldowns {
    failures: BTreeMap<String, u32>,
    deadlines: BTreeMap<String, f64>,
    identities: BTreeMap<String, String>,
}

impl std::fmt::Debug for ConnectRetryCooldowns {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConnectRetryCooldowns")
            .field("failures", &self.failures)
            .field("deadlines", &self.deadlines.len())
            .field("identities", &self.identities.len())
            .finish()
    }
}

impl ConnectRetryCooldowns {
    /// Stamps a geometric, capped retry cooldown after a failed connect.
    ///
    /// A rate-limited server's `retry_after` extends the cooldown (capped at
    /// [`PARKED_RETRY_INTERVAL`], the recorder's one cap) and records the
    /// endpoint identity when `endpoint` is given.
    pub fn record_failure(
        &mut self,
        server_name: &str,
        retry_after: Option<Duration>,
        endpoint: Option<&str>,
    ) {
        let attempts = self.failures.entry(server_name.to_owned()).or_default();
        *attempts = attempts.saturating_add(1);
        let backoff = CONNECT_RETRY_BASE_BACKOFF
            .saturating_mul(2_u32.saturating_pow(attempts.saturating_sub(1)))
            .min(CONNECT_RETRY_MAX_BACKOFF);
        let capped = retry_after
            .unwrap_or(Duration::ZERO)
            .min(PARKED_RETRY_INTERVAL);
        let now = monotonic_now_secs();
        let wait = backoff.max(capped);
        self.deadlines
            .insert(server_name.to_owned(), now + wait.as_secs_f64());
        if capped > Duration::ZERO
            && let Some(endpoint) = endpoint
        {
            self.identities
                .insert(server_name.to_owned(), endpoint.to_owned());
            return;
        }
        self.identities.remove(server_name);
    }

    /// Clears a server's cooldown (a successful connect or an explicit retry).
    pub fn clear(&mut self, server_name: &str) {
        self.failures.remove(server_name);
        self.deadlines.remove(server_name);
        self.identities.remove(server_name);
    }

    /// Whether `server_name` is still within its retry cooldown for `endpoint`.
    ///
    /// A `Retry-After` cooldown does not hold `endpoint` when it names a
    /// different endpoint than the one that was rate limited; `None` reads as
    /// "no endpoint known", which every recorded cooldown holds.
    #[must_use]
    pub fn is_active(&self, server_name: &str, endpoint: Option<&str>) -> bool {
        let Some(deadline) = self.deadlines.get(server_name) else {
            return false;
        };
        if monotonic_now_secs() >= *deadline {
            return false;
        }
        match (self.identities.get(server_name), endpoint) {
            (None, _) | (_, None) => true,
            (Some(recorded), Some(endpoint)) => recorded == endpoint,
        }
    }

    /// The endpoint a `Retry-After`-extended cooldown belongs to, when recorded.
    #[must_use]
    pub fn identity_of(&self, server_name: &str) -> Option<&str> {
        self.identities.get(server_name).map(String::as_str)
    }
}

/// Wall-independent monotonic seconds for cooldown arithmetic.
///
/// Backed by a process-wide [`std::time::Instant`] epoch, so the value is
/// truly monotonic and never jumps on NTP or wall-clock shifts (matching
/// upstream `time.monotonic()`). The production caller stamps its own clock;
/// tests inject deadlines directly, so this reads the process clock once per
/// call.
#[must_use]
pub fn monotonic_now_secs() -> f64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let epoch = EPOCH.get_or_init(std::time::Instant::now);
    std::time::Instant::now()
        .duration_since(*epoch)
        .as_secs_f64()
}

// ===== Missing permission reporting =========================================

/// How a tool call's HTTP transport authenticates to its server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpAuthShape {
    /// OAuth sign-in: a 403 challenge can be answered by granting more access.
    Oauth,
    /// An API key in `headers`: there is no sign-in to widen.
    ApiKey,
}

/// What a finished tool call can report about its own `tools/call` requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallRejection {
    /// The request ended on a 403 `insufficient_scope` challenge naming scopes.
    InsufficientScope(String),
    /// The request ended on a 403 `insufficient_scope` challenge naming none.
    InsufficientScopeUnnamed,
    /// Any other recorded rejection.
    Other,
}

/// The scopes a 403 `insufficient_scope` challenge asks for.
///
/// `Some("")` when the challenge names none, `None` for any other response.
/// The challenge is a `WWW-Authenticate: Bearer ...` header whose `error` field
/// is `insufficient_scope` and whose `scope` field lists the missing access.
#[must_use]
pub fn insufficient_scope(status: u16, www_authenticate: Option<&str>) -> Option<String> {
    if status != 403 {
        return None;
    }
    let fields = parse_bearer_challenge(www_authenticate?)?;
    if fields.get("error")?.ne("insufficient_scope") {
        return None;
    }
    Some(fields.get("scope").cloned().unwrap_or_default())
}

/// Parses a `Bearer` challenge's comma-separated fields.
///
/// The scheme is matched case-insensitively, as HTTP auth schemes are.
fn parse_bearer_challenge(header: &str) -> Option<BTreeMap<String, String>> {
    let header = header.trim();
    let (scheme, rest) = header.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let mut fields = BTreeMap::new();
    for pair in split_challenge_fields(rest) {
        let (key, value) = pair.split_once('=')?;
        let key = key.trim();
        if key.is_empty() {
            return None;
        }
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .unwrap_or(value);
        fields.insert(key.to_ascii_lowercase(), unescape_challenge_value(value));
    }
    Some(fields)
}

/// Splits a challenge body on commas that are not inside quoted strings.
fn split_challenge_fields(rest: &str) -> Vec<&str> {
    let mut fields = Vec::new();
    let mut quoted = false;
    let mut escaped = false;
    let mut start = 0;
    for (index, character) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            ',' if !quoted => {
                fields.push(&rest[start..index]);
                start = index + 1;
            }
            _ => {}
        }
    }
    fields.push(&rest[start..]);
    fields
}

fn unescape_challenge_value(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut characters = value.chars();
    while let Some(character) = characters.next() {
        if character == '\\' {
            match characters.next() {
                Some(next) => out.push(next),
                None => out.push('\\'),
            }
        } else {
            out.push(character);
        }
    }
    out
}

/// Whether a scope name is plain enough to embed in a shell command.
///
/// The server wrote these names and the user is asked to run them, so only
/// plain ones reach a command: ASCII word characters plus `.:/+*@ -`, at most
/// `MAX_PLAIN_SCOPE_CHARS` of them.
#[must_use]
pub fn is_plain_scope(value: &str) -> bool {
    let characters = value.chars().count();
    (1..=MAX_PLAIN_SCOPE_CHARS).contains(&characters) && value.chars().all(|character| {
        matches!(
            character,
            'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '.' | ':' | '/' | '+' | '*' | '@' | ' ' | '-'
        )
    })
}

/// Whether a server name is plain enough to embed in a CLI command.
#[must_use]
pub fn is_plain_server_name(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|character| matches!(character, 'A'..='Z' | 'a'..='z' | '0'..='9' | '_' | '-'))
}

/// The error for a call an OAuth server refused with 403
/// `insufficient_scope`.
///
/// The sign-in is valid; only this call needs access the user has not given.
/// No breaker strike is recorded: the server and the sign-in work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingScopeRefusal {
    message: String,
    server: String,
}

impl MissingScopeRefusal {
    /// The user-facing error text.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The server the call belongs to.
    #[must_use]
    pub fn server(&self) -> &str {
        &self.server
    }
}

/// What a failed tool call should report about a missing scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MissingScopeOutcome {
    /// The scope refusal goes back to the call with the granting commands.
    Refused(MissingScopeRefusal),
    /// The call timed out while waiting for approval; the outcome is unknown
    /// because an open request is sent again once approval arrives.
    ApprovalPending {
        /// The user-facing message to show.
        message: String,
        /// The server the call belongs to.
        server: String,
    },
}

/// How the call ended, as far as scope reporting is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallFailure {
    /// The tool timeout expired while the call waited for approval.
    Timeout,
    /// The session ended because an approval was started but not finished.
    SessionExpired,
    /// Any other transport or protocol failure.
    Other,
}

/// Decides the missing-scope outcome of a failed tool call.
///
/// `rejections` are the call's own recorded `tools/call` rejections,
/// `auth_shape` the transport's credential shape, and `failure` how the call
/// ended. An API-key transport gets its access elsewhere and reports nothing.
#[must_use]
pub fn missing_scope_outcome(
    rejections: &[ToolCallRejection],
    auth_shape: HttpAuthShape,
    failure: CallFailure,
    server_name: &str,
    known_scopes: &str,
    profile_selector: &str,
) -> Option<MissingScopeOutcome> {
    if auth_shape != HttpAuthShape::Oauth {
        return None;
    }
    let missing = rejections.iter().find_map(|rejection| match rejection {
        ToolCallRejection::InsufficientScope(scopes) => Some(scopes.clone()),
        ToolCallRejection::InsufficientScopeUnnamed => Some(String::new()),
        ToolCallRejection::Other => None,
    })?;
    if failure == CallFailure::Timeout {
        // Still waiting for approval, and an open request is sent again once it
        // comes: the outcome is unknown, never "did NOT run".
        return Some(MissingScopeOutcome::ApprovalPending {
            message: approval_pending_message(server_name),
            server: server_name.to_owned(),
        });
    }
    Some(MissingScopeOutcome::Refused(MissingScopeRefusal {
        message: missing_scope_message(server_name, &missing, known_scopes, profile_selector),
        server: server_name.to_owned(),
    }))
}

/// The approval-timeout message: the outcome is UNKNOWN.
#[must_use]
pub fn approval_pending_message(server_name: &str) -> String {
    format!(
        "The call to MCP server '{server_name}' timed out while it waited for the user to allow \
more access in the browser. The outcome is UNKNOWN: if they approve now, the call may still run. \
Do NOT call it again before checking whether it took effect."
    )
}

/// What to tell the model about a refused call.
///
/// A plain re-login asks for the same scopes again, so the fix first sets
/// `oauth.scope` to the *known* scopes (configured, then granted) plus the
/// *missing* ones. A challenge that names no usable scope gets no commands,
/// because there is nothing to set: the server's documentation or its admin has
/// to name the permission.
#[must_use]
pub fn missing_scope_message(
    server_name: &str,
    missing: &str,
    known: &str,
    profile_selector: &str,
) -> String {
    if !is_plain_scope(missing) {
        let why = if missing.is_empty() {
            "did not name the permission"
        } else {
            "named the permission in a form that is not safe to show"
        };
        return format!(
            "MCP server '{server_name}' refused this call because the current sign-in was not \
given the access it needs. The call did NOT run. The sign-in is still valid and other tools on \
this server keep working. Do NOT retry this tool \u{2014} tell the user that the server {why}, so \
signing in again will not help: the server's documentation or its admin has to say which \
permission this tool needs."
        );
    }
    let profile = profile_cli_selector(profile_selector);
    let first = if is_plain_scope(known) && is_plain_server_name(server_name) {
        let wanted = dedup_scopes(known, missing);
        format!(
            "run `hermes {profile}config set mcp_servers.{server_name}.oauth.scope \"{wanted}\"`"
        )
    } else {
        format!(
            "set `oauth.scope` for '{server_name}' in the Hermes home config.yaml to the scopes \
it already uses plus the missing ones"
        )
    };
    format!(
        "MCP server '{server_name}' refused this call because the current sign-in was not given \
the access it needs ({missing}). The call did NOT run. The sign-in is still valid and other \
tools on this server keep working. Do NOT retry this tool \u{2014} ask the user whether to allow \
it. If so, they first {first}, then run `hermes {profile}mcp login {server_name}`. If the server \
still refuses after that, their account does not have this access."
    )
}

/// The `hermes -p <profile> ` selector, empty for the default profile.
fn profile_cli_selector(profile: &str) -> String {
    if profile.trim().is_empty() {
        String::new()
    } else {
        format!("-p {} ", profile.trim())
    }
}

/// The configured-then-granted scopes plus the missing ones, first seen first.
fn dedup_scopes(known: &str, missing: &str) -> String {
    let mut wanted: Vec<&str> = Vec::new();
    for scope in known.split_whitespace().chain(missing.split_whitespace()) {
        if !wanted.contains(&scope) {
            wanted.push(scope);
        }
    }
    wanted.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: f64 = 1_000.0;

    fn rejection<'a>(
        status: u16,
        method: &'a str,
        retry_after: Option<&str>,
    ) -> RecordedResponse<'a> {
        RecordedResponse {
            status,
            method,
            url: "https://mcp.example.invalid/mcp",
            body: "",
            retry_after_secs: parse_retry_after(retry_after),
            now_secs: NOW,
        }
    }

    // ===== Retry-After recording ============================================

    #[test]
    fn throttled_request_keeps_its_429_over_background_get_and_delete() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        // The SDK's standalone GET stream and the teardown DELETE are answered
        // after the throttled tools/list: neither replaces its 429.
        state.record(rejection(405, "GET", None));
        state.record(rejection(405, "DELETE", None));
        let Some(failure) = state.rate_limit_failure(NOW) else {
            panic!("429 latches through background legs");
        };
        let Some(wait_duration) = failure.retry_after else {
            panic!("wait");
        };
        let wait = wait_duration.as_secs_f64();
        assert!((55.0..=60.0).contains(&wait), "{wait}");
        assert_eq!(state.rejection.status, 429);
        assert_eq!(state.rejection.method, "POST");
        // A GET refusal with no 429 before it is still recorded.
        let mut fresh = ConnectRateLimit::new("throttled");
        fresh.enter_connect_attempt();
        fresh.record(rejection(405, "GET", None));
        assert_eq!(fresh.rejection.status, 405);
        assert!(fresh.rate_limit_failure(NOW).is_none());
        // An SSE GET's own 429 still counts.
        let mut sse = ConnectRateLimit::new("throttled");
        sse.enter_connect_attempt();
        sse.record(rejection(429, "GET", Some("5")));
        assert!(sse.rate_limit_failure(NOW).is_some());
    }

    #[test]
    fn retry_after_is_capped_once_at_record_time() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("600")));
        let Some(recorded) = state.rejection.retry_at else {
            panic!("deadline recorded");
        };
        assert!((NOW + 299.0..=NOW + 300.0).contains(&recorded));
        let Some(failure) = state.rate_limit_failure(NOW) else {
            panic!("latched");
        };
        assert_eq!(failure.retry_after(), Some(Duration::from_secs(300)));
    }

    #[test]
    fn a_teardown_delete_after_a_429_keeps_the_429() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        // The session teardown's DELETE answers 204 after the throttled POST:
        // it never replaces the rejection that failed the connect.
        state.record(rejection(204, "DELETE", None));
        assert_eq!(state.rejection.status, 429);
        assert_eq!(state.rejection.method, "POST");
        let Some(failure) = state.rate_limit_failure(NOW) else {
            panic!("429 latched");
        };
        assert_eq!(failure.retry_after(), Some(Duration::from_secs(60)));
    }

    #[test]
    fn a_late_success_after_a_429_keeps_the_429() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        // A background leg answers 200 after the throttled POST: a late
        // success cannot erase the recorded 429.
        state.record(rejection(200, "GET", None));
        assert_eq!(state.rejection.status, 429);
        assert_eq!(state.rejection.method, "POST");
        assert!(state.rate_limit_failure(NOW).is_some());
        // Clearing happens only at the handshake/discovery lifecycle points.
        state.note_handshake_succeeded();
        assert_eq!(state.rejection, HttpRejection::default());
        assert!(state.rate_limit_failure(NOW).is_none());
    }

    #[test]
    fn parse_retry_after_accepts_seconds_dates_and_garbage() {
        assert_eq!(parse_retry_after(Some("3")), Some(3.0));
        assert_eq!(parse_retry_after(Some("0")), Some(0.0));
        assert_eq!(parse_retry_after(Some("-5")), Some(0.0));
        assert_eq!(parse_retry_after(Some(" 2.5 ")), Some(2.5));
        assert!(parse_retry_after(Some("nonsense")).is_none());
        assert!(parse_retry_after(None).is_none());
        assert!(parse_retry_after(Some("Wed, 21 Oct 2026 07:28:00 GMT")).is_some());
    }

    // ===== Connect-phase latching ==========================================

    #[test]
    fn connect_phase_scopes_the_rate_limit_to_the_failing_request() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "GET", Some("60")));
        // The handshake then succeeded: what a request before it was refused
        // with caused nothing after it.
        state.note_handshake_succeeded();
        assert!(state.rate_limit_failure(NOW).is_none(), "stale 429 cleared");
        state.record(rejection(429, "POST", Some("60")));
        // A connect timeout read it before the attempt could fail.
        let Some(cut_short) = state.rate_limit_error(NOW) else {
            panic!("live 429 readable");
        };
        let Some(wait_duration) = cut_short.retry_after() else {
            panic!("wait");
        };
        let wait = wait_duration.as_secs_f64();
        assert!((55.0..=60.0).contains(&wait), "{wait}");
        let Some(latched) = state.rate_limit_failure(NOW) else {
            panic!("latched");
        };
        assert!(
            latched
                .to_string()
                .starts_with("MCP server 'throttled': rate limited (HTTP 429 from POST"),
            "{latched}"
        );
        // The attempt then failed for another reason: the latch drops.
        state.note_attempt_failed_without_rate_limit();
        assert!(state.latched_endpoint().is_none());
    }

    #[test]
    fn live_session_429_does_not_latch_outside_a_connect_attempt() {
        let mut state = ConnectRateLimit::new("throttled");
        state.record(rejection(429, "POST", Some("60")));
        assert!(state.rate_limit_failure(NOW).is_none());
        assert!(state.rate_limit_error(NOW).is_none());
        // A later network drop is not a rate limit.
        state.note_attempt_failed_without_rate_limit();
        assert!(state.rate_limit_error(NOW).is_none());
    }

    #[test]
    fn a_retry_whose_handshake_succeeded_drops_the_previous_429() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        assert!(
            state
                .rate_limit_error(NOW)
                .is_some_and(|error| error.retry_after().is_some()),
            "running connect reads the live 429"
        );
        state.note_handshake_succeeded();
        // The retry's handshake succeeded: a tools/list that then hangs reports
        // the timeout, not the old rate limit.
        assert!(state.rate_limit_error(NOW).is_none());
    }

    #[test]
    fn discovery_success_ends_the_connect_phase() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        state.note_discovery_succeeded();
        state.exit_connect_attempt();
        assert!(state.rate_limit_failure(NOW).is_none());
        assert!(state.rate_limit_error(NOW).is_none());
    }

    // ===== Endpoint-scoped waits ===========================================

    #[test]
    fn rate_limit_wait_ends_when_the_endpoint_changes() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(RecordedResponse {
            status: 429,
            method: "POST",
            url: "https://old.example.invalid/mcp",
            body: "",
            retry_after_secs: Some(60.0),
            now_secs: NOW,
        });
        assert!(state.rate_limit_failure(NOW).is_some());
        // The same endpoint keeps waiting.
        assert!(
            !state.drop_rate_limit_if_endpoint_changed(Some("https://old.example.invalid/mcp"))
        );
        // A changed endpoint drops the latch when the wait starts.
        assert!(state.drop_rate_limit_if_endpoint_changed(Some("https://new.example.invalid/mcp")));
        assert!(state.rate_limit_wait(NOW).is_none());
    }

    // ===== Waits, parks, and backoff =======================================

    #[test]
    fn backoff_sleep_waits_out_a_longer_retry_after() {
        assert_eq!(
            backoff_sleep_decision(Some(Duration::from_secs(2)), Duration::from_secs(30)),
            BackoffDecision::WaitOutRateLimit
        );
        assert_eq!(
            backoff_sleep_decision(Some(Duration::from_secs(2)), Duration::from_millis(100)),
            BackoffDecision::WaitOutRateLimit
        );
        assert_eq!(
            backoff_sleep_decision(Some(Duration::from_secs(2)), Duration::from_secs(1)),
            BackoffDecision::Sleep(Duration::from_secs(1))
        );
        assert_eq!(
            backoff_sleep_decision(None, Duration::from_millis(100)),
            BackoffDecision::Sleep(Duration::from_millis(100))
        );
        // A reconnect signal ends the backoff early, never a shorter Retry-After.
        assert!(reconnect_signal_still_waits(Some(Duration::from_secs(2))));
        assert!(!reconnect_signal_still_waits(Some(Duration::ZERO)));
        assert!(!reconnect_signal_still_waits(None));
    }

    #[test]
    fn park_decision_counts_a_slow_preflight_and_ignores_expired_waits() {
        // Retry-After past the connect timeout parks for automatic recovery.
        assert!(parks_past_connect_timeout(
            Some(Duration::from_secs(600)),
            DEFAULT_CONNECT_TIMEOUT,
            Duration::from_secs(5)
        ));
        // A slow preflight eats the budget: a 2s wait no longer fits 3s - 1.5s.
        assert!(parks_past_connect_timeout(
            Some(Duration::from_secs(2)),
            Duration::from_secs(3),
            Duration::from_millis(1_500)
        ));
        // An expired Retry-After (0s or a past date) never parks.
        assert!(!parks_past_connect_timeout(
            Some(Duration::ZERO),
            DEFAULT_CONNECT_TIMEOUT,
            Duration::from_secs(5)
        ));
        assert!(!parks_past_connect_timeout(
            None,
            DEFAULT_CONNECT_TIMEOUT,
            Duration::from_secs(5)
        ));
        // A wait that fits the remaining budget retries.
        assert!(!parks_past_connect_timeout(
            Some(Duration::from_secs(2)),
            Duration::from_secs(3),
            Duration::ZERO
        ));
    }

    #[test]
    fn rate_limited_park_wakes_at_its_retry_after_without_counting_a_probe() {
        assert_eq!(
            park_probe_timeout(
                RATE_LIMITED_PARK_REASON,
                Some(Duration::from_secs(90)),
                PARKED_RETRY_INTERVAL
            ),
            Duration::from_secs(90)
        );
        // An expired (zero) or absent wait keeps the ordinary probe interval
        // instead of waking immediately.
        assert_eq!(
            park_probe_timeout(RATE_LIMITED_PARK_REASON, None, PARKED_RETRY_INTERVAL),
            PARKED_RETRY_INTERVAL
        );
        assert_eq!(
            park_probe_timeout(
                RATE_LIMITED_PARK_REASON,
                Some(Duration::ZERO),
                PARKED_RETRY_INTERVAL
            ),
            PARKED_RETRY_INTERVAL
        );
        assert_eq!(
            park_probe_timeout(
                "after initial connection failures",
                None,
                PARKED_RETRY_INTERVAL
            ),
            PARKED_RETRY_INTERVAL
        );
        // The scheduled wake is the server's schedule, not a failed probe.
        assert!(!scheduled_wake_counts_as_probe(
            RATE_LIMITED_PARK_REASON,
            Some(Duration::from_secs(90)),
            true
        ));
        // An expired or absent wait revives on the ordinary probe interval, so
        // that wake counts as a probe failure normally.
        assert!(scheduled_wake_counts_as_probe(
            RATE_LIMITED_PARK_REASON,
            Some(Duration::ZERO),
            true
        ));
        assert!(scheduled_wake_counts_as_probe(
            RATE_LIMITED_PARK_REASON,
            None,
            true
        ));
        assert!(scheduled_wake_counts_as_probe(
            "after initial connection failures",
            Some(Duration::from_secs(90)),
            true
        ));
        // A short Retry-After on any other park cannot drive a tight loop.
        assert_eq!(
            park_probe_timeout(
                "after initial connection failures",
                Some(Duration::from_secs(2)),
                PARKED_RETRY_INTERVAL
            ),
            PARKED_RETRY_INTERVAL
        );
    }

    #[test]
    fn a_429_never_switches_transports() {
        assert!(!discover_fallback_allowed(Some(429)));
        assert!(discover_fallback_allowed(Some(400)));
        assert!(discover_fallback_allowed(None));
        // A throttled SSE leg keeps the Streamable-HTTP-refused latch.
        let throttled = McpRateLimitedError::new(
            "throttled",
            &HttpRejection {
                status: 429,
                method: "GET".to_owned(),
                url: "https://mcp.example.invalid/mcp".to_owned(),
                body: String::new(),
                retry_at: Some(NOW + 60.0),
            },
            Some(Duration::from_secs(60)),
        );
        assert!(sse_fallback_kept(Some(&throttled)));
        assert!(!sse_fallback_kept(None));
    }

    // ===== Cooldowns ========================================================

    #[test]
    fn retry_after_cooldown_does_not_hold_a_changed_endpoint() {
        let mut cooldowns = ConnectRetryCooldowns::default();
        let old = "https://old.example.invalid/mcp";
        let new = "https://new.example.invalid/mcp";
        cooldowns.record_failure("throttled", Some(Duration::from_secs(300)), Some(old));
        assert!(cooldowns.is_active("throttled", Some(old)));
        assert!(!cooldowns.is_active("throttled", Some(new)));
        assert_eq!(cooldowns.identity_of("throttled"), Some(old));
        // The next failure is an ordinary one: its cooldown holds whatever
        // endpoint config names now.
        cooldowns.record_failure("throttled", None, None);
        assert!(cooldowns.is_active("throttled", Some(new)));
        assert!(cooldowns.identity_of("throttled").is_none());
        cooldowns.clear("throttled");
        assert!(!cooldowns.is_active("throttled", Some(old)));
    }

    #[test]
    fn cooldown_is_capped_at_the_parked_interval() {
        let mut cooldowns = ConnectRetryCooldowns::default();
        cooldowns.record_failure(
            "throttled",
            Some(Duration::from_hours(24)),
            Some("https://mcp.example.invalid/mcp"),
        );
        let Some(deadline) = cooldowns.deadlines.get("throttled").copied() else {
            panic!("deadline stamped");
        };
        let wait = deadline - monotonic_now_secs();
        assert!(
            (0.0..=parked_retry_interval_secs() + 1.0).contains(&wait),
            "{wait}"
        );
    }

    #[test]
    fn monotonic_clock_is_epoch_relative_and_never_goes_backwards() {
        // The epoch is set on the first call: the reading is seconds since
        // then, never wall time (which would read ~1.7e9).
        let first = monotonic_now_secs();
        assert!(first < 86_400.0, "epoch-relative, not wall time: {first}");
        let mut previous = first;
        for _ in 0..64 {
            let current = monotonic_now_secs();
            assert!(current >= previous, "{current} < {previous}");
            previous = current;
        }
    }

    // ===== Missing scope ====================================================

    #[test]
    fn insufficient_scope_reads_the_bearer_challenge() {
        let header = "Bearer error=\"insufficient_scope\", scope=\"files:write\"";
        assert_eq!(
            insufficient_scope(403, Some(header)),
            Some("files:write".to_owned())
        );
        assert_eq!(
            insufficient_scope(403, Some("Bearer error=\"insufficient_scope\"")),
            Some(String::new())
        );
        assert_eq!(
            insufficient_scope(403, Some("Bearer error=\"invalid_token\"")),
            None
        );
        assert_eq!(insufficient_scope(401, Some(header)), None);
        assert_eq!(insufficient_scope(403, None), None);
        let quoted = "Bearer error=\"insufficient_scope\", scope=\"files:read files:write\"";
        assert_eq!(
            insufficient_scope(403, Some(quoted)),
            Some("files:read files:write".to_owned())
        );
    }

    #[test]
    fn bearer_scheme_is_matched_case_insensitively() {
        for scheme in ["Bearer", "bearer", "BEARER", "BeArEr"] {
            let header = format!("{scheme} error=\"insufficient_scope\", scope=\"files:write\"");
            assert_eq!(
                insufficient_scope(403, Some(&header)),
                Some("files:write".to_owned()),
                "{header}"
            );
        }
        // Another scheme is not a Bearer challenge, joined or not.
        assert_eq!(
            insufficient_scope(403, Some("Basic error=\"insufficient_scope\"")),
            None
        );
        assert_eq!(
            insufficient_scope(403, Some("Bearererror=\"insufficient_scope\"")),
            None
        );
    }

    #[test]
    fn missing_scope_names_the_scope_and_the_granting_commands() {
        let message = missing_scope_message("files", "files:write", "files:read", "");
        assert!(
            message.contains(
                "run `hermes config set mcp_servers.files.oauth.scope \"files:read files:write\"`"
            ),
            "{message}"
        );
        assert!(message.contains("hermes mcp login files"));
        assert!(message.contains("(files:write)"));
        assert!(message.contains("The call did NOT run."));
        // The calling profile is named so the commands do not touch another one.
        let profiled = missing_scope_message("files", "files:write", "files:read", "work");
        assert!(
            profiled.contains("hermes -p work config set mcp_servers.files.oauth.scope"),
            "{profiled}"
        );
        assert!(profiled.contains("hermes -p work mcp login files"));
        // Configured scopes the server did not grant are kept, then granted,
        // then missing.
        let with_offline =
            missing_scope_message("files", "files:write", "offline_access files:read", "");
        assert!(
            with_offline.contains("\"offline_access files:read files:write\""),
            "{with_offline}"
        );
    }

    #[test]
    fn scope_names_from_the_server_never_reach_a_command() {
        let message = missing_scope_message("files", "x$(touch pwned)", "files:read", "");
        assert!(!message.contains("touch pwned"), "{message}");
        assert!(
            message.contains("named the permission in a form that is not safe to show"),
            "{message}"
        );
        // A server that names no scope gets no commands either.
        let unnamed = missing_scope_message("files", "", "files:read", "");
        assert!(unnamed.contains("did not name the permission"), "{unnamed}");
        assert!(!unnamed.contains("config set"), "{unnamed}");
        // A non-plain server name keeps the config.yaml wording.
        let odd_server = missing_scope_message("we ird", "files:write", "files:read", "");
        assert!(
            odd_server.contains("set `oauth.scope` for 'we ird'"),
            "{odd_server}"
        );
    }

    #[test]
    fn a_call_that_timed_out_waiting_for_approval_is_outcome_unknown() {
        let outcome = missing_scope_outcome(
            &[ToolCallRejection::InsufficientScope(
                "files:write".to_owned(),
            )],
            HttpAuthShape::Oauth,
            CallFailure::Timeout,
            "files",
            "files:read",
            "",
        );
        let Some(outcome) = outcome else {
            panic!("timeout reports approval pending");
        };
        match outcome {
            MissingScopeOutcome::ApprovalPending { message, server } => {
                assert!(message.contains("The outcome is UNKNOWN"), "{message}");
                assert!(message.contains("may still run"), "{message}");
                assert_eq!(server, "files");
            }
            MissingScopeOutcome::Refused(refusal) => {
                panic!("timeout must not report did NOT run: {refusal:?}")
            }
        }
    }

    #[test]
    fn a_scope_refusal_reports_the_scope_without_a_breaker_strike() {
        let outcome = missing_scope_outcome(
            &[
                ToolCallRejection::Other,
                ToolCallRejection::InsufficientScope("files:write".to_owned()),
            ],
            HttpAuthShape::Oauth,
            CallFailure::SessionExpired,
            "files",
            "files:read",
            "",
        );
        let Some(outcome) = outcome else {
            panic!("refusal reported");
        };
        match outcome {
            MissingScopeOutcome::Refused(refusal) => {
                assert!(refusal.message().contains("files:write"));
                assert_eq!(refusal.server(), "files");
            }
            MissingScopeOutcome::ApprovalPending { .. } => {
                panic!("session-expired refusal must not read as approval pending")
            }
        }
        // An API key in headers has no sign-in to widen.
        assert!(
            missing_scope_outcome(
                &[ToolCallRejection::InsufficientScope(
                    "files:write".to_owned()
                )],
                HttpAuthShape::ApiKey,
                CallFailure::Other,
                "keyed",
                "",
                "",
            )
            .is_none()
        );
        // No recorded insufficient_scope rejection: nothing to report.
        assert!(
            missing_scope_outcome(
                &[ToolCallRejection::Other],
                HttpAuthShape::Oauth,
                CallFailure::Other,
                "files",
                "",
                "",
            )
            .is_none()
        );
    }

    #[test]
    fn plain_scope_and_server_name_checks() {
        assert!(is_plain_scope("files:write"));
        assert!(is_plain_scope("a b.c/d+e*f@g_h-i"));
        assert!(!is_plain_scope(""));
        assert!(!is_plain_scope("x$(touch pwned)"));
        assert!(!is_plain_scope("scope\u{00e9}"));
        assert!(!is_plain_scope(&"x".repeat(MAX_PLAIN_SCOPE_CHARS + 1)));
        assert!(is_plain_server_name("files"));
        assert!(is_plain_server_name("a-b_c"));
        assert!(!is_plain_server_name(""));
        assert!(!is_plain_server_name("we ird"));
        assert!(!is_plain_server_name("../etc"));
    }

    #[test]
    fn rate_limited_error_text_and_debug_stay_redacted() {
        let rejection = HttpRejection {
            status: 429,
            method: "POST".to_owned(),
            url: "https://mcp.example.invalid/mcp".to_owned(),
            body: "throttled".to_owned(),
            retry_at: Some(NOW + 60.0),
        };
        let error =
            McpRateLimitedError::new("throttled", &rejection, Some(Duration::from_secs(60)));
        assert_eq!(
            error.to_string(),
            "MCP server 'throttled': rate limited (HTTP 429 from POST \
https://mcp.example.invalid/mcp: throttled); retrying in 60s as its Retry-After asks"
        );
        // A wait below the naming threshold reads as "no wait named".
        let brief =
            McpRateLimitedError::new("throttled", &rejection, Some(Duration::from_millis(100)));
        assert!(!brief.to_string().contains("retrying in"), "{}", brief);
        assert!(brief.retry_after().is_some());
        // Debug never carries the URL or body.
        let debug = format!("{error:?}");
        assert!(!debug.contains("mcp.example.invalid"), "{debug}");
        let rejection_debug = format!("{rejection:?}");
        assert!(
            !rejection_debug.contains("mcp.example.invalid"),
            "{rejection_debug}"
        );
    }

    #[test]
    fn connect_rate_limit_debug_stays_redacted() {
        let mut state = ConnectRateLimit::new("throttled");
        state.enter_connect_attempt();
        state.record(rejection(429, "POST", Some("60")));
        let debug = format!("{state:?}");
        assert!(!debug.contains("mcp.example.invalid"), "{debug}");
        let cooldowns = ConnectRetryCooldowns::default();
        assert!(!format!("{cooldowns:?}").contains("https://"));
    }

    #[test]
    fn recorded_response_debug_stays_redacted() {
        let response = RecordedResponse {
            status: 429,
            method: "POST",
            url: "https://mcp.example.invalid/mcp",
            body: "throttled",
            retry_after_secs: Some(60.0),
            now_secs: NOW,
        };
        let debug = format!("{response:?}");
        assert!(debug.contains("RecordedResponse"), "{debug}");
        assert!(!debug.contains("mcp.example.invalid"), "{debug}");
        assert!(!debug.contains("throttled"), "{debug}");
        assert!(debug.contains("redacted"), "{debug}");
    }
}
