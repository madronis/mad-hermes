#![forbid(unsafe_code)]
//! Bedrock compression summary streaming and recovery parity.
//!
//! The auxiliary compression summary rides Bedrock `ConverseStream` on its own read budget, and
//! every failure on that stream recovers exactly like the same failure on blocking `Converse`:
//!
//! - The summary route passes its effective compression timeout as the client's read timeout
//!   ([`call_converse`], [`get_bedrock_runtime_client`]). A budget only the 300 s floor chose
//!   ([`TimeoutValue::Floor`], the `FloorTimeout` marker) still yields to a longer configured
//!   `providers.bedrock` model or provider timeout, while an explicit caller or task budget stays
//!   exact even when it equals the floor ([`effective_aux_timeout`]). A fallback entry standing in
//!   for a credential-less primary keeps its own timeout only when the caller passed none
//!   ([`prepare_effective_timeout`]).
//! - With a progress hook the call aggregates `ConverseStream` and reports each frame before
//!   normalizing it ([`consume_aux_stream`]): forward progress for a nonempty delta, timing for
//!   framing, host cancel and deadline checked per frame ([`bedrock_aux_progress`]), the stream
//!   closed on every exit, and a stream cut before `messageStop` or a corrupt frame surfacing as a
//!   `ConnectionError` the recovery ladder retries or sends to a fallback, dropping the partial
//!   summary.
//! - A dispatch-time refusal of the stream itself (an IAM denial, a model that cannot stream)
//!   falls back to `Converse` on the same client after one more `on_progress(false)`, so a host
//!   that stopped waiting starts no new request.
//! - The classifier reads urllib3's raw `ProtocolError` (a connection cut mid-body) as a transport
//!   error and keeps a ConverseStream fault frame's `Error.Code`, so `serviceUnavailableException`
//!   is overloaded and `internalServerException`/`modelStreamErrorException` are server errors
//!   ([`classify_api_error`]). `ReadTimeoutError` and `SSLError`, which a stream read meets
//!   unwrapped, count as stale connections and evict the cached client
//!   ([`is_stale_connection_error`]).
//! - The ladder drivers stop every recovery step at the host deadline: no same-provider retry, no
//!   retry after backoff, no parameter or credential rung, no further fallback entry, and the
//!   fallback walk stops before resolving the next entry ([`drive_ladder`], `RecoveryLadder`).
//!   The last failure (else a timeout) surfaces and the ladder is closed.
//!
//! The upstream suite drives real `call_llm` / `async_call_llm` / `call_converse` over real boto3
//! clients through botocore's `before-call` hook, so no request leaves the machine and no Hermes
//! code is replaced. This surface models that harness in process: [`Harness`] holds the config,
//! credentials and client caches, [`Wire`] records every call and answers from a responder,
//! [`FakeStream`] is the `EventStream` double, and the async route runs each request on a worker
//! thread under [`bind_aux_worker_hooks`]. The tests cover every upstream scenario, with the
//! Hypothesis strategies expanded into deterministic case grids.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Recover a poisoned lock's guard: the data behind it stays consistent, so the call proceeds.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// `time.monotonic()`: seconds on a process-wide monotonic clock.
#[must_use]
pub fn monotonic() -> f64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64()
}

// --- Compression budget: the FloorTimeout marker -------------------------------------------------

/// The default `auxiliary.<task>.timeout` when the config sets none.
pub const DEFAULT_AUX_TIMEOUT: f64 = 30.0;

/// Bounded floor for config-derived compression timeouts only; never overrides an explicit
/// per-call timeout. Compression summarises large conversation histories and a reasoning summary
/// model can outlast the default 120 s task timeout, so a floor keeps the summary alive while a
/// higher config value or an explicit per-call timeout is kept.
pub const COMPRESSION_TIMEOUT_FLOOR_SECONDS: f64 = 300.0;

/// A timeout value as the adapters receive it: exact, or marked as chosen only by the floor.
///
/// [`TimeoutValue::Floor`] is the `hermes_cli.timeouts.FloorTimeout` marker: a timeout only a
/// built-in floor chose (no caller or config set it). Where a transport honors a configured
/// provider/model timeout (Bedrock's read timeout), a longer one still wins over it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TimeoutValue {
    /// An explicit caller or task timeout: exact.
    Exact(f64),
    /// A timeout only the built-in floor chose: a longer configured timeout still wins.
    Floor(f64),
}

impl TimeoutValue {
    /// The timeout in seconds.
    #[must_use]
    pub const fn seconds(self) -> f64 {
        match self {
            Self::Exact(seconds) | Self::Floor(seconds) => seconds,
        }
    }
}

/// `_get_task_timeout`: `auxiliary.<task>.timeout` from the config, else the default.
#[must_use]
pub fn get_task_timeout(harness: &Harness, task: &str) -> f64 {
    harness
        .task_config(task)
        .timeout
        .unwrap_or(DEFAULT_AUX_TIMEOUT)
}

/// `_effective_aux_timeout`: explicit `timeout` wins, else config; compression gets a floor so a
/// reasoning model summarising a large context isn't cut off (a [`TimeoutValue::Floor`]: only the
/// floor chose it).
#[must_use]
pub fn effective_aux_timeout(harness: &Harness, task: &str, timeout: Option<f64>) -> TimeoutValue {
    if let Some(timeout) = timeout {
        return TimeoutValue::Exact(timeout);
    }
    let effective = get_task_timeout(harness, task);
    if task == "compression" && effective < COMPRESSION_TIMEOUT_FLOOR_SECONDS {
        TimeoutValue::Floor(COMPRESSION_TIMEOUT_FLOOR_SECONDS)
    } else {
        TimeoutValue::Exact(effective)
    }
}

/// The provider request timeout in seconds, if any: the per-model
/// `providers.<id>.models.<model>.timeout_seconds` wins over `providers.<id>.request_timeout_seconds`.
#[must_use]
pub fn get_provider_request_timeout(harness: &Harness, model: Option<&str>) -> Option<f64> {
    let config = harness.provider_config();
    let model_config = model
        .and_then(|model| config.model_timeouts.get(model))
        .copied();
    model_config.or(config.provider_request_timeout)
}

/// The socket read timeout of a stream whose [`get_provider_request_timeout`] is `request_timeout`.
/// The user's own is used as is; the profile's default never ends a stream before the `stale`
/// deadline does. (The local-server 180 s floor only applies to local endpoints, which this
/// surface never contacts.)
#[must_use]
pub fn get_stream_read_timeout(
    configured: Option<f64>,
    request_timeout: f64,
    stale: Option<f64>,
) -> f64 {
    if configured.is_some() {
        return request_timeout;
    }
    request_timeout.max(stale.unwrap_or_default().max(0.0))
}

// --- Wire errors: the exception taxonomy the classifier sees --------------------------------------

/// One exception a Bedrock call (or its stream) can raise, modeled after botocore, urllib3 and the
/// Python builtins the recovery path meets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    /// botocore `ClientError`: an HTTP status of 300 or more with the parsed error body.
    ClientError {
        /// HTTP status code.
        status: u16,
        /// Operation the SDK was calling (named by `str(exc)`).
        operation: String,
        /// `Error.Code` from the response body.
        code: String,
        /// `Error.Message` from the response body.
        message: String,
    },
    /// botocore `EventStreamError`: a `ConverseStream` fault frame (no HTTP status).
    EventStream {
        /// Operation the stream belonged to.
        operation: String,
        /// `Error.Code` from the fault frame.
        code: String,
        /// `Error.Message` from the fault frame.
        message: String,
    },
    /// botocore `ConnectionError` / `HTTPClientError`: a transport failure botocore raised itself.
    BotocoreTransport {
        /// Exception class name (`ConnectionError` or `HTTPClientError`).
        name: &'static str,
        /// Exception text.
        message: String,
    },
    /// urllib3 `ProtocolError` (or its `NewConnectionError` subclass): a connection cut mid-body,
    /// which a `ConverseStream` read meets raw, not botocore-wrapped.
    Protocol {
        /// Exception class name.
        name: &'static str,
        /// Exception text (for example `Connection broken: IncompleteRead(10 bytes read)`).
        message: String,
    },
    /// urllib3 `ReadTimeoutError`: the read budget expired mid-stream.
    ReadTimeout {
        /// Runtime URL the read was waiting on.
        url: String,
        /// Exception text.
        message: String,
    },
    /// urllib3 `SSLError`: the TLS layer failed mid-transfer.
    Urllib3Ssl {
        /// Exception text.
        message: String,
    },
    /// botocore `eventstream.ParserError`: a corrupt frame (for example `ChecksumMismatch`).
    Parser {
        /// Exception text.
        message: String,
    },
    /// `agent.errors.EmptyStreamError`: the stream ended before `messageStop`.
    EmptyStream {
        /// Exception text.
        message: String,
    },
    /// Python builtin `ConnectionError`, with the chained cause (`raise ... from exc`).
    Connection {
        /// Exception text.
        message: String,
        /// The `__cause__` the wrapper chained.
        cause: Option<Box<WireError>>,
    },
    /// Python builtin `TimeoutError`.
    Timeout(String),
    /// `agent.auxiliary_client.AuxiliaryExplicitCancellation`.
    Cancellation(String),
    /// Any other Python exception.
    Runtime(String),
}

impl WireError {
    /// botocore's `ClientError` text, which names the operation (`str(exc)`).
    fn client_error(status: u16, operation: &str, parsed: &Value) -> Self {
        let error = parsed.get("Error");
        Self::ClientError {
            status,
            operation: operation.to_owned(),
            code: error
                .and_then(|error| error.get("Code"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            message: error
                .and_then(|error| error.get("Message"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        }
    }

    /// `type(exc).__name__`, as the classifier reads it.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::ClientError { .. } => "ClientError",
            Self::EventStream { .. } => "EventStreamError",
            Self::BotocoreTransport { name, .. } | Self::Protocol { name, .. } => name,
            Self::ReadTimeout { .. } => "ReadTimeoutError",
            Self::Urllib3Ssl { .. } => "SSLError",
            Self::Parser { .. } => "ParserError",
            Self::EmptyStream { .. } => "EmptyStreamError",
            Self::Connection { .. } => "ConnectionError",
            Self::Timeout(_) => "TimeoutError",
            Self::Cancellation(_) => "AuxiliaryExplicitCancellation",
            Self::Runtime(_) => "RuntimeError",
        }
    }

    /// The HTTP status the exception carries, if any.
    #[must_use]
    pub fn status(&self) -> Option<u16> {
        match self {
            Self::ClientError { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// `_body_of`: the structured error body, keeping the code for botocore shapes.
    #[must_use]
    pub fn error_body(&self) -> Option<Value> {
        match self {
            Self::ClientError { code, message, .. } | Self::EventStream { code, message, .. } => {
                Some(json!({"error": {"message": message, "code": code}}))
            }
            _ => None,
        }
    }

    /// The `__cause__` the error chained, if any.
    #[must_use]
    pub fn cause(&self) -> Option<&Self> {
        match self {
            Self::Connection { cause, .. } => cause.as_deref(),
            _ => None,
        }
    }
}

impl fmt::Display for WireError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ClientError {
                operation,
                code,
                message,
                ..
            }
            | Self::EventStream {
                operation,
                code,
                message,
                ..
            } => {
                write!(
                    formatter,
                    "An error occurred ({code}) when calling the {operation} operation: {message}"
                )
            }
            Self::Protocol { message, .. }
            | Self::ReadTimeout { message, .. }
            | Self::Urllib3Ssl { message }
            | Self::Parser { message }
            | Self::EmptyStream { message }
            | Self::BotocoreTransport { message, .. }
            | Self::Connection { message, .. }
            | Self::Timeout(message)
            | Self::Cancellation(message)
            | Self::Runtime(message) => formatter.write_str(message),
        }
    }
}

/// `_extract_error_body` along the cause chain.
fn extract_error_body(error: &WireError) -> Value {
    let mut current = error;
    loop {
        if let Some(body) = current.error_body() {
            return body;
        }
        match current.cause() {
            Some(cause) => current = cause,
            None => return json!({}),
        }
    }
}

/// Numeric HTTP status (400 to 599) from `error.code` in a structured body; string codes stay
/// symbolic.
fn status_code_from_body(body: &Value) -> Option<u16> {
    let error_obj = body.get("error");
    let candidates = [
        error_obj.and_then(|error| error.get("status_code")),
        error_obj.and_then(|error| error.get("status")),
        error_obj.and_then(|error| error.get("http_status")),
        error_obj.and_then(|error| error.get("code")),
        body.get("code"),
    ];
    candidates.into_iter().flatten().find_map(|value| {
        let status = value.as_u64()?;
        u16::try_from(status)
            .ok()
            .filter(|status| (400..600).contains(status))
    })
}

/// `_extract_status_code` along the cause chain: the exception's own status, else a body-carried
/// numeric code.
fn extract_status_code(error: &WireError) -> Option<u16> {
    let mut current = Some(error);
    while let Some(candidate) = current {
        if let Some(status) = candidate.status() {
            return Some(status);
        }
        current = candidate.cause();
    }
    status_code_from_body(&extract_error_body(error))
}

// --- Stale connections and streaming refusals ------------------------------------------------------

/// botocore plus urllib3 transport-failure exception class names ([`_stale_error_types`]).
///
/// `ReadTimeoutError` and `SSLError` are the additions of this wave: a `ConverseStream` read
/// mid-summary meets them raw, not botocore-wrapped.
const STALE_ERROR_TYPES: [&str; 7] = [
    "ConnectionError",
    "HTTPClientError",
    "ProtocolError",
    "NewConnectionError",
    "ConnectionError",
    "ReadTimeoutError",
    "SSLError",
];

/// `is_stale_connection_error`: true for botocore/urllib3 transport errors, whose half-read pool
/// must evict the cached client so the next call reconnects.
#[must_use]
pub fn is_stale_connection_error(error: &WireError) -> bool {
    // The Python builtin ConnectionError shares its name with botocore's but is a different class
    // and never stale; the wrapped interrupt carries the real cause instead.
    !matches!(error, WireError::Connection { .. }) && STALE_ERROR_TYPES.contains(&error.type_name())
}

/// `is_streaming_access_denied_error`: true when IAM denied `bedrock:InvokeModelWithResponseStream`
/// (permanent: callers fall back to `converse()`). Message-based: the SDK wraps the response but
/// keeps the action name.
#[must_use]
pub fn is_streaming_access_denied_error(error: &WireError) -> bool {
    let message = error.to_string().to_ascii_lowercase();
    if !message.contains("invokemodelwithresponsestream") {
        return false;
    }
    match error {
        WireError::ClientError { code, .. } => {
            code == "AccessDeniedException" || code == "UnauthorizedException"
        }
        _ => message.contains("not authorized") || message.contains("accessdenied"),
    }
}

/// `is_streaming_unsupported_error`: true when Bedrock refused `ConverseStream` because the model
/// or profile cannot stream that request, a `ValidationException` that `Converse` still serves.
/// Reads the service message only: `str(exc)` names the ConverseStream operation, so every
/// unrelated rejection of a stream would say "stream" too.
#[must_use]
pub fn is_streaming_unsupported_error(error: &WireError) -> bool {
    let WireError::ClientError { code, message, .. } = error else {
        return false;
    };
    if code != "ValidationException" {
        return false;
    }
    let message = message.to_ascii_lowercase();
    message.contains("stream")
        && ["unsupported", "not support", "doesn't support"]
            .iter()
            .any(|pattern| message.contains(pattern))
}

// --- Error classification ---------------------------------------------------------------------------

/// Recovery reason of one classified failure (the `FailoverReason` set this surface reaches).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailoverReason {
    /// A transport or response deadline expired.
    Timeout,
    /// The provider is temporarily overloaded.
    Overloaded,
    /// A generic server failure.
    ServerError,
    /// No more specific classification.
    Unknown,
    /// Rate limiting requires rotation or a reset wait.
    RateLimit,
    /// Upstream rate limiting behind an aggregator.
    UpstreamRateLimit,
    /// Billing exhaustion.
    Billing,
    /// Credential refusal.
    Auth,
    /// Permanent credential refusal.
    AuthPermanent,
    /// The model does not exist (or is not served) here.
    ModelNotFound,
    /// The request's own shape was rejected.
    FormatError,
    /// The content refused by a safety policy.
    ContentPolicyBlocked,
    /// A failed TLS certificate check.
    SslCertVerification,
    /// The context does not fit the model's window.
    ContextOverflow,
}

impl FailoverReason {
    /// The reason's wire name with spaces, as `fallback_label` renders it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Overloaded => "overloaded",
            Self::ServerError => "server error",
            Self::Unknown => "unknown",
            Self::RateLimit | Self::UpstreamRateLimit => "rate limit",
            Self::Billing => "billing",
            Self::Auth | Self::AuthPermanent => "auth",
            Self::ModelNotFound => "model not found",
            Self::FormatError => "format error",
            Self::ContentPolicyBlocked => "content policy blocked",
            Self::SslCertVerification => "ssl cert verification",
            Self::ContextOverflow => "context overflow",
        }
    }
}

/// The `transport` fact only the auxiliary client reads: a full-budget timeout on the critical
/// path skips the same-provider retry, while a connection cut retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    /// The budget expired (a `TimeoutError`, or a type or message naming a timeout).
    Timeout,
    /// The connection was cut mid-request.
    Connection,
}

/// Structured classification of one failed request, with the recovery hints the ladder reads.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // mirrors the upstream ClassifiedError hint surface
pub struct Verdict {
    /// The recovery reason.
    pub reason: FailoverReason,
    /// Whether the identical request may be replayed.
    pub retryable: bool,
    /// Whether another provider may be attempted.
    pub should_fallback: bool,
    /// Whether the credential pool should rotate.
    pub should_rotate_credential: bool,
    /// Whether the context should be compressed.
    pub should_compress: bool,
    /// The transport fact, when the failure is one.
    pub transport: Option<TransportKind>,
    /// Whether the task was explicitly cancelled.
    pub interrupted: bool,
    /// HTTP status the failure carried, if any.
    pub status_code: Option<u16>,
    /// The failure's message.
    pub message: String,
}

impl Verdict {
    fn simple(reason: FailoverReason) -> Self {
        Self {
            reason,
            retryable: true,
            should_fallback: false,
            should_rotate_credential: false,
            should_compress: false,
            transport: None,
            interrupted: false,
            status_code: None,
            message: String::new(),
        }
    }

    fn abort_fallback(reason: FailoverReason) -> Self {
        let mut verdict = Self::simple(reason);
        verdict.retryable = false;
        verdict.should_fallback = true;
        verdict
    }

    fn rotate_fallback(reason: FailoverReason) -> Self {
        let mut verdict = Self::simple(reason);
        verdict.should_rotate_credential = true;
        verdict.should_fallback = true;
        verdict
    }
}

/// A failed request with its verdict and whether a parameter rung's detector names the rejected
/// field.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    /// The error the request failed with.
    pub error: WireError,
    /// The classification of the error.
    pub verdict: Verdict,
    /// Whether a parameter rung's detector names the rejected field.
    pub rejects_parameter: bool,
}

const TIMEOUT_MESSAGE_PATTERNS: [&str; 6] = [
    "timed out",
    "turn timed out",
    "request timed out",
    "deadline exceeded",
    "operation timed out",
    "upstream timed out",
];

const CONNECTION_MESSAGE_PATTERNS: [&str; 14] = [
    "connection refused",
    "econnrefused",
    "no route to host",
    "network is unreachable",
    "network unreachable",
    "name or service not known",
    "temporary failure in name resolution",
    "nodename nor servname provided",
    "getaddrinfo failed",
    "getaddrinfo enotfound",
    "eai_again",
    "fetch failed",
    "failed to fetch",
    "upstream connect error",
];

const SERVER_DISCONNECT_PATTERNS: [&str; 7] = [
    "server disconnected",
    "peer closed connection",
    "connection reset by peer",
    "connection was closed",
    "network connection lost",
    "unexpected eof",
    "incomplete chunked read",
];

const PREMATURE_CLOSE_PATTERNS: [&str; 4] = [
    "connection reset",
    "response ended prematurely",
    "remoteprotocolerror",
    "localprotocolerror",
];

const SSL_CERT_VERIFY_PATTERNS: [&str; 6] = [
    "certificate verify failed",
    "certificate_verify_failed",
    "unable to get local issuer certificate",
    "self-signed certificate",
    "self signed certificate",
    "hostname mismatch, certificate is not valid",
];

const SSL_TRANSIENT_PATTERNS: [&str; 9] = [
    "bad record mac",
    "ssl alert",
    "tls alert",
    "ssl handshake failure",
    "tlsv1 alert",
    "sslv3 alert",
    "bad_record_mac",
    "ssl_alert",
    "tls_alert",
];

/// Transport-failure exception class names, plus class-name markers of a status-less SDK transport
/// error. `ProtocolError` is the addition of this wave: urllib3's connection cut mid-body.
const TRANSPORT_ERROR_TYPES: [&str; 20] = [
    "ReadTimeout",
    "ConnectTimeout",
    "PoolTimeout",
    "ConnectError",
    "RemoteProtocolError",
    "ConnectionError",
    "ConnectionResetError",
    "ConnectionAbortedError",
    "BrokenPipeError",
    "TimeoutError",
    "ReadError",
    "ServerDisconnectedError",
    "ProtocolError",
    "SSLError",
    "SSLZeroReturnError",
    "SSLWantReadError",
    "SSLWantWriteError",
    "SSLEOFError",
    "SSLSyscallError",
    "APIConnectionError",
];

const TRANSPORT_TYPE_MARKERS: [&str; 4] = ["Connection", "Timeout", "DNS", "SSL"];

/// Structured error code verdicts; a botocore `EventStreamError` (a ConverseStream fault frame) has
/// no HTTP status, so only its code tells a blip (`throttlingException` already reads as a rate
/// limit by its text).
fn error_code_verdict(code: &str) -> Option<Verdict> {
    Some(match code {
        "resource_exhausted" | "throttled" | "rate_limit_exceeded" => {
            Verdict::rotate_fallback(FailoverReason::RateLimit)
        }
        "serviceunavailableexception" => Verdict::simple(FailoverReason::Overloaded),
        "internalserverexception" | "modelstreamerrorexception" => {
            Verdict::simple(FailoverReason::ServerError)
        }
        "insufficient_user_tokens" | "billing_hard_limit_reached" | "cost_limit_exceeded" => {
            Verdict::rotate_fallback(FailoverReason::Billing)
        }
        "model_not_found" | "model_not_available" | "invalid_model" => {
            Verdict::abort_fallback(FailoverReason::ModelNotFound)
        }
        "max_tokens_exceeded" => {
            let mut verdict = Verdict::simple(FailoverReason::ContextOverflow);
            verdict.should_compress = true;
            verdict
        }
        _ => return None,
    })
}

/// Provider-native status codes that arrive as a bare structured body, scoped per provider.
fn provider_code_verdict(family: &str, code: &str) -> Option<Verdict> {
    Some(match (family, code) {
        ("gemini", "unavailable") => Verdict::simple(FailoverReason::Overloaded),
        ("gemini", "deadline_exceeded") => Verdict::simple(FailoverReason::Timeout),
        ("openai", "server_error") | ("gemini", "internal") | ("anthropic", "api_error") => {
            Verdict::simple(FailoverReason::ServerError)
        }
        ("anthropic", "rate_limit_error") => Verdict::rotate_fallback(FailoverReason::RateLimit),
        _ => return None,
    })
}

fn provider_code_family(provider: &str) -> &str {
    match provider {
        "openai-codex" => "openai",
        "google" | "google-gemini" | "google-ai-studio" | "vertex" | "google-vertex" => "gemini",
        other => other,
    }
}

const BILLING_ERROR_CODES: [&str; 4] = [
    "insufficient_user_tokens",
    "billing_hard_limit_reached",
    "cost_limit_exceeded",
    "monthly_cap",
];

/// `_code_from_payload`: the code from `payload.error` or a top-level key; "400" is not a code.
fn code_from_payload(payload: &Value, peek_message: bool) -> String {
    let Some(object) = payload.as_object() else {
        return String::new();
    };
    if let Some(error) = object.get("error").and_then(Value::as_object) {
        let mut code = error
            .get("code")
            .or_else(|| error.get("type"))
            .cloned()
            .unwrap_or_default();
        if !code.is_string() {
            code = error.get("status").cloned().unwrap_or(code);
        }
        if let Some(text) = code.as_str() {
            let trimmed = text.trim();
            if !trimmed.is_empty() && trimmed != "400" {
                return trimmed.to_owned();
            }
        }
        if peek_message
            && let Some(message) = error.get("message").and_then(Value::as_str)
            && message.trim_start().starts_with('{')
            && let Ok(nested) = serde_json::from_str::<Value>(message.trim())
        {
            let nested_code = code_from_payload(&nested, false);
            if !nested_code.is_empty() {
                return nested_code;
            }
        }
    }
    for key in ["code", "error_code", "errorCode"] {
        let Some(value) = object.get(key) else {
            continue;
        };
        if let Some(text) = value.as_str() {
            let trimmed = text.trim();
            if !trimmed.is_empty() && trimmed != "400" {
                return trimmed.to_owned();
            }
        } else if let Some(number) = value.as_i64() {
            let text = number.to_string();
            if text != "400" {
                return text;
            }
        }
    }
    String::new()
}

/// `_extract_error_code`: the body's error code.
fn extract_error_code(body: &Value) -> String {
    code_from_payload(body, true)
}

/// `_build_error_msg`: lowercased `str(error)` plus the body message when it adds anything.
fn build_error_msg(error: &WireError, body: &Value) -> String {
    let raw = error.to_string().to_ascii_lowercase();
    let body_message = body
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !body_message.is_empty() && !raw.contains(&body_message) {
        format!("{raw} {body_message}")
    } else {
        raw
    }
}

/// `_by_status`: HTTP status with message-aware refinement (unlisted 4xx and 5xx are generic).
fn by_status(status: Option<u16>) -> Option<Verdict> {
    let status = status?;
    Some(match status {
        429 => Verdict::rotate_fallback(FailoverReason::RateLimit),
        401 | 403 => Verdict::rotate_fallback(FailoverReason::Auth),
        402 => Verdict::rotate_fallback(FailoverReason::Billing),
        400..=499 => Verdict::abort_fallback(FailoverReason::FormatError),
        500..=599 => Verdict::simple(FailoverReason::ServerError),
        _ => return None,
    })
}

/// `_by_error_code`: structured error codes from the response body. An unwrapped stream error's
/// bare type counts on the last resort only when it names billing.
fn by_error_code(body: &Value, provider: &str, last_resort: bool) -> Option<Verdict> {
    let mut code = extract_error_code(body).to_ascii_lowercase();
    if code.is_empty() {
        let bare_type = if body.get("error").is_some() {
            String::new()
        } else {
            body.get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
        };
        if last_resort || BILLING_ERROR_CODES.contains(&bare_type.as_str()) {
            code = bare_type;
        }
    }
    if code.is_empty() {
        return None;
    }
    error_code_verdict(&code)
        .or_else(|| provider_code_verdict(provider_code_family(provider), &code))
}

/// `_by_message`: the message tails these routes can reach (the full table lives upstream).
fn by_message(message: &str) -> Option<Verdict> {
    if TIMEOUT_MESSAGE_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        return Some(Verdict::simple(FailoverReason::Timeout));
    }
    if CONNECTION_MESSAGE_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        return Some(Verdict::simple(FailoverReason::Timeout));
    }
    None
}

/// `is_cert_verify_failure`: the error or its cause chain is a failed TLS certificate check.
fn is_cert_verify_failure(error: &WireError) -> bool {
    let mut current = Some(error);
    while let Some(candidate) = current {
        let text = candidate.to_string().to_ascii_lowercase();
        if SSL_CERT_VERIFY_PATTERNS
            .iter()
            .any(|pattern| text.contains(pattern))
        {
            return true;
        }
        current = candidate.cause();
    }
    false
}

/// `_by_transport`: SSL, disconnect and transport-type heuristics, in that order. No reasoning
/// model stale floor and no large session exist in this surface, so a disconnect is a timeout.
fn by_transport(error: &WireError, error_type: &str, message: &str) -> Option<Verdict> {
    if SSL_CERT_VERIFY_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
        || is_cert_verify_failure(error)
    {
        return Some(Verdict::abort_fallback(FailoverReason::SslCertVerification));
    }
    if SSL_TRANSIENT_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        return Some(Verdict::simple(FailoverReason::Timeout));
    }
    if SERVER_DISCONNECT_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        return Some(Verdict::simple(FailoverReason::Timeout));
    }
    if PREMATURE_CLOSE_PATTERNS
        .iter()
        .any(|pattern| message.contains(pattern))
    {
        return Some(Verdict::simple(FailoverReason::Timeout));
    }
    let transport = TRANSPORT_ERROR_TYPES.contains(&error_type)
        || TRANSPORT_TYPE_MARKERS
            .iter()
            .any(|marker| error_type.contains(marker))
        || matches!(
            error,
            WireError::Timeout(_)
                | WireError::Connection { .. }
                | WireError::BotocoreTransport { .. }
        );
    transport.then_some(Verdict::simple(FailoverReason::Timeout))
}

/// `_shape_context`: the `transport` fact only the auxiliary client reads.
fn shape_context(
    error: &WireError,
    error_type: &str,
    message: &str,
    status: Option<u16>,
    verdict: &mut Verdict,
) {
    if matches!(error, WireError::Timeout(_))
        || error_type.contains("Timeout")
        || message.contains("timed out")
    {
        verdict.transport = Some(TransportKind::Timeout);
    } else if (verdict.reason == FailoverReason::Timeout && status.is_none())
        || SERVER_DISCONNECT_PATTERNS
            .iter()
            .chain(PREMATURE_CLOSE_PATTERNS.iter())
            .chain(CONNECTION_MESSAGE_PATTERNS.iter())
            .any(|pattern| message.contains(pattern))
    {
        verdict.transport = Some(TransportKind::Connection);
    }
}

/// `classify_api_error`: classify one failed request into a structured recovery recommendation.
/// The plugin and profile hook stages have no counterpart in this surface.
#[must_use]
pub fn classify_api_error(error: &WireError, provider: &str) -> Verdict {
    let status_code = extract_status_code(error);
    let body = extract_error_body(error);
    let error_type = error.type_name();
    let message = build_error_msg(error, &body);
    let mut verdict = by_status(status_code)
        .or_else(|| by_error_code(&body, provider, false))
        .or_else(|| by_message(&message))
        .or_else(|| by_transport(error, error_type, &message))
        .or_else(|| by_error_code(&body, provider, true))
        .unwrap_or_else(|| Verdict::simple(FailoverReason::Unknown));
    verdict.status_code = status_code;
    shape_context(error, error_type, &message, status_code, &mut verdict);
    verdict.message = message;
    verdict
}

/// `classify_attempt`: `classify_api_error` on the backend the request was sent to; a cancelled
/// task reads as interrupted, with no retry and no other provider.
#[must_use]
pub fn classify_attempt(error: &WireError, provider: &str) -> Verdict {
    if matches!(error, WireError::Cancellation(_)) {
        let mut verdict = Verdict::simple(FailoverReason::Unknown);
        verdict.retryable = false;
        verdict.interrupted = true;
        verdict.message = error.to_string();
        return verdict;
    }
    classify_api_error(error, provider)
}

/// A parameter rung's detector names the rejected request field; transport faults name none.
fn rejects_parameter(error: &WireError) -> bool {
    matches!(error, WireError::ClientError { code, message, .. }
        if code == "ValidationException"
            && ["cachePoint", "redactedContent", "toolConfig", "reasoningContent"]
                .iter()
                .any(|field| message.contains(field)))
}

/// `classify_failure`: the verdict plus the parameter-rung fact for one failed request.
#[must_use]
pub fn classify_failure(error: WireError, provider: &str) -> Failure {
    let verdict = classify_attempt(&error, provider);
    let rejects_parameter = rejects_parameter(&error);
    Failure {
        error,
        verdict,
        rejects_parameter,
    }
}

/// `same_provider_retry`: true when the verdict is a transient blip worth a same-provider retry.
#[must_use]
pub fn same_provider_retry(verdict: &Verdict) -> bool {
    matches!(
        verdict.reason,
        FailoverReason::Timeout | FailoverReason::Overloaded | FailoverReason::ServerError
    ) && verdict.retryable
}

/// Tasks on a user-visible critical path (compression blocks resuming an oversized session; vision
/// stalls the serialised turn queue): a same-provider retry after a full-budget timeout costs
/// another whole timeout window, so they skip straight to fallback, while cheap blips (a
/// streaming-close, a 5xx) still retry. Title generation joins them: its retries outlived the
/// user's title timeout on a slow model.
pub const TIMEOUT_NO_RETRY_TASKS: [&str; 3] = ["compression", "vision", "title_generation"];

/// `_should_skip_same_provider_retry`: true when a transient error on a critical-path task should
/// go straight to fallback. A fast first-token fail (a dead stream within the no-progress window,
/// zero output) is cheap and keeps the same-provider retry; mid-stream stalls and hard-ceiling
/// timeouts skip.
#[must_use]
pub fn should_skip_same_provider_retry(task: &str, failure: &Failure) -> bool {
    TIMEOUT_NO_RETRY_TASKS.contains(&task)
        && failure.verdict.transport == Some(TransportKind::Timeout)
        && !failure.error.to_string().contains("no-progress timeout")
}

/// `_should_retry_same_provider`: true when the failure is a transient blip worth a same-provider
/// retry before the host's deadline; critical-path tasks skip it on a full-budget timeout.
#[must_use]
pub fn should_retry_same_provider(task: &str, failure: &Failure) -> bool {
    if !same_provider_retry(&failure.verdict) || host_deadline_passed() {
        return false;
    }
    !should_skip_same_provider_retry(task, failure)
}

/// Why another provider should take this request, or `None` when the failure would follow it
/// anywhere. `rung_spent`: a parameter rung already changed the request and it still failed.
#[must_use]
pub fn fallback_label(failure: &Failure, rung_spent: bool) -> Option<String> {
    let verdict = &failure.verdict;
    let reason = verdict.reason;
    // No error in this surface carries the SDK's raw body attribute, so the structured fallback
    // label is always absent and the quota facts are never set.
    if reason == FailoverReason::Billing {
        return Some("payment error".to_owned());
    }
    if reason == FailoverReason::Timeout {
        return Some(
            if verdict.transport == Some(TransportKind::Connection) {
                "connection error"
            } else {
                "request timed out"
            }
            .to_owned(),
        );
    }
    let labeled = match reason {
        FailoverReason::Auth | FailoverReason::AuthPermanent => Some("auth error"),
        FailoverReason::Billing => Some("payment error"),
        FailoverReason::RateLimit | FailoverReason::UpstreamRateLimit => Some("rate limit"),
        FailoverReason::ModelNotFound => Some("model not found"),
        FailoverReason::Overloaded => Some("provider overloaded"),
        FailoverReason::ServerError => Some("server error"),
        _ => None,
    };
    if let Some(label) = labeled {
        return Some(label.to_owned());
    }
    // Terminal: every provider would get the same request (a safety refusal is of the content
    // itself).
    if !(verdict.retryable || verdict.should_fallback) {
        return None;
    }
    if failure.rejects_parameter {
        return if rung_spent {
            Some("model incompatible with route".to_owned())
        } else {
            None
        };
    }
    verdict.should_fallback.then_some(reason.name().to_owned())
}

/// `ladder_accepts`: a later rung (credential rotation, provider fallback) acts on this failure;
/// otherwise it re-raises.
#[must_use]
pub fn ladder_accepts(failure: &Failure, rung_spent: bool) -> bool {
    failure.verdict.should_rotate_credential || fallback_label(failure, rung_spent).is_some()
}

// --- Converse stream parsing ------------------------------------------------------------------------

/// One tool call a Converse stream or response delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConverseToolCall {
    /// `toolUseId` of the call.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Parsed arguments (JSON null when the model sent none).
    pub arguments: Value,
}

/// The OpenAI-compatible summary a Converse call or stream aggregates into.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ConverseSummary {
    /// `choices[0].message.content`: the joined text deltas.
    pub content: String,
    /// The joined reasoning deltas.
    pub reasoning: String,
    /// Tool calls the stream delivered.
    pub tool_calls: Vec<ConverseToolCall>,
    /// `messageStop.stopReason` (or the Converse `stopReason`).
    pub stop_reason: String,
    /// Usage counters the metadata frame carried.
    pub usage: BTreeMap<String, i64>,
}

/// Why a Converse stream failed to normalize.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizeError {
    /// `agent.errors.EmptyStreamError`: the stream ended before `messageStop`.
    EmptyStream(String),
    /// botocore `eventstream.ParserError`: a corrupt frame (for example `ChecksumMismatch`).
    Parser(String),
    /// Any other error (a fault frame, a host stop): propagates unchanged.
    Wire(WireError),
}

#[derive(Default)]
struct ResponseParts {
    text_parts: Vec<String>,
    text_buffer: Vec<String>,
    reasoning_parts: Vec<String>,
    tool_calls: Vec<ConverseToolCall>,
    usage: BTreeMap<String, i64>,
}

impl ResponseParts {
    fn flush_text(&mut self) {
        if self.text_buffer.is_empty() {
            return;
        }
        self.text_parts.push(self.text_buffer.concat());
        self.text_buffer.clear();
    }

    fn absorb_reasoning(&mut self, reasoning: &Value) {
        if let Some(text) = reasoning.get("text").and_then(Value::as_str) {
            self.reasoning_parts.push(text.to_owned());
        }
    }

    fn build(mut self, stop_reason: String) -> ConverseSummary {
        self.flush_text();
        ConverseSummary {
            content: self.text_parts.concat(),
            reasoning: self.reasoning_parts.concat(),
            tool_calls: self.tool_calls,
            stop_reason,
            usage: self.usage,
        }
    }
}

enum StreamBlock {
    Text(String),
    Reasoning(BTreeMap<String, Value>),
    ToolUse(ConverseToolCall),
}

struct PartialTool {
    id: String,
    name: String,
    input_json: String,
}

/// Index of the block a `contentBlock*` event addresses. Without `contentBlockIndex` (test
/// doubles, proxies) a start opens a fresh slot and a delta or stop continues the current one.
fn block_index(
    payload: &Value,
    new_block: bool,
    stream_blocks: &BTreeMap<i64, StreamBlock>,
    current_block_index: Option<i64>,
) -> i64 {
    if let Some(index) = payload.get("contentBlockIndex").and_then(Value::as_i64) {
        return index;
    }
    if new_block || current_block_index.is_none() {
        return i64::try_from(stream_blocks.len()).unwrap_or_default();
    }
    current_block_index.unwrap_or_default()
}

/// `_parse_tool_args`: an empty or null input is no arguments.
fn parse_tool_args(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return json!({});
    }
    serde_json::from_str(raw).unwrap_or_else(|_| json!({}))
}

/// `stream_converse_with_callbacks` for the auxiliary path: consume a ConverseStream event stream
/// into the `normalize_converse_response` shape. Blocks are keyed by the `contentBlockIndex`
/// Bedrock stamps on every content event, so text blocks are never shredded.
///
/// # Errors
///
/// A stream that ends before `messageStop` is an [`NormalizeError::EmptyStream`], a corrupt frame
/// is an [`NormalizeError::Parser`], and anything else (a fault frame, a host stop raised by the
/// progress hook) propagates as [`NormalizeError::Wire`].
pub fn normalize_converse_stream_events(
    events: &mut ConverseStreamEvents<'_>,
) -> Result<ConverseSummary, NormalizeError> {
    let mut parts = ResponseParts::default();
    let mut stream_blocks: BTreeMap<i64, StreamBlock> = BTreeMap::new();
    let mut current_block_index: Option<i64> = None;
    let mut current_tool: Option<PartialTool> = None;
    let mut stop_reason: Option<String> = None;

    while let Some(item) = events.next_event() {
        let event = item.map_err(|error| match error {
            // A corrupt frame (botocore `eventstream.ParserError`) is an interrupted transfer, like
            // a stream cut before `messageStop`; everything else propagates unchanged.
            WireError::Parser { message } => NormalizeError::Parser(message),
            other => NormalizeError::Wire(other),
        })?;
        if let Some(start_event) = event.get("contentBlockStart") {
            let index = block_index(start_event, true, &stream_blocks, current_block_index);
            current_block_index = Some(index);
            if let Some(tool_use) = start_event
                .get("start")
                .and_then(|start| start.get("toolUse"))
            {
                parts.flush_text();
                let tool = PartialTool {
                    id: tool_use
                        .get("toolUseId")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: tool_use
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    input_json: String::new(),
                };
                stream_blocks.insert(
                    index,
                    StreamBlock::ToolUse(ConverseToolCall {
                        id: tool.id.clone(),
                        name: tool.name.clone(),
                        arguments: Value::Null,
                    }),
                );
                current_tool = Some(tool);
            }
        } else if let Some(delta_event) = event.get("contentBlockDelta") {
            let index = block_index(delta_event, false, &stream_blocks, current_block_index);
            current_block_index = Some(index);
            let delta = delta_event.get("delta").cloned().unwrap_or_default();
            if let Some(text) = delta.get("text").and_then(Value::as_str) {
                if let Some(StreamBlock::Text(existing)) = stream_blocks.get_mut(&index) {
                    existing.push_str(text);
                } else {
                    stream_blocks.insert(index, StreamBlock::Text(text.to_owned()));
                }
                parts.text_buffer.push(text.to_owned());
            } else if let Some(tool_input) = delta
                .get("toolUse")
                .and_then(|tool| tool.get("input"))
                .and_then(Value::as_str)
            {
                if let Some(tool) = current_tool.as_mut() {
                    tool.input_json.push_str(tool_input);
                }
            } else if let Some(reasoning) = delta.get("reasoningContent") {
                let has_signal = reasoning
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|text| !text.is_empty())
                    || reasoning
                        .get("signature")
                        .and_then(Value::as_str)
                        .is_some_and(|signature| !signature.is_empty())
                    || reasoning.get("redactedContent").is_some();
                if has_signal {
                    parts.absorb_reasoning(reasoning);
                    let block = stream_blocks
                        .entry(index)
                        .or_insert_with(|| StreamBlock::Reasoning(BTreeMap::new()));
                    if let StreamBlock::Reasoning(existing) = block {
                        for key in ["text", "signature", "redactedContent"] {
                            if let Some(value) = reasoning.get(key) {
                                existing.insert(key.to_owned(), value.clone());
                            }
                        }
                    }
                }
            }
        } else if let Some(stop_event) = event.get("contentBlockStop") {
            let index = block_index(stop_event, false, &stream_blocks, current_block_index);
            // A following index-less delta opens a fresh slot, not this one.
            current_block_index = None;
            if let Some(tool) = current_tool.take() {
                let input = parse_tool_args(&tool.input_json);
                if let Some(StreamBlock::ToolUse(block)) = stream_blocks.get_mut(&index) {
                    block.arguments.clone_from(&input);
                }
                parts.tool_calls.push(ConverseToolCall {
                    id: tool.id,
                    name: tool.name,
                    arguments: input,
                });
            } else {
                parts.flush_text();
            }
        } else if let Some(message_stop) = event.get("messageStop") {
            stop_reason = Some(
                message_stop
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .unwrap_or("end_turn")
                    .to_owned(),
            );
        } else if let Some(metadata) = event.get("metadata") {
            let usage = metadata.get("usage").cloned().unwrap_or_default();
            for key in [
                "inputTokens",
                "outputTokens",
                "cacheReadInputTokens",
                "cacheWriteInputTokens",
            ] {
                let value = usage.get(key).and_then(Value::as_i64).unwrap_or_default();
                parts.usage.insert(key.to_owned(), value);
            }
        }
    }
    let Some(stop_reason) = stop_reason else {
        return Err(NormalizeError::EmptyStream(
            "Bedrock Converse stream ended before messageStop; response is incomplete".to_owned(),
        ));
    };
    Ok(parts.build(stop_reason))
}

/// `normalize_converse_response`: a blocking Converse response into the same summary shape.
#[must_use]
pub fn normalize_converse_response(response: &Value) -> ConverseSummary {
    let mut parts = ResponseParts::default();
    let blocks = response
        .get("output")
        .and_then(|output| output.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(Value::as_array);
    for block in blocks.into_iter().flatten() {
        if let Some(text) = block.get("text").and_then(Value::as_str) {
            parts.text_parts.push(text.to_owned());
        } else if let Some(reasoning) = block.get("reasoningContent") {
            parts.absorb_reasoning(reasoning);
        } else if let Some(tool_use) = block.get("toolUse") {
            // JSON null means no arguments; any other value passes through for the executor.
            parts.tool_calls.push(ConverseToolCall {
                id: tool_use
                    .get("toolUseId")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                name: tool_use
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                arguments: tool_use.get("input").cloned().unwrap_or_default(),
            });
        }
    }
    let usage = response.get("usage").cloned().unwrap_or_default();
    for key in [
        "inputTokens",
        "outputTokens",
        "cacheReadInputTokens",
        "cacheWriteInputTokens",
    ] {
        let value = usage.get(key).and_then(Value::as_i64).unwrap_or_default();
        parts.usage.insert(key.to_owned(), value);
    }
    parts.build(
        response
            .get("stopReason")
            .and_then(Value::as_str)
            .unwrap_or("end_turn")
            .to_owned(),
    )
}

/// Python `bool(value)` for the JSON values a tool-use `input` can carry: `null`, `false`, `0`,
/// `""`, `[]` and `{}` are falsy; anything else is truthy.
fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(entries) => !entries.is_empty(),
    }
}

/// `_aux_delta_has_content`: forward progress means a nonempty text, reasoning, or truthy tool-use
/// input delta (Python truthiness); framing counts toward timing only.
#[must_use]
pub fn aux_delta_has_content(event: &Value) -> bool {
    let delta = event
        .get("contentBlockDelta")
        .and_then(|delta| delta.get("delta"));
    let nonempty_text = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    };
    delta.is_some_and(|delta| {
        nonempty_text(delta.get("text"))
            || nonempty_text(
                delta
                    .get("reasoningContent")
                    .and_then(|reasoning| reasoning.get("text")),
            )
            || delta
                .get("toolUse")
                .and_then(|tool| tool.get("input"))
                .is_some_and(json_truthy)
    })
}

/// The per-frame progress hook a streaming Converse call reports to.
pub type ProgressFn = fn(bool) -> Result<(), WireError>;

/// The events source `normalize_converse_stream_events` consumes: every frame is reported before
/// it is normalized, so a deadline or cancellation raised by the hook stops the stream.
pub struct ConverseStreamEvents<'a> {
    stream: &'a FakeStream,
    on_progress: ProgressFn,
}

impl ConverseStreamEvents<'_> {
    fn next_event(&mut self) -> Option<Result<Value, WireError>> {
        match self.stream.next_event()? {
            Ok(frame) => {
                if let Err(error) = (self.on_progress)(aux_delta_has_content(&frame)) {
                    return Some(Err(error));
                }
                Some(Ok(frame))
            }
            Err(error) => Some(Err(error)),
        }
    }
}

/// `_consume_aux_stream`: report each frame before normalizing it (the parser swallows hook
/// errors, so a deadline or cancellation raised there would never stop the stream). The stream is
/// closed on every exit. A stream cut before `messageStop` or a corrupt frame (botocore
/// `ParserError`, for example `ChecksumMismatch`) is an interrupted transfer, as the same failure
/// under blocking `Converse` would be: it surfaces as a `ConnectionError` the recovery ladder
/// retries or sends to a fallback, and the partial summary is dropped.
///
/// # Errors
///
/// The wrapped interrupt, a fault frame, or the host stop the progress hook raised.
pub fn consume_aux_stream(
    stream: &FakeStream,
    on_progress: ProgressFn,
) -> Result<ConverseSummary, WireError> {
    let mut events = ConverseStreamEvents {
        stream,
        on_progress,
    };
    let result = normalize_converse_stream_events(&mut events);
    stream.close();
    match result {
        Ok(summary) => Ok(summary),
        Err(NormalizeError::Wire(error)) => Err(error),
        Err(NormalizeError::EmptyStream(message)) => Err(interrupted_transfer(
            &message,
            WireError::EmptyStream {
                message: message.clone(),
            },
        )),
        Err(NormalizeError::Parser(message)) => Err(interrupted_transfer(
            &message,
            WireError::Parser {
                message: message.clone(),
            },
        )),
    }
}

fn interrupted_transfer(message: &str, cause: WireError) -> WireError {
    WireError::Connection {
        message: format!("Bedrock summary stream interrupted: {message}"),
        cause: Some(Box::new(cause)),
    }
}

// --- The wire: botocore's before-call hook and the EventStream double -------------------------------

/// What the wire answers a call with: a parsed JSON body, or a stream.
#[derive(Debug, Clone)]
pub enum WireAnswer {
    /// A `Converse` response body (or the error body behind a failing status).
    Json(Value),
    /// A `ConverseStream` stream.
    Stream(FakeStream),
}

/// One recorded wire call: `(operation, serving client's read timeout, request body, model id)`.
#[derive(Debug, Clone, PartialEq)]
pub struct WireCall {
    /// Operation name (`Converse` or `ConverseStream`).
    pub op: &'static str,
    /// The serving client's read timeout.
    pub read_timeout: f64,
    /// The request body.
    pub body: Value,
    /// The model the request named.
    pub model_id: String,
    /// Identity of the serving client's config (a new one means a new client).
    pub client: u64,
}

/// The responder a test installs: `(status, answer)`; a status of 300 or more makes the SDK raise.
pub type Responder = Arc<dyn Fn(&str, &str) -> (u16, WireAnswer) + Send + Sync>;

/// A hook running after each recorded call, before the answer (a host giving up mid-dispatch).
pub type OnCallHook = Arc<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct WireState {
    calls: Vec<WireCall>,
    clients: Vec<u64>,
    responder: Option<Responder>,
    on_call: Option<OnCallHook>,
}

/// The botocore default session the `before-call` handler is registered on; every client's calls
/// go through it.
#[derive(Default)]
pub struct WireSession {
    state: Mutex<WireState>,
}

/// The `before-call` handler handle a test asserts against.
#[derive(Clone)]
pub struct Wire {
    session: Arc<WireSession>,
}

impl Wire {
    /// Every recorded call.
    #[must_use]
    pub fn calls(&self) -> Vec<WireCall> {
        lock(&self.session.state).calls.clone()
    }

    /// The serving client's config identity per call, kept alive (a new one means a new client).
    #[must_use]
    pub fn clients(&self) -> Vec<u64> {
        lock(&self.session.state).clients.clone()
    }

    /// `(operation, read timeout)` per call.
    #[must_use]
    pub fn ops(&self) -> Vec<(&'static str, f64)> {
        lock(&self.session.state)
            .calls
            .iter()
            .map(|call| (call.op, call.read_timeout))
            .collect()
    }

    /// `(read timeout, model id)` per `ConverseStream` call: only the summary streams count.
    #[must_use]
    pub fn stream_calls(&self) -> Vec<(f64, String)> {
        lock(&self.session.state)
            .calls
            .iter()
            .filter(|call| call.op == "ConverseStream")
            .map(|call| (call.read_timeout, call.model_id.clone()))
            .collect()
    }

    /// `(model id, serving client)` per `ConverseStream` call.
    #[must_use]
    pub fn stream_models_and_clients(&self) -> Vec<(String, u64)> {
        lock(&self.session.state)
            .calls
            .iter()
            .filter(|call| call.op == "ConverseStream")
            .map(|call| (call.model_id.clone(), call.client))
            .collect()
    }

    /// `(operation, model id)` per call.
    #[must_use]
    pub fn model_calls(&self) -> Vec<(&'static str, String)> {
        lock(&self.session.state)
            .calls
            .iter()
            .map(|call| (call.op, call.model_id.clone()))
            .collect()
    }

    /// Forget the recorded serving clients (the client cache stays: only a recovery may have
    /// dropped a client).
    pub fn clear_clients(&self) {
        lock(&self.session.state).clients.clear();
    }

    /// Install the responder answered from.
    pub fn set_responder(&self, responder: Responder) {
        lock(&self.session.state).responder = Some(responder);
    }

    /// Install the post-recording hook.
    pub fn set_on_call(&self, on_call: OnCallHook) {
        lock(&self.session.state).on_call = Some(on_call);
    }
}

/// The `before-call` answer a stream-valued responder produces.
#[derive(Clone)]
pub struct FakeStream {
    inner: Arc<Mutex<FakeStreamState>>,
}

impl fmt::Debug for FakeStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("FakeStream").finish_non_exhaustive()
    }
}

/// A hook firing as a frame is pulled from the stream.
pub type PullHook = Arc<dyn Fn(usize) + Send + Sync>;

struct FakeStreamState {
    events: Vec<StreamEvent>,
    on_pull: Option<PullHook>,
    pulled: usize,
    closed: bool,
}

/// One item of a `ConverseStream`: a decoded frame, or a fault the iterator raises.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    /// A decoded event frame.
    Frame(Value),
    /// A fault frame: botocore raises it from the iterator itself.
    Fault(WireError),
}

impl FakeStream {
    /// A stream yielding `events`, with an optional per-pull hook.
    #[must_use]
    pub fn new(events: Vec<StreamEvent>, on_pull: Option<PullHook>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(FakeStreamState {
                events,
                on_pull,
                pulled: 0,
                closed: false,
            })),
        }
    }

    /// The next event, or `None` at the end of the stream. A fault frame raises from the iterator
    /// itself, after the pull hook ran and the pull was counted.
    pub fn next_event(&self) -> Option<Result<Value, WireError>> {
        // The pull hook runs outside the stream lock: a hook re-entering `pulled()` would
        // self-deadlock on the non-reentrant mutex.
        let (index, event, on_pull) = {
            let mut state = lock(&self.inner);
            let event = state.events.get(state.pulled).cloned()?;
            let index = state.pulled;
            let on_pull = state.on_pull.clone();
            state.pulled += 1;
            (index, event, on_pull)
        };
        if let Some(on_pull) = on_pull {
            on_pull(index);
        }
        Some(match event {
            StreamEvent::Frame(frame) => Ok(frame),
            StreamEvent::Fault(error) => Err(error),
        })
    }

    /// `close()`: the stream is closed on every exit of the consumer.
    pub fn close(&self) {
        lock(&self.inner).closed = true;
    }

    /// How far the stream was read.
    #[must_use]
    pub fn pulled(&self) -> usize {
        lock(&self.inner).pulled
    }

    /// Whether the stream was closed.
    #[must_use]
    pub fn closed(&self) -> bool {
        lock(&self.inner).closed
    }
}

/// One `bedrock-runtime` client: identity plus the read timeout its config carries, over the
/// shared session the wire is registered on.
#[derive(Clone)]
pub struct RuntimeClient {
    /// Identity of the client's config (a new one means a new client).
    pub id: u64,
    /// Region the client serves.
    pub region: String,
    /// The client config's read timeout (botocore's default when none was requested).
    pub read_timeout: f64,
    session: Arc<WireSession>,
}

impl RuntimeClient {
    fn dispatch(&self, op: &'static str, body: &Value) -> Result<WireAnswer, WireError> {
        let model_id = body
            .get("modelId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        // The hooks run outside the wire lock: a responder or `on_call` re-entering `calls()` or
        // `ops()` would self-deadlock on the non-reentrant mutex.
        let (on_call, responder) = {
            let mut state = lock(&self.session.state);
            state.calls.push(WireCall {
                op,
                read_timeout: self.read_timeout,
                body: body.clone(),
                model_id: model_id.clone(),
                client: self.id,
            });
            state.clients.push(self.id);
            let on_call = state.on_call.clone();
            let responder = state
                .responder
                .clone()
                .unwrap_or_else(|| Arc::new(|_, _| (200, WireAnswer::Json(complete_response()))));
            (on_call, responder)
        };
        if let Some(on_call) = on_call {
            on_call();
        }
        match responder(op, &model_id) {
            (status, parsed) if status >= 300 => {
                let error_body = match parsed {
                    WireAnswer::Json(error_body) => error_body,
                    WireAnswer::Stream(_) => json!({}),
                };
                Err(WireError::client_error(status, op, &error_body))
            }
            (_, parsed) => Ok(parsed),
        }
    }

    /// `client.converse(**body)`: the parsed response body.
    ///
    /// # Errors
    ///
    /// A failing status, or a stream answer where a body was expected.
    pub fn converse(&self, body: &Value) -> Result<Value, WireError> {
        match self.dispatch("Converse", body)? {
            WireAnswer::Json(value) => Ok(value),
            WireAnswer::Stream(_) => Err(WireError::Runtime(
                "Converse answered with a stream".to_owned(),
            )),
        }
    }

    /// `client.converse_stream(**body)`: the response stream.
    ///
    /// # Errors
    ///
    /// A failing status, or a body answer where a stream was expected.
    pub fn converse_stream(&self, body: &Value) -> Result<FakeStream, WireError> {
        match self.dispatch("ConverseStream", body)? {
            WireAnswer::Stream(stream) => Ok(stream),
            WireAnswer::Json(_) => Err(WireError::Runtime(
                "ConverseStream answered with a body".to_owned(),
            )),
        }
    }
}

/// botocore's default read timeout, kept by the shared chat client.
pub const BOTOCORE_DEFAULT_READ_TIMEOUT: f64 = 60.0;

type ClientCacheKey = (String, Option<u64>);
type RuntimeClientCache = Mutex<HashMap<ClientCacheKey, Arc<RuntimeClient>>>;
type FakeServerRegistry = Mutex<BTreeMap<String, Arc<FakeLlmServer>>>;

fn complete_response() -> Value {
    json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "complete"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
    })
}

// --- The harness: config, credentials, caches -------------------------------------------------------

/// One configured fallback chain entry.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FallbackEntry {
    /// Provider the entry routes to.
    pub provider: String,
    /// Model the entry serves.
    pub model: String,
    /// The entry's own `timeout`: a candidate keeps it instead of the task-level deadline.
    pub timeout: Option<f64>,
    /// Endpoint for a custom provider.
    pub base_url: Option<String>,
    /// Whether the entry's provider resolves credentials.
    pub has_credentials: bool,
}

/// One `auxiliary.<task>` route.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TaskConfig {
    /// Provider the task routes to.
    pub provider: String,
    /// Model the task serves.
    pub model: String,
    /// `auxiliary.<task>.timeout`.
    pub timeout: Option<f64>,
    /// The task's configured fallback chain.
    pub fallback_chain: Vec<FallbackEntry>,
}

/// The `config.yaml` surface these tests drive.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HarnessConfig {
    /// `bedrock.region`.
    pub region: String,
    /// `providers.bedrock.request_timeout_seconds`.
    pub provider_request_timeout: Option<f64>,
    /// `providers.bedrock.models.<model>.timeout_seconds`.
    pub model_timeouts: BTreeMap<String, f64>,
    /// `auxiliary.transient_retries`.
    pub transient_retries: Option<u32>,
    /// `auxiliary.<task>` routes.
    pub tasks: BTreeMap<String, TaskConfig>,
}

/// The loopback OpenAI-compatible endpoint a later fallback entry names; it records every request
/// it would have served.
#[derive(Debug, Default)]
pub struct FakeLlmServer {
    requests: Mutex<Vec<String>>,
}

impl FakeLlmServer {
    /// An empty server.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The base URL the entry is configured with.
    #[must_use]
    pub fn base_url(&self) -> String {
        "http://127.0.0.1:0/fake-llm".to_owned()
    }

    /// Record one request the endpoint received.
    pub fn record_request(&self, request: String) {
        lock(&self.requests).push(request);
    }

    /// Every request the endpoint received.
    #[must_use]
    pub fn requests(&self) -> Vec<String> {
        lock(&self.requests).clone()
    }
}

/// The test harness: the sandboxed config, the ambient AWS credentials, the client caches and the
/// wire session, mirroring the upstream fixtures.
pub struct Harness {
    session: Arc<WireSession>,
    config: Mutex<HarnessConfig>,
    credentials: Mutex<BTreeSet<String>>,
    runtime_cache: RuntimeClientCache,
    aux_clients: Mutex<BTreeSet<String>>,
    servers: FakeServerRegistry,
    next_client_id: AtomicU64,
}

impl Default for Harness {
    fn default() -> Self {
        // The fixture env: AWS credentials resolve for bedrock, and DEEPSEEK_API_KEY stays unset.
        let mut credentials = BTreeSet::new();
        credentials.insert("bedrock".to_owned());
        let mut tasks = BTreeMap::new();
        for task in ["compression", "title_generation"] {
            tasks.insert(
                task.to_owned(),
                TaskConfig {
                    provider: "bedrock".to_owned(),
                    model: "us.amazon.nova-pro-v1:0".to_owned(),
                    ..TaskConfig::default()
                },
            );
        }
        Self {
            session: Arc::new(WireSession::default()),
            config: Mutex::new(HarnessConfig {
                region: "us-east-1".to_owned(),
                tasks,
                ..HarnessConfig::default()
            }),
            credentials: Mutex::new(credentials),
            runtime_cache: Mutex::new(HashMap::new()),
            aux_clients: Mutex::new(BTreeSet::new()),
            servers: Mutex::new(BTreeMap::new()),
            next_client_id: AtomicU64::new(0),
        }
    }
}

impl Harness {
    /// A fresh harness in the fixture's default state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The wire handle.
    #[must_use]
    pub fn wire(&self) -> Wire {
        Wire {
            session: Arc::clone(&self.session),
        }
    }

    /// `wire.reset(responder)`: clear the recorded calls and clients, install the responder, drop
    /// the post-recording hook, and clear the cached clients.
    pub fn wire_reset(&self, responder: Responder) {
        let mut state = lock(&self.session.state);
        state.calls.clear();
        state.clients.clear();
        state.responder.clone_from(&Some(responder));
        state.on_call = None;
        drop(state);
        lock(&self.runtime_cache).clear();
    }

    /// The configured region.
    #[must_use]
    pub fn region(&self) -> String {
        lock(&self.config).region.clone()
    }

    /// The task's route.
    #[must_use]
    pub fn task_config(&self, task: &str) -> TaskConfig {
        lock(&self.config)
            .tasks
            .get(task)
            .cloned()
            .unwrap_or_default()
    }

    /// Replace the task's route.
    pub fn set_task_config(&self, task: &str, config: TaskConfig) {
        lock(&self.config).tasks.insert(task.to_owned(), config);
    }

    /// Replace the task's configured fallback chain.
    pub fn set_task_fallback_chain(&self, task: &str, chain: Vec<FallbackEntry>) {
        lock(&self.config)
            .tasks
            .entry(task.to_owned())
            .or_default()
            .fallback_chain = chain;
    }

    /// Set `auxiliary.<task>.timeout`.
    pub fn set_task_timeout(&self, task: &str, timeout: Option<f64>) {
        lock(&self.config)
            .tasks
            .entry(task.to_owned())
            .or_default()
            .timeout = timeout;
    }

    /// Set `auxiliary.transient_retries`.
    pub fn set_transient_retries(&self, retries: u32) {
        lock(&self.config).transient_retries = Some(retries);
    }

    /// `auxiliary.transient_retries`.
    #[must_use]
    pub fn transient_retries(&self) -> Option<u32> {
        lock(&self.config).transient_retries
    }

    /// Set `providers.bedrock.request_timeout_seconds`.
    pub fn set_provider_request_timeout(&self, timeout: Option<f64>) {
        lock(&self.config).provider_request_timeout = timeout;
    }

    /// The `providers.bedrock` timeout configuration.
    #[must_use]
    pub fn provider_config(&self) -> HarnessConfig {
        lock(&self.config).clone()
    }

    /// Set `providers.bedrock.models.<model>.timeout_seconds`.
    pub fn set_model_timeout(&self, model: &str, timeout: Option<f64>) {
        let mut config = lock(&self.config);
        match timeout {
            Some(timeout) => {
                config.model_timeouts.insert(model.to_owned(), timeout);
            }
            None => {
                config.model_timeouts.remove(model);
            }
        }
    }

    /// Whether the provider resolves credentials from the ambient environment.
    #[must_use]
    pub fn has_credentials(&self, provider: &str) -> bool {
        lock(&self.credentials).contains(provider)
    }

    /// Set whether the provider resolves credentials.
    pub fn set_credentials(&self, provider: &str, present: bool) {
        let mut credentials = lock(&self.credentials);
        if present {
            credentials.insert(provider.to_owned());
        } else {
            credentials.remove(provider);
        }
    }

    /// Register the loopback server a custom entry's `base_url` names.
    pub fn register_fake_server(&self, base_url: &str, server: &Arc<FakeLlmServer>) {
        lock(&self.servers).insert(base_url.to_owned(), Arc::clone(server));
    }

    fn fake_server(&self, base_url: &str) -> Option<Arc<FakeLlmServer>> {
        lock(&self.servers).get(base_url).cloned()
    }

    fn note_aux_client(&self, label: &str) {
        lock(&self.aux_clients).insert(label.to_owned());
    }

    /// Drop this profile's cached auxiliary client for a label so fresh credentials are used.
    pub fn evict_aux_client(&self, label: &str) {
        lock(&self.aux_clients).remove(label);
    }
}

// --- Bedrock client resolution -----------------------------------------------------------------------

/// The client a route or a fallback candidate serves requests with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuxClient {
    /// The Bedrock runtime client for a region.
    Bedrock {
        /// Region the client serves.
        region: String,
    },
    /// An OpenAI-compatible endpoint.
    Custom {
        /// Endpoint base URL.
        base_url: String,
        /// Model the endpoint serves.
        model: String,
    },
}

/// The resolved route of one auxiliary request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedRoute {
    /// The client serving the request.
    pub client: AuxClient,
    /// The route label (a provider slug, or a `fallback_chain[<i>]` label for a stand-in).
    pub request_provider: String,
    /// The model actually served.
    pub final_model: String,
}

fn client_for_provider(
    harness: &Harness,
    provider: &str,
    model: &str,
    base_url: Option<&str>,
) -> AuxClient {
    if provider.eq_ignore_ascii_case("bedrock") {
        AuxClient::Bedrock {
            region: harness.region(),
        }
    } else {
        AuxClient::Custom {
            base_url: base_url.unwrap_or_default().to_owned(),
            model: model.to_owned(),
        }
    }
}

fn client_for_entry(harness: &Harness, entry: &FallbackEntry) -> AuxClient {
    client_for_provider(
        harness,
        &entry.provider,
        &entry.model,
        entry.base_url.as_deref(),
    )
}

/// `_resolve_call_client`: the task's provider serves the request when it resolves credentials;
/// otherwise the first configured fallback entry with credentials stands in and serves the first
/// request under its `fallback_chain[<i>]` label.
#[must_use]
pub fn resolve_call_client(harness: &Harness, task: &str) -> ResolvedRoute {
    let config = harness.task_config(task);
    let route = if harness.has_credentials(&config.provider) {
        ResolvedRoute {
            client: client_for_provider(harness, &config.provider, &config.model, None),
            request_provider: config.provider.clone(),
            final_model: config.model.clone(),
        }
    } else {
        match config
            .fallback_chain
            .iter()
            .enumerate()
            .find(|(_, entry)| entry.has_credentials)
        {
            Some((index, entry)) => ResolvedRoute {
                client: client_for_entry(harness, entry),
                request_provider: format!("fallback_chain[{index}]({})", entry.provider),
                final_model: entry.model.clone(),
            },
            None => ResolvedRoute {
                client: client_for_provider(harness, &config.provider, &config.model, None),
                request_provider: config.provider.clone(),
                final_model: config.model.clone(),
            },
        }
    };
    harness.note_aux_client(&route.request_provider);
    route
}

/// `_fallback_provider_from_label`: the provider identifier behind a fallback display label.
#[must_use]
pub fn fallback_provider_from_label(label: &str) -> String {
    let trimmed = label.trim();
    let Some(open) = trimmed.rfind('(') else {
        return trimmed.to_owned();
    };
    if !trimmed.ends_with(')') {
        return trimmed.to_owned();
    }
    let head = &trimmed[..open];
    let inner = &trimmed[open + 1..trimmed.len() - 1];
    if head.starts_with("fallback_chain[")
        || head.starts_with("fallback_providers[")
        || head == "main-agent"
    {
        return inner.trim().to_owned();
    }
    trimmed.to_owned()
}

/// `_fallback_chain_entry`: the configured chain entry a `fallback_chain[<i>](<provider>)` label
/// points at, or `None` when the label is not a configured-chain candidate.
#[must_use]
pub fn fallback_chain_entry(harness: &Harness, task: &str, label: &str) -> Option<FallbackEntry> {
    let inner = label.strip_prefix("fallback_chain[")?;
    let close = inner.find(']')?;
    let index: usize = inner.get(..close)?.parse().ok()?;
    harness.task_config(task).fallback_chain.get(index).cloned()
}

/// `_fallback_entry_timeout`: the per-entry `timeout` for a configured fallback candidate, or
/// `None` (keep the task-level timeout). Inheriting the primary's deadline used to kill
/// healthy-but-slower fallbacks.
#[must_use]
pub fn fallback_entry_timeout(harness: &Harness, task: &str, label: &str) -> Option<f64> {
    fallback_chain_entry(harness, task, label)
        .and_then(|entry| entry.timeout)
        .filter(|timeout| *timeout > 0.0)
}

/// `_prepare_aux_request`'s timeout resolution: a fallback entry standing in for a credential-less
/// primary keeps its own `timeout`, unless the caller set one.
#[must_use]
pub fn prepare_effective_timeout(
    harness: &Harness,
    task: &str,
    request_provider: &str,
    timeout: Option<f64>,
) -> TimeoutValue {
    let entry_timeout = if timeout.is_none() {
        fallback_entry_timeout(harness, task, request_provider)
    } else {
        None
    };
    match entry_timeout {
        Some(entry_timeout) => TimeoutValue::Exact(entry_timeout),
        None => effective_aux_timeout(harness, task, timeout),
    }
}

/// `_transient_retry_count`: same-provider retries for a transient blip, clamped to six.
#[must_use]
pub fn transient_retry_count(harness: &Harness) -> u32 {
    harness.transient_retries().unwrap_or(2).min(6)
}

/// Backoff base (seconds) of the bounded same-provider retry.
pub const TRANSIENT_RETRY_BACKOFF_BASE: f64 = 1.0;

/// `_cached_client`: one client per (region, read timeout), so the shared chat client is never
/// mutated and nothing enters the body.
fn cached_runtime_client(
    harness: &Harness,
    region: &str,
    read_timeout: Option<f64>,
) -> Arc<RuntimeClient> {
    let key: ClientCacheKey = (region.to_owned(), read_timeout.map(f64::to_bits));
    let mut cache = lock(&harness.runtime_cache);
    if let Some(client) = cache.get(&key) {
        return Arc::clone(client);
    }
    let client = Arc::new(RuntimeClient {
        id: harness.next_client_id.fetch_add(1, Ordering::SeqCst),
        region: region.to_owned(),
        read_timeout: read_timeout.unwrap_or(BOTOCORE_DEFAULT_READ_TIMEOUT),
        session: Arc::clone(&harness.session),
    });
    cache.insert(key, Arc::clone(&client));
    client
}

/// `_get_bedrock_runtime_client`: the `bedrock-runtime` client for the region whose read timeout is
/// the model's configured request timeout. Resolved per call, so a model switch or a fallback to
/// another Bedrock model gets that model's budget. A task with its own idle budget (compression)
/// passes it as `read_timeout`: exact, unless it is a [`TimeoutValue::Floor`] (only a floor chose
/// it), which a longer model/provider timeout still beats. It is part of the cache key.
#[must_use]
pub fn get_bedrock_runtime_client(
    harness: &Harness,
    region: &str,
    model: Option<&str>,
    stream_stale: Option<f64>,
    read_timeout: Option<TimeoutValue>,
) -> Arc<RuntimeClient> {
    let read = get_provider_request_timeout(harness, model);
    let read_timeout = match read_timeout {
        Some(TimeoutValue::Floor(floor)) => Some(floor.max(read.unwrap_or(0.0))),
        Some(TimeoutValue::Exact(exact)) => Some(exact),
        None => None,
    };
    if let Some(read_timeout) = read_timeout {
        return cached_runtime_client(harness, region, Some(read_timeout));
    }
    let read = match (read, stream_stale) {
        (Some(read), Some(stale)) if stale.is_finite() => {
            // Whole 5-minute steps: a run budget moves the deadline on every call, and each timeout
            // is a cached client.
            let configured = get_provider_request_timeout(harness, model);
            Some(get_stream_read_timeout(
                configured,
                read,
                Some((stale / 300.0).ceil() * 300.0),
            ))
        }
        _ => read,
    };
    cached_runtime_client(harness, region, read)
}

/// `invalidate_runtime_client`: evict one region's cached `bedrock-runtime` clients, every read
/// timeout (stale HTTP pool); true if any was evicted.
pub fn invalidate_runtime_client(harness: &Harness, region: &str) -> bool {
    let mut cache = lock(&harness.runtime_cache);
    let stale: Vec<ClientCacheKey> = cache
        .keys()
        .filter(|key| key.0.as_str() == region)
        .cloned()
        .collect();
    for key in &stale {
        cache.remove(key);
    }
    !stale.is_empty()
}

// --- The Bedrock adapter ------------------------------------------------------------------------------

/// Maximum decoded size of one image attached to a Converse tool result.
pub const MAX_BEDROCK_TOOL_IMAGE_BYTES: usize = 5 * 1024 * 1024;

/// Where a particular Bedrock model can consume a tool-result image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolImagePlacement {
    /// Inside the `toolResult.content` array (Claude and Nova).
    Inside,
    /// As a sibling image block in the same user turn (vision models whose
    /// Converse implementation rejects images inside tool results).
    Beside,
    /// Text only: the model cannot consume this tool-result image.
    None,
}

/// Resolve image placement without assuming that a provider supports tool
/// images merely because it supports ordinary vision input. An explicit
/// `supports_vision = false` always fails closed, including for Nova Micro.
#[must_use]
pub fn tool_image_placement(
    model: Option<&str>,
    supports_vision: Option<bool>,
) -> ToolImagePlacement {
    let Some(model) = model else {
        return ToolImagePlacement::Inside;
    };
    let normalized = model
        .to_ascii_lowercase()
        .rsplit("foundation-model/")
        .next()
        .unwrap_or_default()
        .to_owned();
    if supports_vision == Some(false)
        || (supports_vision.is_none() && normalized.contains("nova-micro"))
    {
        return ToolImagePlacement::None;
    }
    if normalized.contains("anthropic.claude") || normalized.contains("amazon.nova") {
        return ToolImagePlacement::Inside;
    }
    if supports_vision == Some(true)
        || (supports_vision.is_none() && normalized.contains("openai.gpt-6"))
    {
        ToolImagePlacement::Beside
    } else {
        ToolImagePlacement::None
    }
}

fn converse_text_block(text: impl Into<String>) -> Value {
    json!({"text": text.into()})
}

fn invalid_tool_image_block() -> Value {
    converse_text_block("[Image not shown: this model cannot read it here.]")
}

fn converse_tool_image_block(part: &Value) -> Option<Value> {
    let image_url = part.get("image_url")?;
    let url = match image_url {
        Value::String(url) => url.as_str(),
        Value::Object(_) => image_url.get("url")?.as_str()?,
        _ => return None,
    };
    let data_url = url.strip_prefix("data:")?;
    let (declared, data) = data_url.split_once(";base64,")?;
    let declared = crate::inline_image::canonical_inline_image_media_type(declared)?;
    if data.is_empty()
        || data.len() % 4 != 0
        || data
            .bytes()
            .any(|byte| !(byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'/' | b'=')))
    {
        return None;
    }
    let padding = data
        .as_bytes()
        .iter()
        .rev()
        .take_while(|byte| **byte == b'=')
        .count();
    if padding > 2
        || data[..data.len().saturating_sub(padding)].contains('=')
        || crate::inline_image::sniff_inline_image_base64_head(data) != Some(declared)
    {
        return None;
    }
    let decoded_bytes = data.len() / 4 * 3 - padding;
    if decoded_bytes == 0 || decoded_bytes > MAX_BEDROCK_TOOL_IMAGE_BYTES {
        return None;
    }
    let format = declared.strip_prefix("image/")?;
    Some(json!({
        "image": {
            "format": format,
            "source": {"bytes": data},
        }
    }))
}

fn tool_result_blocks(
    content: Option<&Value>,
    placement: ToolImagePlacement,
) -> (Vec<Value>, Vec<Value>) {
    let (parts, summary) = match content {
        Some(Value::Object(object)) if object.get("_multimodal") == Some(&Value::Bool(true)) => (
            object.get("content"),
            object.get("text_summary").and_then(Value::as_str),
        ),
        other => (other, None),
    };
    let is_multimodal = parts.is_some_and(|parts| {
        parts.as_array().is_some_and(|items| {
            items
                .iter()
                .any(|part| part.get("type").and_then(Value::as_str) == Some("image_url"))
                && items.iter().all(|part| {
                    matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("text" | "image_url")
                    )
                })
        })
    });
    if !is_multimodal {
        let text = match content {
            Some(Value::String(text)) => text.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        return (vec![converse_text_block(text)], Vec::new());
    }

    let mut blocks = Vec::new();
    let mut beside = Vec::new();
    let mut has_text = false;
    let mut has_image = false;
    if let Some(items) = parts.and_then(Value::as_array) {
        for part in items {
            if part.get("type").and_then(Value::as_str) == Some("text") {
                has_text = true;
                blocks.push(converse_text_block(
                    part.get("text").and_then(Value::as_str).unwrap_or_default(),
                ));
                continue;
            }
            let image = converse_tool_image_block(part);
            match (image, placement) {
                (Some(image), ToolImagePlacement::Inside) => {
                    has_image = true;
                    blocks.push(image);
                }
                (Some(image), ToolImagePlacement::Beside) => {
                    has_image = true;
                    blocks.push(converse_text_block(
                        "[The image follows the tool results in this message.]",
                    ));
                    beside.push(image);
                }
                (Some(_) | None, _) => blocks.push(invalid_tool_image_block()),
            }
        }
    }
    if let Some(summary) = summary.filter(|_| beside.is_empty() && !has_image && !has_text) {
        blocks.insert(0, converse_text_block(summary));
    }
    (blocks, beside)
}

fn append_converse_turn(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(existing) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        existing.extend(blocks);
        return;
    }
    messages.push(json!({"role": role, "content": blocks}));
}

fn ordinary_converse_content(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(text)) => vec![converse_text_block(text)],
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Null) | None => Vec::new(),
        Some(other) => vec![converse_text_block(other.to_string())],
    }
}

/// Convert message history to Converse turns, including validated tool-result
/// images. Sibling images stay buffered until the final tool result so the
/// provider receives the tool results and their images in one user turn.
#[must_use]
pub fn convert_messages_to_converse_for_model(
    model: Option<&str>,
    supports_vision: Option<bool>,
    messages: &[Value],
) -> Vec<Value> {
    let placement = tool_image_placement(model, supports_vision);
    let mut converted = Vec::new();
    let mut images_beside = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !images_beside.is_empty() && matches!(role, "assistant" | "user") {
            append_converse_turn(&mut converted, "user", std::mem::take(&mut images_beside));
        }
        if role == "tool" {
            let (blocks, beside) = tool_result_blocks(message.get("content"), placement);
            append_converse_turn(
                &mut converted,
                "user",
                vec![json!({
                    "toolResult": {
                        "toolUseId": message.get("tool_call_id").and_then(Value::as_str).unwrap_or_default(),
                        "content": blocks,
                    }
                })],
            );
            images_beside.extend(beside);
        } else {
            append_converse_turn(
                &mut converted,
                role,
                ordinary_converse_content(message.get("content")),
            );
        }
    }
    if !images_beside.is_empty() {
        append_converse_turn(&mut converted, "user", images_beside);
    }
    converted
}

/// `tool_history_for_request`: Converse rejects toolUse/toolResult without toolConfig, so a
/// tools-free aux request sends that history as text. No aux request in this surface carries
/// tools, so the history passes through unchanged either way.
fn tool_history_for_request(messages: &[Value], _with_tools: bool) -> Vec<Value> {
    messages.to_vec()
}

/// `build_converse_kwargs`: kwargs for `converse()` / `converse_stream()`. cachePoint placement is
/// model-gated and absent from these auxiliary routes, and the body never carries a timeout: the
/// client's read timeout is the budget, not a request field.
#[must_use]
pub fn build_converse_kwargs(
    model: &str,
    messages: &[Value],
    tools: &[Value],
    max_tokens: Option<u32>,
) -> Value {
    let mut kwargs = json!({
        "modelId": model,
        "messages": convert_messages_to_converse_for_model(Some(model), None, messages),
    });
    if let Some(max_tokens) = max_tokens {
        kwargs["inferenceConfig"] = json!({"maxTokens": max_tokens});
    }
    if !tools.is_empty() {
        kwargs["toolConfig"] = json!({"tools": tools});
    }
    kwargs
}

/// `cache_point_rejection_placement`: the Converse section whose cachePoint Bedrock refused, or
/// `None`. Message-based: the JSON pointer in the ValidationException is the only thing naming the
/// section. Unlocalisable means tools.
fn cache_point_rejection_placement(error: &WireError) -> Option<&'static str> {
    let WireError::ClientError { message, .. } = error else {
        return None;
    };
    let lowered = message.to_ascii_lowercase();
    if !lowered.contains("cachepoint")
        || (!lowered.contains("not permitted") && !lowered.contains("extraneous"))
    {
        return None;
    }
    if lowered.contains("toolconfig") || lowered.contains("tools") {
        return Some("tools");
    }
    if lowered.contains("system") {
        return Some("system");
    }
    if lowered.contains("messages") {
        return Some("messages");
    }
    Some("tools")
}

/// `_without_cache_points`: the blocks minus cachePoint entries, or `None` when nothing was
/// removed.
fn without_cache_points(blocks: &Value) -> Option<Value> {
    let items = blocks.as_array()?;
    let cleaned: Vec<Value> = items
        .iter()
        .filter(|block| block.get("cachePoint").is_none())
        .cloned()
        .collect();
    (cleaned.len() != items.len()).then_some(Value::Array(cleaned))
}

/// `strip_cache_points`: a copy of the Converse body with the placement's cachePoint removed, or
/// `None` when nothing was stripped (a retry cannot help).
fn strip_cache_points(body: &Value, placement: &str) -> Option<Value> {
    match placement {
        "system" => {
            let cleaned = without_cache_points(body.get("system")?)?;
            let mut kwargs = body.clone();
            kwargs["system"] = cleaned;
            Some(kwargs)
        }
        "tools" => {
            let tool_config = body.get("toolConfig")?;
            let cleaned = without_cache_points(tool_config.get("tools")?)?;
            let mut kwargs = body.clone();
            kwargs["toolConfig"] = json!({"tools": cleaned});
            Some(kwargs)
        }
        _ => {
            let messages = body.get("messages")?.as_array()?;
            let mut changed = false;
            let cleaned: Vec<Value> = messages
                .iter()
                .map(
                    |message| match message.get("content").and_then(without_cache_points) {
                        Some(content) => {
                            changed = true;
                            json!({
                                "role": message.get("role").cloned().unwrap_or_default(),
                                "content": content,
                            })
                        }
                        None => message.clone(),
                    },
                )
                .collect();
            changed.then(|| {
                let mut kwargs = body.clone();
                kwargs["messages"] = Value::Array(cleaned);
                kwargs
            })
        }
    }
}

/// `recover_from_cache_point_rejection`: retry kwargs without the rejected cachePoint placement, or
/// `None` when the error was not a cachePoint rejection or the marker was already absent (the
/// caller re-raises).
fn recover_from_cache_point_rejection(error: &WireError, body: &Value) -> Option<Value> {
    let placement = cache_point_rejection_placement(error)?;
    strip_cache_points(body, placement)
}

/// `_without_redacted_reasoning`: the blocks minus reasoningContent entries carrying
/// redactedContent, or `None` when nothing was removed. Pure reasoningText blocks are kept.
fn without_redacted_reasoning(blocks: &Value) -> Option<Value> {
    let items = blocks.as_array()?;
    let cleaned: Vec<Value> = items
        .iter()
        .filter(|block| {
            block
                .get("reasoningContent")
                .and_then(|reasoning| reasoning.get("redactedContent"))
                .is_none()
        })
        .cloned()
        .collect();
    (cleaned.len() != items.len()).then_some(Value::Array(cleaned))
}

/// `recover_from_redacted_reasoning_rejection`: retry kwargs with redacted reasoning blocks
/// stripped, or `None` when the error was not an encrypted-content rejection or nothing redacted
/// remained (the caller re-raises). Redacted thinking blobs are sealed to the issuing model and
/// flow; replaying them after a model switch fails with a ValidationException.
fn recover_from_redacted_reasoning_rejection(error: &WireError, body: &Value) -> Option<Value> {
    let lowered = error.to_string().to_ascii_lowercase();
    let named = lowered.find("validationexception").is_some_and(|position| {
        let tail = &lowered[position..];
        tail.contains("redacted") || tail.contains("encrypt")
    });
    if !named {
        return None;
    }
    let messages = body.get("messages")?.as_array()?;
    let mut changed = false;
    let mut cleaned: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        match message.get("content").and_then(without_redacted_reasoning) {
            Some(content) => {
                changed = true;
                // Turns left with empty content are dropped (they carried no replayable signal).
                if content.as_array().is_some_and(Vec::is_empty) {
                    continue;
                }
                cleaned.push(json!({
                    "role": message.get("role").cloned().unwrap_or_default(),
                    "content": content,
                }));
            }
            None => cleaned.push(message.clone()),
        }
    }
    changed.then(|| {
        let mut kwargs = body.clone();
        kwargs["messages"] = Value::Array(cleaned);
        kwargs
    })
}

fn send_converse(
    client: &RuntimeClient,
    body: &Value,
    on_progress: Option<ProgressFn>,
) -> Result<ConverseSummary, WireError> {
    if let Some(on_progress) = on_progress {
        match client.converse_stream(body) {
            Ok(stream) => return consume_aux_stream(&stream, on_progress),
            Err(error) => {
                // Only a dispatch-time refusal of streaming may downgrade: never replay a partially
                // consumed stream or turn a missing messageStop into a summary.
                if !(is_streaming_access_denied_error(&error)
                    || is_streaming_unsupported_error(&error))
                {
                    return Err(error);
                }
            }
        }
        // Outside the handler: a stop raised here must not chain the refusal (with its HTTP 400) as
        // context. The refusal is a provider answer; this raises if the host cancelled or expired.
        on_progress(false)?;
    }
    Ok(normalize_converse_response(&client.converse(body)?))
}

/// `call_converse`: auxiliary Converse call into the OpenAI-compatible summary. With
/// `on_progress` it aggregates `ConverseStream` and reports each frame (`true` for a nonempty
/// delta); a dispatch-time refusal of the stream itself (IAM denial, a model that cannot stream)
/// falls back to `Converse` on the same client, after one more `on_progress(false)` so a host that
/// stopped waiting starts no new request. `read_timeout` selects the client's idle budget. Retries
/// once without a rejected cachePoint placement or replayed redacted reasoning; evicts the cached
/// client on stale-connection errors.
///
/// # Errors
///
/// The request's own error after the recoveries above.
pub fn call_converse(
    harness: &Harness,
    region: &str,
    model: &str,
    messages: &[Value],
    read_timeout: Option<TimeoutValue>,
    on_progress: Option<ProgressFn>,
) -> Result<ConverseSummary, WireError> {
    let client = get_bedrock_runtime_client(harness, region, Some(model), None, read_timeout);
    let body = build_converse_kwargs(model, &tool_history_for_request(messages, false), &[], None);
    match send_converse(&client, &body, on_progress) {
        Ok(summary) => Ok(summary),
        Err(error) => {
            let retry_body = recover_from_cache_point_rejection(&error, &body)
                .or_else(|| recover_from_redacted_reasoning_rejection(&error, &body));
            if let Some(retry_body) = retry_body {
                return send_converse(&client, &retry_body, on_progress);
            }
            if is_stale_connection_error(&error) {
                invalidate_runtime_client(harness, region);
            }
            Err(error)
        }
    }
}

/// `_BedrockCompletionsAdapter.create`: translates `chat.completions.create(**kwargs)` into
/// Bedrock Converse. The summary's own idle budget replaces chat's 60 s SDK default and streams;
/// passed as-is, so a [`TimeoutValue::Floor`] (only the floor chose it) still yields to a longer
/// `providers.bedrock` timeout. A non-streamed Converse reports progress only on return, so TTFP
/// reflects real Bedrock latency.
///
/// # Errors
///
/// Whatever `call_converse` raises.
pub fn bedrock_adapter_create(
    harness: &Harness,
    region: &str,
    model: &str,
    messages: &[Value],
    timeout: Option<TimeoutValue>,
    task: Option<&str>,
) -> Result<ConverseSummary, WireError> {
    let summary = task == Some("compression");
    let budget = if summary {
        timeout.filter(|timeout| timeout.seconds() > 0.0)
    } else {
        None
    };
    let on_progress = if summary || aux_progress_active() {
        Some(bedrock_aux_progress as ProgressFn)
    } else {
        None
    };
    let response = call_converse(harness, region, model, messages, budget, on_progress)?;
    notify_provider_response();
    Ok(response)
}

// --- Aux hooks and the host deadline ------------------------------------------------------------------

/// A forward-progress or timing hook.
pub type ProgressHook = Arc<dyn Fn() + Send + Sync>;

/// An explicit host cancel source.
pub type CancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// The host's absolute `monotonic()` deadline, fixed or read live from a callable.
#[derive(Clone)]
pub enum DeadlineValue {
    /// A fixed deadline.
    Fixed(f64),
    /// Read live per check.
    Dynamic(Arc<dyn Fn() -> Option<f64> + Send + Sync>),
}

thread_local! {
    static PROGRESS_HOOK: RefCell<Option<ProgressHook>> = const { RefCell::new(None) };
    static TIMING_HOOK: RefCell<Option<ProgressHook>> = const { RefCell::new(None) };
    static STREAM_DEADLINE: RefCell<Option<DeadlineValue>> = const { RefCell::new(None) };
    static INTERRUPT_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static CANCEL_CHECK: RefCell<Option<CancelCheck>> = const { RefCell::new(None) };
}

/// Installed aux hooks, restored on drop (re-entrant-safe, like the upstream context managers).
pub struct AuxHooksGuard {
    progress: Option<ProgressHook>,
    timing: Option<ProgressHook>,
}

impl Drop for AuxHooksGuard {
    fn drop(&mut self) {
        PROGRESS_HOOK.with(|slot| {
            *slot.borrow_mut() = self.progress.take();
        });
        TIMING_HOOK.with(|slot| {
            *slot.borrow_mut() = self.timing.take();
        });
    }
}

/// Install the forward-progress and provider-response timing hooks (`None` clears a slot).
pub fn aux_hooks(progress: Option<ProgressHook>, timing: Option<ProgressHook>) -> AuxHooksGuard {
    let previous_progress =
        PROGRESS_HOOK.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), progress));
    let previous_timing =
        TIMING_HOOK.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), timing));
    AuxHooksGuard {
        progress: previous_progress,
        timing: previous_timing,
    }
}

/// The published host deadline, restored on drop.
pub struct DeadlineGuard(Option<DeadlineValue>);

impl Drop for DeadlineGuard {
    fn drop(&mut self) {
        STREAM_DEADLINE.with(|slot| {
            *slot.borrow_mut() = self.0.take();
        });
    }
}

/// `aux_stream_deadline`: publish the host's absolute `monotonic()` deadline to the stream
/// consumer. `None` is a passthrough (the previous deadline stays); re-entrant-safe. Without it a
/// provider worker streams to its own ceiling after the host stopped waiting, billing a summary
/// the commit fence refuses, one fresh orphan per turn.
pub fn aux_stream_deadline(deadline: Option<DeadlineValue>) -> DeadlineGuard {
    let previous = STREAM_DEADLINE.with(|slot| {
        let mut current = slot.borrow_mut();
        match deadline {
            Some(value) => current.replace(value),
            None => current.clone(),
        }
    });
    DeadlineGuard(previous)
}

/// `_current_aux_stream_deadline`: the waiting host's absolute deadline, if one is installed (read
/// live from a callable).
#[must_use]
pub fn current_aux_stream_deadline() -> Option<f64> {
    match STREAM_DEADLINE.with(|slot| slot.borrow().clone()) {
        Some(DeadlineValue::Fixed(deadline)) => Some(deadline),
        Some(DeadlineValue::Dynamic(source)) => source(),
        None => None,
    }
}

/// `_host_deadline_passed`: the waiting host stopped waiting, so no retry, repair or fallback may
/// start another billable request.
#[must_use]
pub fn host_deadline_passed() -> bool {
    current_aux_stream_deadline().is_some_and(|deadline| monotonic() >= deadline)
}

/// The interrupt-protection scope, restored on drop.
pub struct InterruptGuard {
    active: bool,
    cancel_check: Option<CancelCheck>,
}

impl Drop for InterruptGuard {
    fn drop(&mut self) {
        INTERRUPT_ACTIVE.with(|slot| slot.set(self.active));
        CANCEL_CHECK.with(|slot| {
            *slot.borrow_mut() = self.cancel_check.take();
        });
    }
}

/// `aux_interrupt_protection`: mark this thread's aux LLM call interrupt-protected
/// (re-entrant-safe). `cancel_check` keeps an explicit host hard-cancel path; nested scopes
/// inherit it.
pub fn aux_interrupt_protection(cancel_check: Option<CancelCheck>) -> InterruptGuard {
    let previous_active = INTERRUPT_ACTIVE.with(Cell::get);
    let previous_check = CANCEL_CHECK.with(|slot| {
        let mut current = slot.borrow_mut();
        let previous = current.clone();
        if cancel_check.is_some() {
            *current = cancel_check;
        }
        previous
    });
    INTERRUPT_ACTIVE.with(|slot| slot.set(true));
    InterruptGuard {
        active: previous_active,
        cancel_check: previous_check,
    }
}

/// `_capture_aux_cancel_check`: the current explicit-cancel source on the owning request thread.
#[must_use]
pub fn capture_aux_cancel_check() -> Option<CancelCheck> {
    CANCEL_CHECK.with(|slot| slot.borrow().clone())
}

/// `_aux_interrupt_cancel_requested`: whether an explicit host cancel overrides aux protection.
#[must_use]
pub fn aux_interrupt_cancel_requested() -> bool {
    capture_aux_cancel_check().is_some_and(|check| check())
}

fn notify_timing_response() {
    if let Some(hook) = TIMING_HOOK.with(|slot| slot.borrow().clone()) {
        hook();
    }
}

fn notify_progress() {
    if let Some(hook) = PROGRESS_HOOK.with(|slot| slot.borrow().clone()) {
        hook();
    }
}

fn notify_provider_response() {
    // Record a provider response or chunk, then preserve the liveness signal.
    notify_timing_response();
    notify_progress();
}

/// `_aux_progress_active`: whether a forward-progress hook is installed.
#[must_use]
pub fn aux_progress_active() -> bool {
    PROGRESS_HOOK.with(|slot| slot.borrow().is_some())
}

/// `_bedrock_aux_progress`: per ConverseStream frame, stop on host cancel or deadline, then tick
/// progress (content) or timing (framing).
///
/// # Errors
///
/// The host's cancellation or its elapsed deadline.
pub fn bedrock_aux_progress(has_content: bool) -> Result<(), WireError> {
    if aux_interrupt_cancel_requested() {
        return Err(WireError::Cancellation(
            "auxiliary request explicitly cancelled by host".to_owned(),
        ));
    }
    if host_deadline_passed() {
        return Err(WireError::Timeout(
            "Bedrock auxiliary stream timed out at the host compression deadline".to_owned(),
        ));
    }
    if has_content {
        notify_provider_response();
    } else {
        notify_timing_response();
    }
    Ok(())
}

#[derive(Clone, Default)]
struct WorkerHooks {
    progress: Option<ProgressHook>,
    timing: Option<ProgressHook>,
    deadline: Option<DeadlineValue>,
    protected: bool,
}

struct WorkerHooksGuard {
    progress: Option<ProgressHook>,
    timing: Option<ProgressHook>,
    deadline: Option<DeadlineValue>,
    active: bool,
    cancel_check: Option<CancelCheck>,
}

impl Drop for WorkerHooksGuard {
    fn drop(&mut self) {
        PROGRESS_HOOK.with(|slot| {
            *slot.borrow_mut() = self.progress.take();
        });
        TIMING_HOOK.with(|slot| {
            *slot.borrow_mut() = self.timing.take();
        });
        STREAM_DEADLINE.with(|slot| {
            *slot.borrow_mut() = self.deadline.take();
        });
        INTERRUPT_ACTIVE.with(|slot| slot.set(self.active));
        CANCEL_CHECK.with(|slot| {
            *slot.borrow_mut() = self.cancel_check.take();
        });
    }
}

impl WorkerHooks {
    fn capture() -> Self {
        Self {
            progress: PROGRESS_HOOK.with(|slot| slot.borrow().clone()),
            timing: TIMING_HOOK.with(|slot| slot.borrow().clone()),
            deadline: STREAM_DEADLINE.with(|slot| slot.borrow().clone()),
            protected: INTERRUPT_ACTIVE.with(Cell::get),
        }
    }

    fn install(&self, cancel_check: Option<CancelCheck>) -> WorkerHooksGuard {
        WorkerHooksGuard {
            progress: PROGRESS_HOOK
                .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), self.progress.clone())),
            timing: TIMING_HOOK
                .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), self.timing.clone())),
            deadline: STREAM_DEADLINE
                .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), self.deadline.clone())),
            active: {
                let previous = INTERRUPT_ACTIVE.with(Cell::get);
                INTERRUPT_ACTIVE.with(|slot| slot.set(self.protected));
                previous
            },
            cancel_check: CANCEL_CHECK.with(|slot| {
                let mut current = slot.borrow_mut();
                let previous = current.clone();
                if cancel_check.is_some() {
                    *current = cancel_check;
                }
                previous
            }),
        }
    }
}

/// `_bind_aux_worker_hooks`: carry this thread's aux hooks and host deadline to `call` on a
/// worker. ContextVars cross a thread hop (`copy_context`, `asyncio.to_thread`); these
/// thread-locals do not.
pub fn bind_aux_worker_hooks<T>(
    call: impl FnOnce() -> T + Send + 'static,
    cancel_check: Option<CancelCheck>,
) -> impl FnOnce() -> T + Send + 'static {
    let hooks = WorkerHooks::capture();
    move || {
        let _guard = hooks.install(cancel_check);
        call()
    }
}

// --- The recovery ladder ------------------------------------------------------------------------------

/// The kind of provider request a ladder asks its driver to perform (`_LadderStep.kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LadderStepKind {
    /// The primary (client, kwargs) request.
    Call,
    /// A same-provider retry after a credential refresh or repair.
    RetrySameProvider,
    /// One candidate of the provider fallback walk.
    Fallback,
    /// A candidate the route refused before delivery.
    RefusedFallback,
    /// A backoff sleep, not a request.
    Wait,
}

/// A provider request the ladder asks its driver to perform.
#[derive(Debug, Clone, PartialEq)]
pub struct LadderStep {
    /// The step kind.
    pub kind: LadderStepKind,
    /// The step argument: the request index the generator assigned (the fallback chain position
    /// for a [`LadderStepKind::Fallback`]).
    pub index: usize,
    /// The step argument for a [`LadderStepKind::Wait`]: the backoff duration.
    pub seconds: f64,
}

impl LadderStep {
    /// A request step.
    #[must_use]
    pub fn request(kind: LadderStepKind, index: usize) -> Self {
        Self {
            kind,
            index,
            seconds: 0.0,
        }
    }

    /// A wait step.
    #[must_use]
    pub fn wait(seconds: f64) -> Self {
        Self {
            kind: LadderStepKind::Wait,
            index: 0,
            seconds,
        }
    }

    /// Whether the step is a wait (never a request).
    #[must_use]
    pub fn is_wait(&self) -> bool {
        self.kind == LadderStepKind::Wait
    }

    /// The step's kind name, as `_LadderStep.kind` spells it.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            LadderStepKind::Call => "call",
            LadderStepKind::RetrySameProvider => "retry_same_provider",
            LadderStepKind::Fallback => "fallback",
            LadderStepKind::RefusedFallback => "refused_fallback",
            LadderStepKind::Wait => "wait",
        }
    }
}

/// What a resumed ladder generator produced: the next step, or its return value
/// (`StopIteration.value`).
#[derive(Debug, Clone, PartialEq)]
pub enum LadderYield<V> {
    /// The next step to perform.
    Step(LadderStep),
    /// The generator returned.
    Return(Option<V>),
}

/// A ladder generator: the Python generator protocol the drivers run (`send`, `throw`, `close`).
pub trait LadderGenerator<V> {
    /// `ladder.send(value)`: resume after the previous step's result.
    ///
    /// # Errors
    ///
    /// An exception the generator raised instead of yielding (its final `raise`).
    fn send(&mut self, value: Option<V>) -> Result<LadderYield<V>, WireError>;

    /// `ladder.throw(exc)`: raise into the generator at its yield point.
    ///
    /// # Errors
    ///
    /// An exception the generator did not handle, propagating out of it.
    fn throw(&mut self, error: WireError) -> Result<LadderYield<V>, WireError>;

    /// `ladder.close()`: abandon the ladder; its cleanup runs.
    fn close(&mut self);
}

/// `_stop_abandoned_ladder`: before each recovery request, once the host's deadline passed, the
/// last failure (else a timeout) surfaces and the ladder is closed.
fn stop_abandoned_ladder<V>(
    ladder: &mut dyn LadderGenerator<V>,
    failed: Option<&WireError>,
) -> WireError {
    ladder.close();
    failed.cloned().unwrap_or_else(|| {
        WireError::Timeout("auxiliary recovery stopped: the host deadline timed out".to_owned())
    })
}

/// `_drive_ladder`: run a ladder generator, feeding each step's result (or exception) back in; a
/// `wait` step sleeps. Once the host's deadline passed, no further request step is performed.
///
/// # Errors
///
/// The ladder's own error, or the host-deadline stop.
pub fn drive_ladder<V>(
    ladder: &mut impl LadderGenerator<V>,
    perform: &mut dyn FnMut(&LadderStep) -> Result<Option<V>, WireError>,
    wait: &mut dyn FnMut(f64),
) -> Result<V, WireError> {
    enum Resume<V> {
        Send(Option<V>),
        Throw(WireError),
    }
    let mut resume = Resume::Send(None);
    let mut failed: Option<WireError> = None;
    loop {
        let yielded = match resume {
            Resume::Send(value) => ladder.send(value)?,
            Resume::Throw(error) => ladder.throw(error)?,
        };
        let step = match yielded {
            LadderYield::Return(value) => {
                return value.ok_or_else(|| {
                    WireError::Runtime("the ladder returned no response".to_owned())
                });
            }
            LadderYield::Step(step) => step,
        };
        if !step.is_wait() && host_deadline_passed() {
            return Err(stop_abandoned_ladder(ladder, failed.as_ref()));
        }
        resume = if step.is_wait() {
            wait(step.seconds);
            Resume::Send(None)
        } else {
            match perform(&step) {
                Ok(value) => Resume::Send(value),
                Err(error) => {
                    failed = Some(error.clone());
                    Resume::Throw(error)
                }
            }
        };
    }
}

/// `_drive_ladder_async`: async twin of [`drive_ladder`] (its `perform` is awaited and its `wait`
/// sleeps asynchronously upstream; on this in-process surface both behave identically). It runs
/// its own driver loop rather than delegating, so a regression in either driver fails the suite
/// independently.
///
/// # Errors
///
/// The ladder's own error, or the host-deadline stop.
pub fn drive_ladder_async<V>(
    ladder: &mut impl LadderGenerator<V>,
    perform: &mut dyn FnMut(&LadderStep) -> Result<Option<V>, WireError>,
    wait: &mut dyn FnMut(f64),
) -> Result<V, WireError> {
    enum Resume<V> {
        Send(Option<V>),
        Throw(WireError),
    }
    let mut resume = Resume::Send(None);
    let mut failed: Option<WireError> = None;
    loop {
        let yielded = match resume {
            Resume::Send(value) => ladder.send(value)?,
            Resume::Throw(error) => ladder.throw(error)?,
        };
        let step = match yielded {
            LadderYield::Return(value) => {
                return value.ok_or_else(|| {
                    WireError::Runtime("the ladder returned no response".to_owned())
                });
            }
            LadderYield::Step(step) => step,
        };
        if !step.is_wait() && host_deadline_passed() {
            return Err(stop_abandoned_ladder(ladder, failed.as_ref()));
        }
        resume = if step.is_wait() {
            wait(step.seconds);
            Resume::Send(None)
        } else {
            match perform(&step) {
                Ok(value) => Resume::Send(value),
                Err(error) => {
                    failed = Some(error.clone());
                    Resume::Throw(error)
                }
            }
        };
    }
}

/// One auxiliary call's resolved plan, shared by the ladder and its performer.
struct AuxCallPlan {
    harness: Arc<Harness>,
    task: String,
    route: ResolvedRoute,
    effective_timeout: TimeoutValue,
    /// The caller's own per-call timeout, if any: a fallback candidate without an entry timeout
    /// resolves the task deadline from it, never a stand-in entry's timeout.
    caller_timeout: Option<f64>,
    messages: Vec<Value>,
    async_mode: bool,
}

impl AuxCallPlan {
    /// The concrete backend the failure came from, not the route label.
    fn classification_provider(&self) -> String {
        fallback_provider_from_label(&self.route.request_provider)
    }
}

/// The recovery-ladder generator: parameter strips, then credential rungs (neither matches these
/// transport faults), then the provider fallback walk over the configured chain. Raises the
/// narrowed error when exhausted (after evicting a connection-poisoned client).
struct RecoveryLadder {
    plan: Arc<AuxCallPlan>,
    first_err: Failure,
    failed_model: Option<String>,
    tried_lanes: BTreeSet<(String, String)>,
    stage: RecoveryStage,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecoveryStage {
    /// Entering: check the host deadline, run the rungs, start the fallback walk.
    Start,
    /// A fallback candidate request is outstanding.
    FallbackOutstanding,
    /// The ladder finished or was closed.
    Closed,
}

impl RecoveryLadder {
    fn new(plan: Arc<AuxCallPlan>, first_err: Failure) -> Self {
        Self {
            plan,
            first_err,
            failed_model: None,
            tried_lanes: BTreeSet::new(),
            stage: RecoveryStage::Start,
        }
    }

    fn start_walk(&mut self) -> Result<LadderYield<ConverseSummary>, WireError> {
        // For example a summary stream stopped at the host deadline: surface it, send nothing.
        if host_deadline_passed() {
            self.stage = RecoveryStage::Closed;
            return Err(self.first_err.error.clone());
        }
        // Parameter rungs: no request-shape rung matches these transport faults, so the failure
        // narrows to itself. Credential rungs: none of these verdicts rotate a credential.
        let Some(reason) = fallback_label(&self.first_err, false) else {
            return self.exhaust();
        };
        self.failed_model = if reason == "auth error" || reason == "payment error" {
            None
        } else {
            Some(self.plan.route.final_model.clone())
        };
        self.next_fallback_step()
    }

    fn next_fallback_step(&mut self) -> Result<LadderYield<ConverseSummary>, WireError> {
        let chain = self
            .plan
            .harness
            .task_config(&self.plan.task)
            .fallback_chain;
        let next = chain.iter().enumerate().find(|(_, entry)| {
            self.failed_model
                .as_ref()
                .is_none_or(|failed| entry.model != *failed)
                && !self
                    .tried_lanes
                    .contains(&(entry.provider.clone(), entry.model.clone()))
        });
        match next {
            Some((index, entry)) => {
                self.tried_lanes
                    .insert((entry.provider.clone(), entry.model.clone()));
                self.stage = RecoveryStage::FallbackOutstanding;
                Ok(LadderYield::Step(LadderStep::request(
                    LadderStepKind::Fallback,
                    index,
                )))
            }
            None => self.exhaust(),
        }
    }

    fn after_declined_candidate(&mut self) -> Result<LadderYield<ConverseSummary>, WireError> {
        // The host stopped waiting: resolve, probe or send no further entry.
        if host_deadline_passed() {
            self.stage = RecoveryStage::Closed;
            return self.exhaust();
        }
        self.next_fallback_step()
    }

    fn exhaust(&mut self) -> Result<LadderYield<ConverseSummary>, WireError> {
        self.stage = RecoveryStage::Closed;
        // Reached only when no fallback answered. Connection/timeout errors poison the cached
        // client (closed transport, half-read stream): evict it so the next aux call rebuilds a
        // fresh one.
        if self.first_err.verdict.transport.is_some() {
            self.plan
                .harness
                .evict_aux_client(&self.plan.route.request_provider);
        }
        Err(self.first_err.error.clone())
    }
}

impl LadderGenerator<ConverseSummary> for RecoveryLadder {
    fn send(
        &mut self,
        value: Option<ConverseSummary>,
    ) -> Result<LadderYield<ConverseSummary>, WireError> {
        let stage = self.stage;
        match (stage, value) {
            (RecoveryStage::Closed, _) => Err(WireError::Runtime(
                "the recovery ladder resumed after it finished".to_owned(),
            )),
            (RecoveryStage::FallbackOutstanding, Some(response)) => {
                self.stage = RecoveryStage::Closed;
                Ok(LadderYield::Return(Some(response)))
            }
            (RecoveryStage::FallbackOutstanding, None) => self.after_declined_candidate(),
            (RecoveryStage::Start, _) => self.start_walk(),
        }
    }

    fn throw(&mut self, error: WireError) -> Result<LadderYield<ConverseSummary>, WireError> {
        // A candidate's failure propagates out of the fallback walk, and with it out of the ladder.
        self.stage = RecoveryStage::Closed;
        Err(error)
    }

    fn close(&mut self) {
        self.stage = RecoveryStage::Closed;
    }
}

fn run_request(
    create: impl FnOnce() -> Result<ConverseSummary, WireError> + Send + 'static,
    async_mode: bool,
) -> Result<ConverseSummary, WireError> {
    if !async_mode {
        return create();
    }
    // `asyncio.to_thread` under `_bind_aux_worker_hooks`: the hooks and the host deadline cross to
    // the worker (`AsyncBedrockAuxiliaryClient._BIND_WORKER_HOOKS`).
    let call = bind_aux_worker_hooks(create, capture_aux_cancel_check());
    match thread::spawn(call).join() {
        Ok(result) => result,
        Err(_) => Err(WireError::Runtime(
            "the auxiliary request worker failed".to_owned(),
        )),
    }
}

/// `_create_with_progress`: one provider request; the async route hops to a worker thread.
fn create_with_progress(plan: &AuxCallPlan) -> Result<ConverseSummary, WireError> {
    let harness = Arc::clone(&plan.harness);
    match &plan.route.client {
        AuxClient::Bedrock { region } => {
            let region = region.clone();
            let model = plan.route.final_model.clone();
            let messages = plan.messages.clone();
            let task = plan.task.clone();
            let timeout = plan.effective_timeout;
            let create = move || {
                bedrock_adapter_create(
                    &harness,
                    &region,
                    &model,
                    &messages,
                    Some(timeout),
                    Some(&task),
                )
            };
            run_request(create, plan.async_mode)
        }
        AuxClient::Custom { base_url, model } => {
            let model = model.clone();
            let request = format!("POST {base_url}/chat/completions model={model}");
            if let Some(server) = plan.harness.fake_server(base_url) {
                server.record_request(request);
            }
            Ok(ConverseSummary {
                content: "ok".to_owned(),
                stop_reason: "end_turn".to_owned(),
                ..ConverseSummary::default()
            })
        }
    }
}

/// `_call_fallback_candidate_sync`: call one fallback candidate. A configured-chain candidate with
/// its own `timeout` entry gets that instead of the task-level deadline; one without resolves the
/// task deadline afresh (the caller's timeout, else the task config with its floor) and never
/// inherits the stand-in entry timeout the first request may have run under. One candidate
/// attempt: the candidate's own retry ladder is outside this surface.
fn call_fallback_candidate(
    plan: &AuxCallPlan,
    entry: &FallbackEntry,
) -> Result<ConverseSummary, WireError> {
    let timeout = match entry.timeout.filter(|timeout| *timeout > 0.0) {
        Some(timeout) => TimeoutValue::Exact(timeout),
        None => effective_aux_timeout(&plan.harness, &plan.task, plan.caller_timeout),
    };
    match client_for_entry(&plan.harness, entry) {
        AuxClient::Bedrock { region } => {
            let harness = Arc::clone(&plan.harness);
            let model = entry.model.clone();
            let messages = plan.messages.clone();
            let task = plan.task.clone();
            let create = move || {
                bedrock_adapter_create(
                    &harness,
                    &region,
                    &model,
                    &messages,
                    Some(timeout),
                    Some(&task),
                )
            };
            run_request(create, plan.async_mode)
        }
        AuxClient::Custom { base_url, model } => {
            let request = format!("POST {base_url}/chat/completions model={model}");
            if let Some(server) = plan.harness.fake_server(&base_url) {
                server.record_request(request);
            }
            Ok(ConverseSummary {
                content: "ok".to_owned(),
                stop_reason: "end_turn".to_owned(),
                ..ConverseSummary::default()
            })
        }
    }
}

/// `call_llm`: the centralized auxiliary call; resolve provider and model, build the request with
/// the effective timeout, then run the bounded same-provider retry and the recovery ladder.
///
/// # Errors
///
/// The narrowed error of the last failed attempt, or the host-deadline stop.
pub fn call_llm(
    harness: &Arc<Harness>,
    task: &str,
    messages: &[Value],
    timeout: Option<f64>,
) -> Result<ConverseSummary, WireError> {
    call_llm_impl(harness, task, messages, timeout, false)
}

/// `async_call_llm`: the async twin. Each request hops to a worker thread with the caller's hooks
/// and host deadline bound, so the host sees progress while the summary streams.
///
/// # Errors
///
/// The narrowed error of the last failed attempt, or the host-deadline stop.
pub fn async_call_llm(
    harness: &Arc<Harness>,
    task: &str,
    messages: &[Value],
    timeout: Option<f64>,
) -> Result<ConverseSummary, WireError> {
    call_llm_impl(harness, task, messages, timeout, true)
}

fn call_llm_impl(
    harness: &Arc<Harness>,
    task: &str,
    messages: &[Value],
    timeout: Option<f64>,
    async_mode: bool,
) -> Result<ConverseSummary, WireError> {
    let route = resolve_call_client(harness, task);
    let effective_timeout =
        prepare_effective_timeout(harness, task, &route.request_provider, timeout);
    let plan = Arc::new(AuxCallPlan {
        harness: Arc::clone(harness),
        task: task.to_owned(),
        route,
        effective_timeout,
        caller_timeout: timeout,
        messages: messages.to_vec(),
        async_mode,
    });
    let provider = plan.classification_provider();
    let mut failure = match create_with_progress(&plan) {
        Ok(response) => return Ok(response),
        Err(error) => classify_failure(error, &provider),
    };
    // Bounded same-provider retry (backoff, `auxiliary.transient_retries`) for transient blips
    // before fallback: a dropped connection shouldn't abandon a healthy provider.
    if should_retry_same_provider(task, &failure) {
        let retries = transient_retry_count(harness);
        let mut backoff = TRANSIENT_RETRY_BACKOFF_BASE;
        for _attempt in 1..=retries {
            thread::sleep(Duration::from_secs_f64(backoff));
            backoff = (backoff * 2.0).min(8.0);
            // The host stopped waiting during the backoff: the ladder surfaces it.
            if host_deadline_passed() {
                break;
            }
            match create_with_progress(&plan) {
                Ok(response) => return Ok(response),
                Err(error) => failure = classify_failure(error, &provider),
            }
            // Later attempts honor the same rule as the first: a full-budget timeout on a
            // critical-path task stops the retries and goes to the ladder's fallback walk.
            if !should_retry_same_provider(task, &failure) {
                break;
            }
        }
    }
    let mut ladder = RecoveryLadder::new(Arc::clone(&plan), failure);
    let mut perform = |step: &LadderStep| -> Result<Option<ConverseSummary>, WireError> {
        match step.kind {
            LadderStepKind::Call | LadderStepKind::RetrySameProvider => {
                create_with_progress(&plan).map(Some)
            }
            LadderStepKind::Fallback => {
                let entry = plan
                    .harness
                    .task_config(&plan.task)
                    .fallback_chain
                    .get(step.index)
                    .cloned()
                    .ok_or_else(|| {
                        WireError::Runtime("the fallback step names no configured entry".to_owned())
                    })?;
                call_fallback_candidate(&plan, &entry).map(Some)
            }
            LadderStepKind::RefusedFallback | LadderStepKind::Wait => Err(WireError::Runtime(
                "the recovery ladder yielded a step its driver cannot perform".to_owned(),
            )),
        }
    };
    let mut wait = |seconds: f64| thread::sleep(Duration::from_secs_f64(seconds));
    drive_ladder(&mut ladder, &mut perform, &mut wait)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value,
    clippy::too_many_lines
)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;

    const REGION: &str = "us-east-1";
    const NOVA: &str = "us.amazon.nova-pro-v1:0";
    const LLAMA: &str = "us.meta.llama4-maverick-17b-instruct-v1:0"; // the configured fallback model
    const RUNTIME_URL: &str = "https://bedrock-runtime.us-east-1.amazonaws.com";

    const CANNOT_STREAM_MESSAGES: [&str; 4] = [
        "The model is unsupported for streaming.",
        "This model doesn't support the ConverseStream operation in streaming mode.",
        "This model does not support streaming.",
        "Streaming is not supported for this inference profile.",
    ];
    // Rejections that must surface: the operation name in str(exc) says ConverseStream for all of
    // them.
    const OTHER_REJECTION_MESSAGES: [&str; 3] = [
        "malformed input request: #/messages/0: extraneous key [foo] is not permitted",
        "The model doesn't support the temperature field.",
        "The provided model identifier is invalid.",
    ];

    fn messages() -> Vec<Value> {
        vec![json!({"role": "user", "content": "summarize"})]
    }

    /// The fixture env: AWS credentials resolve for bedrock; DEEPSEEK_API_KEY stays unset.
    fn wire_harness() -> Harness {
        Harness::new()
    }

    fn stream_denied_response() -> Value {
        json!({
            "Error": {
                "Code": "AccessDeniedException",
                "Message": "User is not authorized to perform: bedrock:InvokeModelWithResponseStream",
            }
        })
    }

    fn validation_answer(message: &str) -> WireAnswer {
        WireAnswer::Json(json!({"Error": {"Code": "ValidationException", "Message": message}}))
    }

    fn stream_denied_answer() -> WireAnswer {
        WireAnswer::Json(stream_denied_response())
    }

    fn complete_responder() -> Responder {
        Arc::new(|_, _| (200, WireAnswer::Json(complete_response())))
    }

    fn complete_stream_responder() -> Responder {
        Arc::new(|_, _| {
            (
                200,
                WireAnswer::Stream(FakeStream::new(summary_events(), None)),
            )
        })
    }

    fn stream_responder(stream: &FakeStream) -> Responder {
        let stream = stream.clone();
        Arc::new(move |_, _| (200, WireAnswer::Stream(stream.clone())))
    }

    /// Answers `Converse` with the complete body and `ConverseStream` with a fresh stream built per
    /// call by `stream_of(model_id)`.
    fn converse_or_stream(
        stream_of: impl Fn(&str) -> Vec<StreamEvent> + Send + Sync + 'static,
    ) -> Responder {
        Arc::new(move |op: &str, model_id: &str| {
            if op == "Converse" {
                (200, WireAnswer::Json(complete_response()))
            } else {
                (
                    200,
                    WireAnswer::Stream(FakeStream::new(stream_of(model_id), None)),
                )
            }
        })
    }

    fn frame_events(frames: &[Value]) -> Vec<StreamEvent> {
        frames.iter().cloned().map(StreamEvent::Frame).collect()
    }

    fn summary_frames() -> Vec<Value> {
        vec![
            json!({"messageStart": {"role": "assistant"}}),
            json!({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "summary"}}}),
            json!({"contentBlockStop": {"contentBlockIndex": 0}}),
            json!({"messageStop": {"stopReason": "end_turn"}}),
        ]
    }

    fn summary_events() -> Vec<StreamEvent> {
        frame_events(&summary_frames())
    }

    /// The exception botocore's EventStream raises for a ConverseStream fault frame (no HTTP
    /// status).
    fn fault_frame(code: &str) -> StreamEvent {
        StreamEvent::Fault(WireError::EventStream {
            operation: "ConverseStream".to_owned(),
            code: code.to_owned(),
            message: "upstream blip".to_owned(),
        })
    }

    fn step_kind(name: &str) -> LadderStepKind {
        match name {
            "call" => LadderStepKind::Call,
            "retry_same_provider" => LadderStepKind::RetrySameProvider,
            "fallback" => LadderStepKind::Fallback,
            "refused_fallback" => LadderStepKind::RefusedFallback,
            _ => LadderStepKind::Wait,
        }
    }

    /// Install a real config routing compression and titles to Bedrock (plus the overrides).
    fn write_config(
        harness: &Harness,
        transient_retries: Option<u32>,
        compression: TaskConfig,
        provider_request_timeout: Option<f64>,
        model_timeout: Option<f64>,
    ) {
        harness.set_transient_retries(transient_retries.unwrap_or(2));
        harness.set_task_config("compression", compression);
        harness.set_provider_request_timeout(provider_request_timeout);
        harness.set_model_timeout(NOVA, model_timeout);
    }

    fn default_compression() -> TaskConfig {
        TaskConfig {
            provider: "bedrock".to_owned(),
            model: NOVA.to_owned(),
            ..TaskConfig::default()
        }
    }

    /// `auxiliary.transient_retries` plus a configured Bedrock fallback chain serving `LLAMA`, whose
    /// model timeout (810 s) the entry keeps.
    fn fallback_config(harness: &Harness, retries: u32) {
        harness.set_transient_retries(retries);
        harness.set_task_fallback_chain(
            "compression",
            vec![FallbackEntry {
                provider: "bedrock".to_owned(),
                model: LLAMA.to_owned(),
                timeout: None,
                base_url: None,
                has_credentials: true,
            }],
        );
        harness.set_model_timeout(LLAMA, Some(810.0));
    }

    /// A credential-less deepseek primary standing behind a configured Bedrock fallback entry.
    fn credentialless_config(harness: &Harness, task_timeout: Option<f64>) {
        harness.set_credentials("deepseek", false);
        harness.set_task_config(
            "compression",
            TaskConfig {
                provider: "deepseek".to_owned(),
                model: "deepseek-chat".to_owned(),
                timeout: task_timeout,
                fallback_chain: vec![FallbackEntry {
                    provider: "bedrock".to_owned(),
                    model: LLAMA.to_owned(),
                    timeout: Some(810.0),
                    base_url: None,
                    has_credentials: true,
                }],
            },
        );
    }

    // --- stream frames ------------------------------------------------------------------------------

    const REASONING_CASES: &[&[&str]] = &[&[], &[""], &["a"], &["a", ""], &["a", "b", "c"]];
    const TEXT_CASES: &[&[&str]] = &[
        &["x"],
        &[""],
        &["a", ""],
        &["", "b"],
        &["a", "b", "c", "d", "e", "f"],
        &[" ", "xyz"],
    ];

    /// A ConverseStream for one summary: optional reasoning block, a text block whose deltas may be
    /// empty, then messageStop (unless incomplete) and usage.
    #[derive(Debug)]
    struct FrameCase {
        events: Vec<Value>,
        content: Vec<bool>,
        text: String,
        complete: bool,
    }

    fn frame_case(reasoning: &[&str], texts: &[&str], complete: bool) -> FrameCase {
        let mut events = vec![json!({"messageStart": {"role": "assistant"}})];
        for text in reasoning {
            events.push(json!({
                "contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": text}}}
            }));
        }
        if !reasoning.is_empty() {
            events.push(json!({"contentBlockStop": {"contentBlockIndex": 0}}));
        }
        for text in texts {
            events.push(json!({
                "contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": text}}
            }));
        }
        events.push(json!({"contentBlockStop": {"contentBlockIndex": 1}}));
        if complete {
            events.push(json!({"messageStop": {"stopReason": "end_turn"}}));
        }
        events.push(json!({"metadata": {"usage": {"inputTokens": 100, "outputTokens": 5}}}));
        let content = events
            .iter()
            .map(|event| {
                let delta = event
                    .get("contentBlockDelta")
                    .and_then(|delta| delta.get("delta"));
                let nonempty = |value: Option<&Value>| {
                    value
                        .and_then(Value::as_str)
                        .is_some_and(|text| !text.is_empty())
                };
                nonempty(delta.and_then(|delta| delta.get("text")))
                    || nonempty(
                        delta
                            .and_then(|delta| delta.get("reasoningContent"))
                            .and_then(|reasoning| reasoning.get("text")),
                    )
            })
            .collect();
        FrameCase {
            events,
            content,
            text: texts.concat(),
            complete,
        }
    }

    fn all_frame_cases() -> Vec<FrameCase> {
        REASONING_CASES
            .iter()
            .flat_map(|reasoning| {
                TEXT_CASES.iter().flat_map(move |texts| {
                    [
                        frame_case(reasoning, texts, true),
                        frame_case(reasoning, texts, false),
                    ]
                })
            })
            .collect()
    }

    fn complete_frame_cases() -> Vec<FrameCase> {
        REASONING_CASES
            .iter()
            .flat_map(|reasoning| {
                TEXT_CASES
                    .iter()
                    .map(move |texts| frame_case(reasoning, texts, true))
            })
            .collect()
    }

    /// Real aux hooks: forward progress and provider-response timing, with the ticking thread.
    #[derive(Clone, Default)]
    struct Ticks {
        state: Arc<Mutex<TicksState>>,
    }

    #[derive(Default)]
    struct TicksState {
        progress: Vec<thread::ThreadId>,
        timing: Vec<thread::ThreadId>,
    }

    impl Ticks {
        fn new() -> Self {
            Self::default()
        }

        fn scope(&self) -> AuxHooksGuard {
            let progress_state = Arc::clone(&self.state);
            let timing_state = Arc::clone(&self.state);
            aux_hooks(
                Some(Arc::new(move || {
                    lock(&progress_state).progress.push(thread::current().id());
                })),
                Some(Arc::new(move || {
                    lock(&timing_state).timing.push(thread::current().id());
                })),
            )
        }

        fn progress_len(&self) -> usize {
            lock(&self.state).progress.len()
        }

        fn timing_len(&self) -> usize {
            lock(&self.state).timing.len()
        }

        fn progress(&self) -> Vec<thread::ThreadId> {
            lock(&self.state).progress.clone()
        }
    }

    fn content_count(content: &[bool]) -> usize {
        content.iter().filter(|&&content| content).count()
    }

    // --- properties ---------------------------------------------------------------------------------

    #[test]
    fn stream_progress_ticks_only_for_content_and_before_completion() {
        for case in all_frame_cases() {
            let harness = wire_harness();
            let ticks = Ticks::new();
            let seen_at_pull: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
            let seen = Arc::clone(&seen_at_pull);
            let ticks_for_pull = ticks.clone();
            let stream = FakeStream::new(
                frame_events(&case.events),
                Some(Arc::new(move |_pulled: usize| {
                    lock(&seen).push(ticks_for_pull.progress_len());
                })),
            );
            harness.wire_reset(stream_responder(&stream));
            let hooks = ticks.scope();
            let result = call_converse(
                &harness,
                REGION,
                NOVA,
                &messages(),
                Some(TimeoutValue::Exact(300.0)),
                Some(bedrock_aux_progress),
            );
            drop(hooks);
            if case.complete {
                let reply = result.unwrap();
                assert_eq!(reply.content, case.text, "{case:?}");
            } else {
                // An interrupted transfer the ladder recovers.
                let error = result.unwrap_err();
                assert!(
                    matches!(
                        &error,
                        WireError::Connection { cause: Some(cause), .. }
                            if matches!(**cause, WireError::EmptyStream { .. })
                    ),
                    "{error:?}"
                );
            }
            assert_eq!(harness.wire().ops(), vec![("ConverseStream", 300.0)]);
            let expected: Vec<usize> = (0..case.events.len())
                .map(|index| content_count(&case.content[..index]))
                .collect();
            assert_eq!(lock(&seen_at_pull).as_slice(), expected.as_slice()); // progress precedes completion
            assert_eq!(ticks.progress_len(), content_count(&case.content));
            assert_eq!(ticks.timing_len(), case.events.len());
            assert!(stream.closed());
            assert_eq!(stream.pulled(), case.events.len());
        }
    }

    fn assert_host_deadline_stop(case: &FrameCase, stop_at: usize, mode: &str) {
        let harness = wire_harness();
        let stream = FakeStream::new(frame_events(&case.events), None);
        harness.wire_reset(stream_responder(&stream));
        let ticks = Ticks::new();
        let pulled_for_check = stream.clone();
        let expired: Arc<dyn Fn() -> bool + Send + Sync> =
            Arc::new(move || pulled_for_check.pulled() > stop_at);
        let hooks = ticks.scope();
        let deadline_guard = if mode == "deadline" {
            let expired = Arc::clone(&expired);
            aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(move || {
                expired().then_some(0.0)
            }))))
        } else {
            aux_stream_deadline(None)
        };
        let interrupt_guard = if mode == "cancel" {
            aux_interrupt_protection(Some(Arc::clone(&expired)))
        } else {
            aux_interrupt_protection(None)
        };
        let result = call_converse(
            &harness,
            REGION,
            NOVA,
            &messages(),
            Some(TimeoutValue::Exact(300.0)),
            Some(bedrock_aux_progress),
        );
        drop(interrupt_guard);
        drop(deadline_guard);
        drop(hooks);
        let error = result.unwrap_err();
        if mode == "deadline" {
            assert!(matches!(error, WireError::Timeout(_)), "{error:?}");
        } else {
            assert!(matches!(error, WireError::Cancellation(_)), "{error:?}");
        }
        assert_eq!(stream.pulled(), stop_at + 1);
        assert!(stream.closed());
        assert_eq!(
            ticks.progress_len(),
            case.content
                .iter()
                .take(stop_at)
                .filter(|&&content| content)
                .count()
        );
    }

    #[test]
    fn host_deadline_or_cancel_stops_the_stream_at_that_frame() {
        for case in complete_frame_cases() {
            let len = case.events.len();
            let mut stop_points = vec![0, len / 2, len - 1];
            stop_points.dedup();
            for stop_at in stop_points {
                for mode in ["deadline", "cancel"] {
                    assert_host_deadline_stop(&case, stop_at, mode);
                }
            }
        }
    }

    #[test]
    fn compression_streams_on_its_own_read_budget() {
        for budget in [None, Some(1.0), Some(300.0), Some(450.0), Some(7200.0)] {
            for case in complete_frame_cases().into_iter().take(6) {
                let harness = Arc::new(wire_harness());
                let stream = FakeStream::new(frame_events(&case.events), None);
                harness.wire_reset(stream_responder(&stream));
                let ticks = Ticks::new();
                let hooks = ticks.scope();
                let response = call_llm(&harness, "compression", &messages(), budget).unwrap();
                drop(hooks);
                let expected = budget.unwrap_or(COMPRESSION_TIMEOUT_FLOOR_SECONDS);
                assert_eq!(
                    harness.wire().ops(),
                    vec![("ConverseStream", expected)],
                    "{budget:?} {case:?}"
                );
                let body = serde_json::to_string(&harness.wire().calls()[0].body).unwrap();
                assert!(!body.contains("timeout"), "{body}");
                assert_eq!(response.content, case.text);
                assert!(ticks.progress_len() >= content_count(&case.content));
                assert!(stream.closed());
                // The chat client keeps botocore's default: the budget is part of the cache key.
                let chat = get_bedrock_runtime_client(&harness, REGION, Some(NOVA), None, None);
                assert_eq!(chat.read_timeout, 60.0, "botocore's default read timeout");
            }
        }
    }

    #[test]
    fn stream_permission_denial_falls_back_to_converse_on_the_same_budget() {
        for budget in [Some(1.0), Some(300.0), Some(450.0), Some(7200.0)] {
            let harness = Arc::new(wire_harness());
            harness.wire_reset(Arc::new(|op: &str, _: &str| {
                if op == "ConverseStream" {
                    (400, stream_denied_answer())
                } else {
                    (200, WireAnswer::Json(complete_response()))
                }
            }));
            let response = call_llm(&harness, "compression", &messages(), budget).unwrap();
            assert_eq!(response.content, "complete");
            assert_eq!(
                harness.wire().ops(),
                vec![
                    ("ConverseStream", budget.unwrap()),
                    ("Converse", budget.unwrap())
                ]
            );
        }
    }

    // --- regressions --------------------------------------------------------------------------------

    #[test]
    fn async_compression_ticks_progress_from_the_worker_thread() {
        let harness = Arc::new(wire_harness());
        let events = vec![
            json!({"messageStart": {"role": "assistant"}}),
            json!({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hand"}}}),
            json!({"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "off"}}}),
            json!({"contentBlockStop": {"contentBlockIndex": 0}}),
            json!({"messageStop": {"stopReason": "end_turn"}}),
        ];
        let ticks = Ticks::new();
        let seen_at_pull: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&seen_at_pull);
        let ticks_for_pull = ticks.clone();
        let stream = FakeStream::new(
            frame_events(&events),
            Some(Arc::new(move |_pulled: usize| {
                lock(&seen).push(ticks_for_pull.progress_len());
            })),
        );
        harness.wire_reset(stream_responder(&stream));
        let hooks = ticks.scope();
        let response = async_call_llm(&harness, "compression", &messages(), Some(450.0)).unwrap();
        drop(hooks);
        assert_eq!(response.content, "handoff");
        assert_eq!(harness.wire().ops(), vec![("ConverseStream", 450.0)]);
        assert_eq!(lock(&seen_at_pull)[..4], [0, 0, 1, 2]);
        let caller = thread::current().id();
        assert_ne!(ticks.progress(), [] as [std::thread::ThreadId; 0]);
        assert!(!ticks.progress().contains(&caller));
    }

    #[test]
    fn non_summary_task_keeps_converse_on_the_model_budget() {
        // Only the summary route changes: another auxiliary task with no progress hook keeps one
        // Converse on the model or provider budget (botocore's default here), whatever timeout it
        // was given.
        let harness = Arc::new(wire_harness());
        harness.wire_reset(complete_responder());
        let response = call_llm(&harness, "title_generation", &messages(), Some(450.0)).unwrap();
        assert_eq!(response.content, "complete");
        assert_eq!(
            harness.wire().ops(),
            vec![("Converse", BOTOCORE_DEFAULT_READ_TIMEOUT)]
        );
    }

    #[test]
    fn other_stream_errors_never_fall_back_to_converse() {
        // Only the streaming-permission denial downgrades; any other dispatch error surfaces
        // unchanged.
        let harness = wire_harness();
        harness.wire_reset(Arc::new(|_: &str, _: &str| {
            (
                400,
                WireAnswer::Json(
                    json!({"Error": {"Code": "ThrottlingException", "Message": "slow down"}}),
                ),
            )
        }));
        let error = call_converse(
            &harness,
            REGION,
            NOVA,
            &messages(),
            Some(TimeoutValue::Exact(300.0)),
            Some(bedrock_aux_progress),
        )
        .unwrap_err();
        assert!(
            matches!(&error, WireError::ClientError { code, .. } if code == "ThrottlingException"),
            "{error:?}"
        );
        let ops: Vec<&'static str> = harness
            .wire()
            .calls()
            .into_iter()
            .map(|call| call.op)
            .collect();
        assert_eq!(ops, vec!["ConverseStream"]);
    }

    // --- review follow-ups: fault frames, non-streaming models, longer configured budgets -----------

    #[test]
    fn model_that_cannot_stream_falls_back_to_converse_on_the_same_budget() {
        for message in CANNOT_STREAM_MESSAGES {
            for budget in [Some(1.0), Some(300.0), Some(450.0), Some(7200.0)] {
                let harness = Arc::new(wire_harness());
                let message = message.to_owned();
                let message_for_assert = message.clone();
                harness.wire_reset(Arc::new(move |op: &str, _: &str| {
                    if op == "ConverseStream" {
                        (400, validation_answer(&message))
                    } else {
                        (200, WireAnswer::Json(complete_response()))
                    }
                }));
                let response = call_llm(&harness, "compression", &messages(), budget).unwrap();
                assert_eq!(response.content, "complete", "{message_for_assert}");
                assert_eq!(
                    harness.wire().ops(),
                    vec![
                        ("ConverseStream", budget.unwrap()),
                        ("Converse", budget.unwrap())
                    ],
                    "{message_for_assert}"
                );
            }
        }
    }

    #[test]
    fn unrelated_validation_errors_never_fall_back_to_converse() {
        for message in OTHER_REJECTION_MESSAGES {
            let harness = wire_harness();
            let message = message.to_owned();
            let message_for_assert = message.clone();
            harness.wire_reset(Arc::new(move |_: &str, _: &str| {
                (400, validation_answer(&message))
            }));
            let error = call_converse(
                &harness,
                REGION,
                NOVA,
                &messages(),
                Some(TimeoutValue::Exact(300.0)),
                Some(bedrock_aux_progress),
            )
            .unwrap_err();
            assert!(
                matches!(&error, WireError::ClientError { code, .. } if code == "ValidationException"),
                "{error:?}"
            );
            let ops: Vec<&'static str> = harness
                .wire()
                .calls()
                .into_iter()
                .map(|call| call.op)
                .collect();
            assert_eq!(ops, vec!["ConverseStream"], "{message_for_assert}");
        }
    }

    #[test]
    fn no_converse_fallback_after_the_host_gave_up() {
        let denials: Vec<WireAnswer> = CANNOT_STREAM_MESSAGES
            .iter()
            .map(|message| validation_answer(message))
            .chain(std::iter::once(stream_denied_answer()))
            .collect();
        for denial in &denials {
            for mode in ["deadline", "cancel"] {
                let harness = wire_harness();
                let denial = denial.clone();
                harness.wire_reset(Arc::new(move |_: &str, _: &str| (400, denial.clone())));
                let gave_up = Arc::new(AtomicBool::new(false));
                let gave_up_for_wire = Arc::clone(&gave_up);
                harness.wire().set_on_call(Arc::new(move || {
                    gave_up_for_wire.store(true, Ordering::SeqCst);
                }));
                let deadline_guard = if mode == "deadline" {
                    let gave_up = Arc::clone(&gave_up);
                    aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(move || {
                        gave_up.load(Ordering::SeqCst).then_some(0.0)
                    }))))
                } else {
                    aux_stream_deadline(None)
                };
                let interrupt_guard = if mode == "cancel" {
                    let gave_up = Arc::clone(&gave_up);
                    aux_interrupt_protection(Some(Arc::new(move || gave_up.load(Ordering::SeqCst))))
                } else {
                    aux_interrupt_protection(None)
                };
                let result = call_converse(
                    &harness,
                    REGION,
                    NOVA,
                    &messages(),
                    Some(TimeoutValue::Exact(300.0)),
                    Some(bedrock_aux_progress),
                );
                drop(interrupt_guard);
                drop(deadline_guard);
                let error = result.unwrap_err();
                if mode == "deadline" {
                    assert!(matches!(error, WireError::Timeout(_)), "{error:?}");
                } else {
                    assert!(matches!(error, WireError::Cancellation(_)), "{error:?}");
                }
                let ops: Vec<&'static str> = harness
                    .wire()
                    .calls()
                    .into_iter()
                    .map(|call| call.op)
                    .collect();
                assert_eq!(ops, vec!["ConverseStream"], "{mode}");
            }
        }
    }

    #[test]
    fn summary_read_budget_honors_explicit_and_longer_configured_timeouts() {
        for provider_timeout in [None, Some(30.0), Some(450.0)] {
            for model_timeout in [None, Some(30.0), Some(810.0)] {
                for task_timeout in [None, Some(30.0), Some(450.0)] {
                    for caller in [None, Some(30.0), Some(300.0), Some(450.0), Some(1800.0)] {
                        let harness = Arc::new(wire_harness());
                        write_config(
                            &harness,
                            None,
                            TaskConfig {
                                timeout: task_timeout,
                                ..default_compression()
                            },
                            provider_timeout,
                            model_timeout,
                        );
                        harness.wire_reset(complete_stream_responder());
                        call_llm(&harness, "compression", &messages(), caller).unwrap();
                        let floor = COMPRESSION_TIMEOUT_FLOOR_SECONDS;
                        let configured = model_timeout.or(provider_timeout).unwrap_or_default();
                        let expected = if let Some(caller) = caller {
                            // An explicit 300 equals the floor's value yet stays exact.
                            caller
                        } else if task_timeout.is_some_and(|task| task >= floor) {
                            task_timeout.unwrap()
                        } else {
                            floor.max(configured)
                        };
                        assert_eq!(
                            harness.wire().ops(),
                            vec![("ConverseStream", expected)],
                            "{provider_timeout:?} {model_timeout:?} {task_timeout:?} {caller:?}"
                        );
                    }
                }
            }
        }
    }

    fn assert_mid_stream_fault(code: &str, mode: &str) {
        let harness = Arc::new(wire_harness());
        fallback_config(&harness, 1);
        let code = code.to_owned();
        let code_for_assert = code.clone();
        harness.wire_reset(converse_or_stream(move |model_id: &str| {
            if model_id == LLAMA {
                summary_events()
            } else {
                let mut events = summary_events();
                events.truncate(2);
                events.push(fault_frame(&code));
                events
            }
        }));
        let call = if mode == "sync" {
            call_llm(&harness, "compression", &messages(), None)
        } else {
            async_call_llm(&harness, "compression", &messages(), None)
        };
        assert_eq!(call.unwrap().content, "summary");
        // Only the summary streams count: choosing the fallback may first probe its context window
        // with Converse.
        assert_eq!(
            harness.wire().stream_calls(),
            vec![
                (300.0, NOVA.to_owned()),
                (300.0, NOVA.to_owned()),
                (810.0, LLAMA.to_owned()),
            ],
            "{code_for_assert} {mode}"
        );
    }

    #[test]
    fn mid_stream_fault_is_retried_then_falls_back() {
        for code in [
            "serviceUnavailableException",
            "internalServerException",
            "modelStreamErrorException",
        ] {
            for mode in ["sync", "async"] {
                assert_mid_stream_fault(code, mode);
            }
        }
    }

    /// Which tail the interrupted stream ends with, and which error the host then sees.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum HostDeadlineTail {
        /// The stream ends before messageStop: a timeout surfaces.
        Incomplete,
        /// A fault frame arrives after the host already gave up.
        Fault,
    }

    fn assert_expired_host_deadline(mode: &str, tail: HostDeadlineTail) {
        let harness = Arc::new(wire_harness());
        fallback_config(&harness, 1);
        let gave_up = Arc::new(AtomicBool::new(false));
        let gave_up_for_stream = Arc::clone(&gave_up);
        let events = match tail {
            HostDeadlineTail::Incomplete => summary_events(),
            HostDeadlineTail::Fault => {
                let mut events = summary_events();
                events.truncate(1);
                events.push(fault_frame("serviceUnavailableException"));
                events
            }
        };
        let responder: Responder = Arc::new(move |_: &str, _: &str| {
            let on_pull: PullHook = Arc::new({
                let gave_up = Arc::clone(&gave_up_for_stream);
                move |pulled: usize| {
                    if pulled >= 1 {
                        gave_up.store(true, Ordering::SeqCst);
                    }
                }
            });
            (
                200,
                WireAnswer::Stream(FakeStream::new(events.clone(), Some(on_pull))),
            )
        });
        harness.wire_reset(responder);
        let deadline = {
            let gave_up = Arc::clone(&gave_up);
            move || gave_up.load(Ordering::SeqCst).then_some(0.0)
        };
        let guard = aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(deadline))));
        let result = if mode == "sync" {
            call_llm(&harness, "compression", &messages(), None)
        } else {
            async_call_llm(&harness, "compression", &messages(), None)
        };
        drop(guard);
        let error = result.unwrap_err();
        let expected = match tail {
            HostDeadlineTail::Incomplete => matches!(error, WireError::Timeout(_)),
            HostDeadlineTail::Fault => matches!(error, WireError::EventStream { .. }),
        };
        assert!(expected, "{tail:?} {error:?}");
        assert_eq!(
            harness.wire().model_calls(),
            vec![("ConverseStream", NOVA.to_owned())],
            "{mode} {tail:?}"
        );
    }

    #[test]
    fn expired_host_deadline_sends_no_retry_or_fallback() {
        // Once the host's deadline has passed, neither a same-provider retry nor the configured
        // fallback may start another request: the summary's own error surfaces after the single
        // Bedrock stream.
        for mode in ["sync", "async"] {
            for tail in [HostDeadlineTail::Incomplete, HostDeadlineTail::Fault] {
                assert_expired_host_deadline(mode, tail);
            }
        }
    }

    #[test]
    fn deadline_passing_during_retry_backoff_sends_no_retry() {
        // A fault frame before the host's deadline earns a same-provider retry, but a deadline that
        // passes during its backoff (1 s) stops the walk: no second Bedrock request and no
        // fallback. The deadline is anchored at the first request (0.3 s after it), so client setup
        // time cannot spend it early.
        let harness = Arc::new(wire_harness());
        fallback_config(&harness, 1);
        harness.wire_reset(converse_or_stream(|_model_id: &str| {
            let mut events = summary_events();
            events.truncate(1);
            events.push(fault_frame("serviceUnavailableException"));
            events
        }));
        let sent_at: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let sent_at_for_wire = Arc::clone(&sent_at);
        harness
            .wire()
            .set_on_call(Arc::new(move || lock(&sent_at_for_wire).push(monotonic())));
        let deadline = {
            let sent_at = Arc::clone(&sent_at);
            move || lock(&sent_at).first().map(|sent| sent + 0.3)
        };
        let guard = aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(deadline))));
        let result = call_llm(&harness, "compression", &messages(), None);
        drop(guard);
        assert!(matches!(result.unwrap_err(), WireError::EventStream { .. }));
        let sent = lock(&sent_at)[0];
        assert!(monotonic() >= sent + 0.3);
        assert_eq!(
            harness.wire().model_calls(),
            vec![("ConverseStream", NOVA.to_owned())]
        );
    }

    fn assert_deadline_reached_inside_a_fallback(mode: &str) {
        let server = Arc::new(FakeLlmServer::new());
        let harness = Arc::new(wire_harness());
        harness.register_fake_server(&server.base_url(), &server);
        harness.set_transient_retries(0);
        harness.set_task_config(
            "compression",
            TaskConfig {
                provider: "bedrock".to_owned(),
                model: NOVA.to_owned(),
                timeout: None,
                fallback_chain: vec![
                    FallbackEntry {
                        provider: "bedrock".to_owned(),
                        model: LLAMA.to_owned(),
                        timeout: None,
                        base_url: None,
                        has_credentials: true,
                    },
                    FallbackEntry {
                        provider: "custom".to_owned(),
                        model: "fake-model".to_owned(),
                        timeout: None,
                        base_url: Some(server.base_url()),
                        has_credentials: true,
                    },
                ],
            },
        );
        let gave_up = Arc::new(AtomicBool::new(false));
        let gave_up_for_stream = Arc::clone(&gave_up);
        let responder: Responder = Arc::new(move |op: &str, model_id: &str| {
            if op == "Converse" {
                return (200, WireAnswer::Json(complete_response()));
            }
            if model_id == LLAMA {
                let on_pull: PullHook = Arc::new({
                    let gave_up = Arc::clone(&gave_up_for_stream);
                    move |pulled: usize| {
                        if pulled >= 1 {
                            gave_up.store(true, Ordering::SeqCst);
                        }
                    }
                });
                return (
                    200,
                    WireAnswer::Stream(FakeStream::new(summary_events(), Some(on_pull))),
                );
            }
            let mut events = summary_events();
            events.truncate(1);
            events.push(fault_frame("serviceUnavailableException"));
            (200, WireAnswer::Stream(FakeStream::new(events, None)))
        });
        harness.wire_reset(responder);
        let deadline = {
            let gave_up = Arc::clone(&gave_up);
            move || gave_up.load(Ordering::SeqCst).then_some(0.0)
        };
        let guard = aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(deadline))));
        let result = if mode == "sync" {
            call_llm(&harness, "compression", &messages(), None)
        } else {
            async_call_llm(&harness, "compression", &messages(), None)
        };
        drop(guard);
        let error = result.unwrap_err();
        assert!(
            matches!(error, WireError::Timeout(_) | WireError::EventStream { .. }),
            "{mode} {error:?}"
        );
        let streamed: Vec<String> = harness
            .wire()
            .stream_models_and_clients()
            .into_iter()
            .map(|(model, _)| model)
            .collect();
        assert_eq!(streamed.last().map(String::as_str), Some(LLAMA), "{mode}");
        assert_eq!(streamed.iter().filter(|model| **model == LLAMA).count(), 1);
        // The next entry, a healthy loopback OpenAI-compatible endpoint, is never contacted: no
        // model probe, no summary request.
        assert_eq!(server.requests(), [] as [std::string::String; 0]);
    }

    #[test]
    fn deadline_reached_inside_a_fallback_starts_no_further_entry() {
        for mode in ["sync", "async"] {
            assert_deadline_reached_inside_a_fallback(mode);
        }
    }

    /// A synthetic ladder generator mirroring the upstream test double: every step yields in order,
    /// a `RuntimeError` thrown in is suppressed, and closing marks the ladder closed.
    struct SyntheticLadder<'k> {
        kinds: &'k [&'static str],
        index: usize,
        closed: Arc<AtomicBool>,
    }

    impl LadderGenerator<String> for SyntheticLadder<'_> {
        fn send(&mut self, _value: Option<String>) -> Result<LadderYield<String>, WireError> {
            Ok(self.next_step())
        }

        fn throw(&mut self, error: WireError) -> Result<LadderYield<String>, WireError> {
            // `contextlib.suppress(RuntimeError)`: a RuntimeError raised at the yield point is
            // swallowed and the walk continues.
            if matches!(error, WireError::Runtime(_)) {
                return Ok(self.next_step());
            }
            Err(error)
        }

        fn close(&mut self) {
            // GeneratorExit at the yield point: the `finally` marks the ladder closed.
            self.closed.store(true, Ordering::SeqCst);
        }
    }

    impl SyntheticLadder<'_> {
        fn next_step(&mut self) -> LadderYield<String> {
            if self.index < self.kinds.len() {
                let kind = self.kinds[self.index];
                let index = self.index;
                self.index += 1;
                let step = if kind == "wait" {
                    LadderStep::wait(0.0)
                } else {
                    LadderStep::request(step_kind(kind), index)
                };
                return LadderYield::Step(step);
            }
            LadderYield::Return(Some("exhausted".to_owned()))
        }
    }

    fn drive_synthetic_ladder(kinds: &[&'static str], expire_after: usize, mode: &str) {
        let performed: Arc<Mutex<Vec<&'static str>>> = Arc::new(Mutex::new(Vec::new()));
        let errors: Vec<WireError> = (0..kinds.len())
            .map(|index| WireError::Runtime(format!("step {index} failed")))
            .collect();
        let closed = Arc::new(AtomicBool::new(false));
        let mut ladder = SyntheticLadder {
            kinds,
            index: 0,
            closed: Arc::clone(&closed),
        };
        let performed_for_perform = Arc::clone(&performed);
        let mut perform = |step: &LadderStep| -> Result<Option<String>, WireError> {
            lock(&performed_for_perform).push(step.kind_name());
            Err(errors[step.index].clone())
        };
        let requests_before_expiry: Vec<&'static str> = kinds
            .iter()
            .copied()
            .filter(|kind| *kind != "wait")
            .take(expire_after)
            .collect();
        let deadline_requests = requests_before_expiry.clone();
        let deadline_performed = Arc::clone(&performed);
        let deadline =
            move || (lock(&deadline_performed).len() >= deadline_requests.len()).then_some(0.0);
        let guard = aux_stream_deadline(Some(DeadlineValue::Dynamic(Arc::new(deadline))));
        let mut wait = |_seconds: f64| {};
        let outcome = if mode == "sync" {
            drive_ladder(&mut ladder, &mut perform, &mut wait)
        } else {
            drive_ladder_async(&mut ladder, &mut perform, &mut wait)
        };
        drop(guard);
        let performed_snapshot = lock(&performed).clone();
        assert_eq!(
            performed_snapshot, requests_before_expiry,
            "{kinds:?} {expire_after} {mode}"
        );
        let total_requests = kinds.iter().filter(|kind| **kind != "wait").count();
        if requests_before_expiry.len() == total_requests {
            assert_eq!(
                outcome.unwrap(),
                "exhausted",
                "{kinds:?} {expire_after} {mode}"
            );
            return;
        }
        let error = outcome.unwrap_err();
        if performed_snapshot.is_empty() {
            assert!(
                matches!(error, WireError::Timeout(_)),
                "{kinds:?} {expire_after} {mode} {error:?}"
            );
        } else {
            let request_positions: Vec<usize> = kinds
                .iter()
                .enumerate()
                .filter(|(_, kind)| **kind != "wait")
                .map(|(index, _)| index)
                .collect();
            let failed_index = request_positions[performed_snapshot.len() - 1];
            assert!(
                matches!(&error, WireError::Runtime(message) if *message == format!("step {failed_index} failed")),
                "{kinds:?} {expire_after} {mode} {error:?}"
            );
        }
        assert!(
            closed.load(Ordering::SeqCst),
            "{kinds:?} {expire_after} {mode}"
        );
    }

    #[test]
    fn ladder_driver_sends_no_step_after_the_host_deadline() {
        // Every recovery step (retry, rung, fallback entry, credential refresh) runs through the
        // ladder driver: once the host's deadline passes, no further request step is performed;
        // wait steps don't count as requests. The last failure surfaces (a timeout when nothing
        // failed yet), and the ladder is closed. The Hypothesis space is expanded into every
        // sequence of up to three steps plus two longer patterns.
        const ALPHABET: [&str; 4] = ["call", "retry_same_provider", "fallback", "wait"];
        let mut sequences: Vec<Vec<&'static str>> = Vec::new();
        let mut frontier: Vec<Vec<&'static str>> = vec![Vec::new()];
        for _ in 0..3 {
            frontier = frontier
                .into_iter()
                .flat_map(|prefix| {
                    ALPHABET.iter().map(move |kind| {
                        let mut next = prefix.clone();
                        next.push(*kind);
                        next
                    })
                })
                .collect();
            sequences.extend(frontier.iter().cloned());
        }
        sequences.push(vec![
            "call",
            "retry_same_provider",
            "wait",
            "fallback",
            "wait",
            "call",
        ]);
        sequences.push(vec![
            "fallback", "fallback", "fallback", "fallback", "fallback", "fallback",
        ]);
        for kinds in &sequences {
            for expire_after in 0..=6_usize {
                for mode in ["sync", "async"] {
                    drive_synthetic_ladder(kinds, expire_after, mode);
                }
            }
        }
    }

    /// What the stream raises mid-summary, whether it is a stale connection to evict, and whether
    /// the read timeout means no same-provider retry.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Interruption {
        CorruptFrame,
        Dropped,
        NoMessageStop,
        ReadTimeout,
        Tls,
    }

    fn interruption_fault(kind: Interruption) -> Option<WireError> {
        match kind {
            Interruption::Dropped => Some(WireError::Protocol {
                name: "ProtocolError",
                message: "Connection broken: IncompleteRead(10 bytes read)".to_owned(),
            }),
            Interruption::ReadTimeout => Some(WireError::ReadTimeout {
                url: RUNTIME_URL.to_owned(),
                message: "Read timed out.".to_owned(),
            }),
            Interruption::Tls => Some(WireError::Urllib3Ssl {
                message: "EOF occurred in violation of protocol".to_owned(),
            }),
            Interruption::CorruptFrame => Some(WireError::Parser {
                message: "Checksum mismatch detected.".to_owned(),
            }),
            // The stream just ends, before messageStop.
            Interruption::NoMessageStop => None,
        }
    }

    fn assert_interrupted_summary_stream_recovers(kind: Interruption, mode: &str) {
        let fault = interruption_fault(kind);
        let stale = matches!(
            kind,
            Interruption::Dropped | Interruption::ReadTimeout | Interruption::Tls
        );
        let timed_out = kind == Interruption::ReadTimeout;
        let harness = Arc::new(wire_harness());
        fallback_config(&harness, 1);
        let tail: Vec<StreamEvent> = match &fault {
            Some(error) => vec![StreamEvent::Fault(error.clone())],
            None => vec![StreamEvent::Frame(
                json!({"contentBlockStop": {"contentBlockIndex": 0}}),
            )],
        };
        harness.wire_reset(converse_or_stream(move |model_id: &str| {
            if model_id == LLAMA {
                summary_events()
            } else {
                let mut events = summary_events();
                events.truncate(2);
                events.extend(tail.clone());
                events
            }
        }));
        let call = if mode == "sync" {
            call_llm(&harness, "compression", &messages(), None)
        } else {
            async_call_llm(&harness, "compression", &messages(), None)
        };
        // The fallback's whole summary, not the partial one.
        assert_eq!(call.unwrap().content, "summary", "{kind:?} {mode}");
        let streams = harness.wire().stream_models_and_clients();
        let expected_models: Vec<String> =
            std::iter::repeat_n(NOVA.to_owned(), if timed_out { 1 } else { 2 })
                .chain(std::iter::once(LLAMA.to_owned()))
                .collect();
        let models: Vec<String> = streams.iter().map(|(model, _)| model.clone()).collect();
        assert_eq!(models, expected_models, "{kind:?} {mode}");
        let first_client = streams[0].1;
        // Keep the client cache: only the recovery above may have dropped the client.
        harness.wire().clear_clients();
        harness.wire().set_responder(complete_stream_responder());
        call_llm(&harness, "compression", &messages(), None).unwrap();
        let rebuilt = harness.wire().clients().last().copied() != Some(first_client);
        // Only a stale connection drops the cached client.
        assert_eq!(rebuilt, stale, "{kind:?} {mode}");
    }

    #[test]
    fn interrupted_summary_stream_recovers_like_an_interrupted_converse() {
        for kind in [
            Interruption::CorruptFrame,
            Interruption::Dropped,
            Interruption::NoMessageStop,
            Interruption::ReadTimeout,
            Interruption::Tls,
        ] {
            for mode in ["sync", "async"] {
                assert_interrupted_summary_stream_recovers(kind, mode);
            }
        }
    }

    #[test]
    fn credentialless_primary_fallback_entry_timeout_yields_to_a_caller_timeout() {
        // A fallback entry standing in for a credential-less primary keeps its own timeout (810 s)
        // only when the caller passed none: an explicit per-call timeout (450 s) wins.
        for caller in [None, Some(450.0)] {
            let harness = Arc::new(wire_harness());
            credentialless_config(&harness, None);
            harness.wire_reset(converse_or_stream(|_model_id: &str| summary_events()));
            let response = call_llm(&harness, "compression", &messages(), caller).unwrap();
            assert_eq!(response.content, "summary", "{caller:?}");
            let timeouts: Vec<f64> = harness
                .wire()
                .stream_calls()
                .into_iter()
                .map(|(timeout, _)| timeout)
                .collect();
            assert_eq!(timeouts, vec![caller.unwrap_or(810.0)], "{caller:?}");
        }
    }

    #[test]
    fn credentialless_primary_uses_the_fallback_entry_timeout() {
        // When the primary has no credentials and a configured Bedrock fallback serves the first
        // request, that entry's own timeout is its read budget, not the task's.
        let harness = Arc::new(wire_harness());
        credentialless_config(&harness, Some(450.0));
        harness.wire_reset(converse_or_stream(|_model_id: &str| summary_events()));
        let response = call_llm(&harness, "compression", &messages(), None).unwrap();
        assert_eq!(response.content, "summary");
        // Any Converse is the fallback's context-window probe.
        assert_eq!(
            harness.wire().stream_calls(),
            vec![(810.0, LLAMA.to_owned())]
        );
    }

    fn multimodal_tool_message(data_url: &str) -> Value {
        json!({
            "role": "tool",
            "tool_call_id": "call-1",
            "content": {
                "_multimodal": true,
                "text_summary": "a screenshot was produced",
                "content": [
                    {"type": "text", "text": "screenshot"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }
        })
    }

    #[test]
    fn claude_tool_results_carry_validated_images_without_base64_text_replay() {
        let body = build_converse_kwargs(
            "us.anthropic.claude-sonnet-4-5-v1:0",
            &[multimodal_tool_message(
                "data:image/png;base64,iVBORw0KGgo=",
            )],
            &[],
            None,
        );
        let result = &body["messages"][0]["content"][0]["toolResult"];
        assert_eq!(result["toolUseId"], "call-1");
        assert_eq!(result["content"][0]["text"], "screenshot");
        assert_eq!(result["content"][1]["image"]["format"], "png");
        assert_eq!(
            result["content"][1]["image"]["source"]["bytes"],
            "iVBORw0KGgo="
        );
        assert!(!body.to_string().contains("data:image/png"));
    }

    #[test]
    fn sibling_tool_images_stay_with_all_tool_results_in_the_user_turn() {
        let messages = vec![
            multimodal_tool_message("data:image/png;base64,iVBORw0KGgo="),
            multimodal_tool_message("data:image/jpeg;base64,/9j/"),
            json!({"role": "assistant", "content": "done"}),
        ];
        let converted =
            convert_messages_to_converse_for_model(Some("openai.gpt-6"), None, &messages);
        assert_eq!(converted.len(), 2);
        assert_eq!(converted[0]["role"], "user");
        let content = converted[0]["content"].as_array().unwrap();
        assert!(content[0].get("toolResult").is_some());
        assert!(content[1].get("toolResult").is_some());
        assert_eq!(content[2]["image"]["format"], "png");
        assert_eq!(content[3]["image"]["format"], "jpeg");
        assert_eq!(converted[1]["role"], "assistant");
    }

    #[test]
    fn unsupported_tool_images_fall_back_to_text_and_preserve_summary() {
        for (model, vision) in [
            ("amazon.nova-micro-v1:0", None),
            ("meta.llama-4", None),
            ("anthropic.claude-sonnet", Some(false)),
        ] {
            let converted = convert_messages_to_converse_for_model(
                Some(model),
                vision,
                &[json!({
                    "role": "tool",
                    "tool_call_id": "c",
                    "content": {
                        "_multimodal": true,
                        "text_summary": "image summary",
                        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
                    }
                })],
            );
            let content = &converted[0]["content"][0]["toolResult"]["content"];
            assert_eq!(content[0]["text"], "image summary", "{model}");
            assert!(content[1]["text"].as_str().unwrap().contains("not shown"));
            assert!(content[1].get("image").is_none());
        }
    }

    #[test]
    fn malformed_mismatched_and_oversized_tool_images_fail_closed() {
        for url in [
            "data:image/jpeg;base64,iVBORw0KGgo=".to_owned(),
            "data:image/bmp;base64,iVBORw0KGgo=".to_owned(),
            "https://example.test/image.png".to_owned(),
            "data:image/png;base64,not valid".to_owned(),
            format!(
                "data:image/png;base64,iVBORw0KGgo={}",
                "A".repeat(MAX_BEDROCK_TOOL_IMAGE_BYTES / 3 * 4 + 4)
            ),
        ] {
            let converted = convert_messages_to_converse_for_model(
                Some("anthropic.claude-sonnet"),
                Some(true),
                &[multimodal_tool_message(&url)],
            );
            let content = &converted[0]["content"][0]["toolResult"]["content"];
            assert!(content[1].get("image").is_none(), "{url}");
            assert!(content[1]["text"].as_str().unwrap().contains("not shown"));
        }
        assert_eq!(
            tool_image_placement(Some("amazon.nova-pro"), Some(true)),
            ToolImagePlacement::Inside
        );
        assert_eq!(
            tool_image_placement(Some("openai.gpt-6"), Some(false)),
            ToolImagePlacement::None
        );
    }
}
