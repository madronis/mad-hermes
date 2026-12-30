#![forbid(unsafe_code)]

//! Codex WebSocket session state, owner-bound credential refresh, and provider recovery policy.
//!
//! Network and persistence operations are injected so the state transitions are deterministic and
//! credentials never need to appear in diagnostics. A real WebSocket adapter only has to implement
//! [`CodexWsConnection`] and [`CodexWsConnector`].

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::time::Duration;

use hermes_security::Redactor;
use serde_json::{Map, Value};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc2822;
use url::Url;
use zeroize::Zeroizing;

/// Maximum socket failures before a session remains on HTTP.
pub const MAX_CODEX_SOCKET_FAILURES: u8 = 2;
/// Maximum age of a persistent Codex connection.
pub const CODEX_SOCKET_MAX_AGE: Duration = Duration::from_mins(55);
/// Maximum idle time of a persistent Codex connection.
pub const CODEX_SOCKET_MAX_IDLE: Duration = Duration::from_mins(10);
/// Idle time after which reuse requires a successful ping.
pub const CODEX_SOCKET_PROBE_IDLE: Duration = Duration::from_secs(20);
/// Deadline for a connection liveness probe.
pub const CODEX_SOCKET_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
/// Maximum wait for the first event of a socket turn.
pub const CODEX_SOCKET_FIRST_FRAME_TIMEOUT: Duration = Duration::from_secs(30);
/// Bytes reserved when probing whether a refreshed grant can be persisted.
pub const MINIMAX_SAVE_RESERVE_BYTES: usize = 4096;
/// Default upper bound for a provider-requested retry delay.
pub const DEFAULT_RETRY_AFTER_CAP: Duration = Duration::from_secs(600);
/// Stable client marker for compacted context.
pub const COMPACTION_MARKER: &str = "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY]";
/// Instructions prepended to a compaction summary.
pub const COMPACTION_SUMMARY_PREFIX: &str = concat!(
    "[CONTEXT COMPACTION \u{2014} REFERENCE ONLY] Earlier turns of this conversation were condensed into the summary ",
    "below to free up context. This is the same conversation, and compaction does not end a task: requests and ",
    "open work in the summary still stand unless the user cancelled or replaced them. The newest user message is ",
    "the latest steering for that work. It replaces the work when it cancels it, asks for something incompatible ",
    "or starts a new topic; a question gets an answer and the open work stays yours. 'Stop', 'undo', 'never ",
    "mind' and the like end the work they refer to, and it does not come back in later turns. A notice that a ",
    "subagent or background job finished is a cue to take the next step of that work. Do not redo finished work, ",
    "answer requests that were already answered, or repeat updates already given. If no user message, notice or ",
    "tool result follows this summary, do nothing and wait for the user. If a detail is missing, look it up in ",
    "the files, tools or past messages before you assume. Your persistent memory (MEMORY.md, USER.md) in the ",
    "system prompt stays authoritative, and your tools remain fully active. Files and other session state may ",
    "already reflect work described here:"
);

const CODEX_BETA: &str = "responses_websockets=2026-02-06";
const MAX_METADATA_FRAMES: usize = 1024;
/// Upstream `hermes_cli/auth_constants.py::MINIMAX_OAUTH_REFRESH_SKEW_SECONDS`: a grant is stale
/// once it outlives the access token by less than this margin, so refreshes start one minute out.
const MINIMAX_REFRESH_SKEW_SECONDS: i64 = 60;

/// Conditions under which a Responses turn may use the persistent socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CodexWebSocketPolicy {
    /// Value of the `codex_websocket` switch.
    pub codex_websocket: bool,
    /// Whether the request uses the ChatGPT-login provider route.
    pub chatgpt_login_route: bool,
    /// Whether the endpoint is the official Codex endpoint.
    pub official_endpoint: bool,
    /// Whether SDK-only extra query parameters were requested.
    pub has_extra_query: bool,
    /// Whether the caller supplied a custom HTTP client.
    pub has_custom_http_client: bool,
    /// Whether a plugin observes HTTP response headers.
    pub has_http_response_observer: bool,
    /// Whether the configured proxy can be honored by the socket adapter.
    pub proxy_supported: bool,
}

impl Default for CodexWebSocketPolicy {
    fn default() -> Self {
        Self {
            codex_websocket: true,
            chatgpt_login_route: true,
            official_endpoint: true,
            has_extra_query: false,
            has_custom_http_client: false,
            has_http_response_observer: false,
            proxy_supported: true,
        }
    }
}

impl CodexWebSocketPolicy {
    /// Return whether opening a socket would preserve the HTTP request's semantics.
    #[must_use]
    pub const fn allows_websocket(self) -> bool {
        self.codex_websocket
            && self.chatgpt_login_route
            && self.official_endpoint
            && !self.has_extra_query
            && !self.has_custom_http_client
            && !self.has_http_response_observer
            && self.proxy_supported
    }
}

/// Immutable settings used for one WebSocket handshake.
///
/// Headers can carry credentials. Its `Debug` implementation therefore shows header names only and
/// never renders the endpoint, proxy, or header values.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexWsHandshake {
    endpoint: Url,
    headers: BTreeMap<String, String>,
    proxy: Option<String>,
}

impl CodexWsHandshake {
    /// Construct a validated `ws` or `wss` handshake without URL userinfo, query, or fragment.
    pub fn new(
        endpoint: &str,
        mut headers: BTreeMap<String, String>,
    ) -> Result<Self, CodexUrlError> {
        let url = Url::parse(endpoint).map_err(|_| CodexUrlError)?;
        if !matches!(url.scheme(), "ws" | "wss")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(CodexUrlError);
        }
        let mut normalized = BTreeMap::new();
        for (name, value) in &mut headers {
            let lowered = name.trim().to_ascii_lowercase();
            if lowered.is_empty()
                || lowered.bytes().any(|byte| {
                    byte.is_ascii_control()
                        || matches!(
                            byte,
                            b':' | b'('
                                | b')'
                                | b'@'
                                | b','
                                | b';'
                                | b'\\'
                                | b'"'
                                | b'/'
                                | b'['
                                | b']'
                                | b'?'
                                | b'='
                                | b'{'
                                | b'}'
                                | b' '
                                | b'\t'
                        )
                })
                || value
                    .bytes()
                    .any(|byte| matches!(byte, b'\r' | b'\n' | b'\0'))
            {
                return Err(CodexUrlError);
            }
            if !matches!(lowered.as_str(), "accept" | "content-type") {
                normalized.insert(lowered, std::mem::take(value));
            }
        }
        normalized.insert("openai-beta".to_owned(), CODEX_BETA.to_owned());
        Ok(Self {
            endpoint: url,
            headers: normalized,
            proxy: None,
        })
    }

    /// Attach a proxy description understood by the injected connector.
    #[must_use]
    pub fn with_proxy(mut self, proxy: Option<String>) -> Self {
        self.proxy = proxy;
        self
    }

    /// Return the validated endpoint to the connector.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }

    /// Return headers for the actual handshake. Callers must not log these values.
    #[must_use]
    pub fn headers(&self) -> &BTreeMap<String, String> {
        &self.headers
    }

    /// Return the optional connector-specific proxy setting.
    #[must_use]
    pub fn proxy(&self) -> Option<&str> {
        self.proxy.as_deref()
    }
}

impl fmt::Debug for CodexWsHandshake {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexWsHandshake")
            .field("endpoint", &"[REDACTED_URL]")
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("proxy", &self.proxy.as_ref().map(|_| "[REDACTED_URL]"))
            .finish()
    }
}

/// Invalid or unsafe handshake configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodexUrlError;

impl fmt::Display for CodexUrlError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid Codex WebSocket handshake configuration")
    }
}

impl Error for CodexUrlError {}

/// One live WebSocket connection. Error strings are consumed internally and never surfaced verbatim.
pub trait CodexWsConnection: Send {
    /// Send one `response.create` frame.
    fn send(&mut self, frame: &Value) -> Result<(), String>;
    /// Receive one Responses event, or `None` if the connection closed.
    fn receive(&mut self, timeout: Duration) -> Result<Option<Value>, String>;
    /// Return whether the underlying protocol remains open.
    fn is_open(&self) -> bool;
    /// Probe liveness within `timeout`.
    fn ping(&mut self, timeout: Duration) -> bool {
        let _ = timeout;
        true
    }
    /// Close the transport. Repeated calls must be harmless.
    fn close(&mut self);
}

/// Factory for session-owned Codex WebSockets.
pub trait CodexWsConnector: Send {
    /// Connection returned by this factory.
    type Connection: CodexWsConnection;
    /// Open a connection for `handshake`.
    fn connect(&mut self, handshake: &CodexWsHandshake) -> Result<Self::Connection, String>;
}

/// Provider error with the same status and body available to HTTP error classifiers.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexApiError {
    status: Option<u16>,
    code: Option<String>,
    body: Value,
    headers: BTreeMap<String, String>,
}

impl CodexApiError {
    /// Original HTTP-compatible status code, when one was supplied.
    #[must_use]
    pub const fn status(&self) -> Option<u16> {
        self.status
    }

    /// Original provider error code.
    #[must_use]
    pub fn code(&self) -> Option<&str> {
        self.code.as_deref()
    }

    /// Original structured body for machine classification, not for logging.
    #[must_use]
    pub const fn body(&self) -> &Value {
        &self.body
    }

    /// Look up a response header without ASCII case sensitivity.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn from_event(event: &Value) -> Self {
        let error = event.get("error").filter(|value| value.is_object());
        let code = error
            .and_then(|value| value.get("code"))
            .or_else(|| event.get("code"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let status = event
            .get("status")
            .or_else(|| event.get("status_code"))
            .and_then(Value::as_u64)
            .and_then(|value| u16::try_from(value).ok());
        let headers = event
            .get("headers")
            .and_then(Value::as_object)
            .map_or_default(|values| {
                values
                    .iter()
                    .filter_map(|(name, value)| {
                        value.as_str().map(|value| (name.clone(), value.to_owned()))
                    })
                    .collect()
            });
        let body = event.as_object().map_or_else(
            || Value::Null,
            |values| {
                let filtered = values
                    .iter()
                    .filter(|(name, _)| {
                        !matches!(name.as_str(), "type" | "status" | "status_code" | "headers")
                    })
                    .map(|(name, value)| (name.clone(), value.clone()))
                    .collect::<Map<_, _>>();
                Value::Object(filtered)
            },
        );
        Self {
            status,
            code,
            body,
            headers,
        }
    }
}

impl fmt::Debug for CodexApiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let body = Redactor::redact_text(&self.body.to_string(), None);
        formatter
            .debug_struct("CodexApiError")
            .field("status", &self.status)
            .field("code", &self.code.as_ref().map(|_| "[REDACTED]"))
            .field("body", &body)
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl fmt::Display for CodexApiError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status {
            Some(status) => write!(
                formatter,
                "Codex Responses request failed with status {status}"
            ),
            None => formatter.write_str("Codex Responses stream failed"),
        }
    }
}

impl Error for CodexApiError {}

/// Terminal socket or protocol error that HTTP cannot replay inside this stream.
#[derive(Debug)]
pub enum CodexTurnError {
    /// Structured provider refusal, retaining HTTP's status and body.
    Api(CodexApiError),
    /// The connection dropped after model output began, so the outer dropped-stream policy owns retry.
    DroppedMidResponse,
    /// The peer sent an invalid event sequence.
    Protocol(&'static str),
    /// The caller interrupted the active request.
    Interrupted,
}

impl fmt::Display for CodexTurnError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Api(error) => error.fmt(formatter),
            Self::DroppedMidResponse => {
                formatter.write_str("Codex WebSocket dropped after response output began")
            }
            Self::Protocol(message) => {
                write!(formatter, "Codex WebSocket protocol error: {message}")
            }
            Self::Interrupted => formatter.write_str("Codex WebSocket request interrupted"),
        }
    }
}

impl Error for CodexTurnError {}

impl From<CodexApiError> for CodexTurnError {
    fn from(value: CodexApiError) -> Self {
        Self::Api(value)
    }
}

/// Result of opening a Responses turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodexOpen {
    /// The first WebSocket event is pending in the session.
    WebSocket,
    /// The caller must send the original, complete request over HTTP.
    HttpFallback,
}

/// Result of pulling the next streamed event.
#[derive(Debug, Clone, PartialEq)]
pub enum CodexNext {
    /// One Responses event for the normal stream consumer.
    Event(Value),
    /// The caller must discard all pending partial state and replay the original request over HTTP.
    HttpFallback,
    /// A terminal event was already delivered and the stream is complete.
    End,
}

#[derive(Clone)]
struct SentResponse {
    response_id: String,
    fields: Value,
    items: Vec<Value>,
    output: Vec<Value>,
}

impl fmt::Debug for SentResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SentResponse")
            .field("response_id", &"[REDACTED]")
            .field("fields", &"[REDACTED]")
            .field("item_count", &self.items.len())
            .field("output_count", &self.output.len())
            .finish()
    }
}

/// One agent's persistent Codex WebSocket and incremental Responses history.
///
/// This value is deliberately not shared between agents. Its `Debug` output omits the connector,
/// handshake keys, all request history, response identifiers, and output items.
pub struct CodexWebSocket<C: CodexWsConnector> {
    connector: C,
    connection: Option<C::Connection>,
    key: Option<CodexWsHandshake>,
    opened_at: Option<Duration>,
    used_at: Duration,
    now: Duration,
    read_timeout: Option<Duration>,
    sent: Option<SentResponse>,
    active: bool,
    pending: Option<Value>,
    done: bool,
    output_started: bool,
    failures: u8,
    request_fields: Value,
    request_items: Vec<Value>,
    output: Vec<Value>,
}

impl<C: CodexWsConnector> fmt::Debug for CodexWebSocket<C> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CodexWebSocket")
            .field("connected", &self.connection.is_some())
            .field("active", &self.active)
            .field("output_started", &self.output_started)
            .field("failures", &self.failures)
            .field("history", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl<C: CodexWsConnector> CodexWebSocket<C> {
    /// Construct an idle session. Construction itself never opens a socket.
    #[must_use]
    pub fn new(connector: C) -> Self {
        Self {
            connector,
            connection: None,
            key: None,
            opened_at: None,
            used_at: Duration::ZERO,
            now: Duration::ZERO,
            read_timeout: None,
            sent: None,
            active: false,
            pending: None,
            done: false,
            output_started: false,
            failures: 0,
            request_fields: Value::Null,
            request_items: Vec::new(),
            output: Vec::new(),
        }
    }

    /// Number of failed socket turns recorded for this session.
    #[must_use]
    pub const fn failures(&self) -> u8 {
        self.failures
    }

    /// Whether a socket is currently allocated.
    #[must_use]
    pub fn is_connected(&self) -> bool {
        self.connection.is_some()
    }

    /// Open a turn and wait for its first meaningful event.
    ///
    /// `now` is a caller-provided monotonic timestamp, making stale-connection policy testable. On
    /// [`CodexOpen::HttpFallback`], HTTP must receive `body` unmodified rather than the delta frame.
    pub fn open(
        &mut self,
        policy: CodexWebSocketPolicy,
        handshake: &CodexWsHandshake,
        body: &Value,
        read_timeout: Option<Duration>,
        now: Duration,
    ) -> Result<CodexOpen, CodexTurnError> {
        self.now = now;
        self.read_timeout = read_timeout;
        let Some(items) = body.get("input").and_then(Value::as_array) else {
            return Ok(CodexOpen::HttpFallback);
        };
        if !policy.allows_websocket() || self.active || self.failures >= MAX_CODEX_SOCKET_FAILURES {
            return Ok(CodexOpen::HttpFallback);
        }
        let fields = body.as_object().map_or(Value::Null, |object| {
            Value::Object(
                object
                    .iter()
                    .filter(|(name, _)| name.as_str() != "input")
                    .map(|(name, value)| (name.clone(), value.clone()))
                    .collect(),
            )
        });
        self.request_fields = fields;
        self.request_items.clone_from(items);
        self.output.clear();
        self.pending = None;
        self.done = false;
        self.output_started = false;
        self.active = true;
        if self.ensure_connection(handshake).is_err() {
            let _ = self.socket_failure();
            return Ok(CodexOpen::HttpFallback);
        }
        let frame = self.response_create_frame(body);
        let Some(connection) = self.connection.as_mut() else {
            let _ = self.socket_failure();
            return Ok(CodexOpen::HttpFallback);
        };
        if connection.send(&frame).is_err() {
            let _ = self.socket_failure();
            return Ok(CodexOpen::HttpFallback);
        }
        let first_timeout = read_timeout.map_or(CODEX_SOCKET_FIRST_FRAME_TIMEOUT, |timeout| {
            timeout.min(CODEX_SOCKET_FIRST_FRAME_TIMEOUT)
        });
        match self.receive_meaningful(first_timeout) {
            Ok(CodexNext::Event(event)) => {
                self.pending = Some(event);
                Ok(CodexOpen::WebSocket)
            }
            Ok(CodexNext::HttpFallback) => Ok(CodexOpen::HttpFallback),
            Ok(CodexNext::End) => Err(CodexTurnError::Protocol("empty Responses stream")),
            Err(error) => Err(error),
        }
    }

    /// Pull the next event, enforcing pre-output HTTP fallback and post-output no-replay semantics.
    pub fn next_event(
        &mut self,
        read_timeout: Option<Duration>,
    ) -> Result<CodexNext, CodexTurnError> {
        if let Some(event) = self.pending.take() {
            return Ok(CodexNext::Event(event));
        }
        if self.done {
            return Ok(CodexNext::End);
        }
        if !self.active {
            return Err(CodexTurnError::Protocol("no active Responses turn"));
        }
        if read_timeout.is_some() {
            self.read_timeout = read_timeout;
        }
        // The session read timeout governs steady-state receives, as upstream `__next__` passes
        // `self._read_timeout`; only the very first frame is bounded by the 30-second deadline.
        let timeout = read_timeout
            .or(self.read_timeout)
            .unwrap_or(CODEX_SOCKET_FIRST_FRAME_TIMEOUT);
        self.receive_meaningful(timeout)
    }

    /// Reuse or replace the connection according to its handshake, age, state, and liveness.
    fn ensure_connection(&mut self, handshake: &CodexWsHandshake) -> Result<(), ()> {
        let stale = match self.connection.as_ref() {
            None => true,
            Some(connection) => {
                self.key.as_ref() != Some(handshake)
                    || !connection.is_open()
                    || self
                        .opened_at
                        .is_none_or(|opened| self.now.saturating_sub(opened) > CODEX_SOCKET_MAX_AGE)
                    || self.now.saturating_sub(self.used_at) > CODEX_SOCKET_MAX_IDLE
            }
        };
        let probe_required =
            !stale && self.now.saturating_sub(self.used_at) > CODEX_SOCKET_PROBE_IDLE;
        let probe_failed = probe_required
            && self
                .connection
                .as_mut()
                .is_none_or(|connection| !connection.ping(CODEX_SOCKET_PROBE_TIMEOUT));
        if stale || probe_failed {
            self.close_connection();
        }
        if self.connection.is_some() {
            return Ok(());
        }
        let connection = self.connector.connect(handshake).map_err(|_| ())?;
        self.connection = Some(connection);
        self.key = Some(handshake.clone());
        self.opened_at = Some(self.now);
        self.used_at = self.now;
        self.sent = None;
        Ok(())
    }

    fn close_connection(&mut self) {
        if let Some(mut connection) = self.connection.take() {
            connection.close();
        }
        self.key = None;
        self.opened_at = None;
        self.sent = None;
    }

    fn response_create_frame(&self, body: &Value) -> Value {
        let mut frame = body.as_object().cloned().unwrap_or_default();
        let _ = frame.insert(
            "type".to_owned(),
            Value::String("response.create".to_owned()),
        );
        let has_previous = frame.contains_key("previous_response_id");
        let incremental = (!has_previous)
            .then_some(self.sent.as_ref())
            .flatten()
            .filter(|sent| sent.fields == self.request_fields)
            .and_then(|sent| {
                let prefix = sent.items.len();
                let end = prefix.checked_add(sent.output.len())?;
                if end < self.request_items.len()
                    && self.request_items.get(..prefix) == Some(sent.items.as_slice())
                    && self.request_items.get(prefix..end).is_some_and(|replayed| {
                        replayed.len() == sent.output.len()
                            && replayed
                                .iter()
                                .zip(&sent.output)
                                .all(|(replay, produced)| item_replays(produced, replay))
                    })
                {
                    Some((sent.response_id.clone(), end))
                } else {
                    None
                }
            });
        if let Some((response_id, start)) = incremental {
            let _ = frame.insert(
                "previous_response_id".to_owned(),
                Value::String(response_id),
            );
            let _ = frame.insert(
                "input".to_owned(),
                Value::Array(self.request_items.iter().skip(start).cloned().collect()),
            );
        }
        Value::Object(frame)
    }

    fn receive_meaningful(&mut self, mut timeout: Duration) -> Result<CodexNext, CodexTurnError> {
        let mut metadata_frames = 0_usize;
        loop {
            let received = {
                let Some(connection) = self.connection.as_mut() else {
                    return self.socket_read_failure();
                };
                connection.receive(timeout)
            };
            let Ok(Some(event)) = received else {
                return self.socket_read_failure();
            };
            let kind = event
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if kind.starts_with("codex.") || kind.starts_with("responsesapi.") {
                metadata_frames = metadata_frames.saturating_add(1);
                if metadata_frames > MAX_METADATA_FRAMES {
                    self.abort_active();
                    return Err(CodexTurnError::Protocol("too many metadata frames"));
                }
                // Metadata frames carry no model output; the wait for the next event follows the
                // session read timeout (upstream `codex_websocket.py::_receive`), not the 30-second
                // first-frame deadline, so a long post-metadata gap is not a dropped response.
                timeout = self
                    .read_timeout
                    .unwrap_or(CODEX_SOCKET_FIRST_FRAME_TIMEOUT);
                continue;
            }
            if kind == "error" {
                return self.receive_error(&event);
            }
            if matches!(
                kind,
                "response.output_item.done"
                    | "response.output_text.delta"
                    | "response.completed"
                    | "response.incomplete"
                    | "response.failed"
            ) || !matches!(
                kind,
                "response.created" | "response.queued" | "response.in_progress" | "keepalive"
            ) {
                self.output_started = true;
            }
            if kind == "response.output_item.done"
                && let Some(item) = event.get("item")
            {
                self.output.push(item.clone());
            }
            if matches!(
                kind,
                "response.completed" | "response.incomplete" | "response.failed"
            ) {
                let response_id = (kind == "response.completed")
                    .then(|| {
                        event
                            .get("response")
                            .and_then(|response| response.get("id"))
                            .and_then(Value::as_str)
                    })
                    .flatten()
                    .map(str::to_owned);
                self.finish(response_id);
                self.done = true;
                return Ok(CodexNext::Event(event));
            }
            return Ok(CodexNext::Event(event));
        }
    }

    fn receive_error(&mut self, event: &Value) -> Result<CodexNext, CodexTurnError> {
        let error = event.get("error").filter(|value| value.is_object());
        let code = error
            .and_then(|value| value.get("code"))
            .or_else(|| event.get("code"))
            .and_then(Value::as_str);
        let status = event
            .get("status")
            .or_else(|| event.get("status_code"))
            .and_then(Value::as_u64);
        let connection_error = code.is_some_and(|code| {
            matches!(
                code,
                "previous_response_not_found" | "websocket_connection_limit_reached"
            )
        });
        let vague_refusal = status == Some(400) && code.is_none() && !self.output_started;
        if connection_error || vague_refusal {
            return self.socket_read_failure();
        }
        self.abort_active();
        Err(CodexApiError::from_event(event).into())
    }

    fn finish(&mut self, response_id: Option<String>) {
        self.active = false;
        self.used_at = self.now;
        self.sent = response_id.map(|response_id| SentResponse {
            response_id,
            fields: self.request_fields.clone(),
            items: self.request_items.clone(),
            output: self.output.clone(),
        });
    }

    fn socket_failure(&mut self) -> CodexNext {
        let had_output = self.output_started;
        self.abort_active();
        self.failures = self.failures.saturating_add(1);
        if had_output {
            self.done = true;
            CodexNext::End
        } else {
            CodexNext::HttpFallback
        }
    }

    fn socket_read_failure(&mut self) -> Result<CodexNext, CodexTurnError> {
        let had_output = self.output_started;
        let next = self.socket_failure();
        if had_output {
            Err(CodexTurnError::DroppedMidResponse)
        } else {
            Ok(next)
        }
    }

    fn abort_active(&mut self) {
        self.active = false;
        self.pending = None;
        self.close_connection();
    }

    /// Interrupt the active turn, reset delta history, and close the socket without charging a failure.
    pub fn interrupt(&mut self) {
        self.abort_active();
        self.done = true;
    }

    /// Tear down the active turn like a transport failure and charge one socket failure.
    ///
    /// A watchdog or kill-driven abort must count toward [`MAX_CODEX_SOCKET_FAILURES`] so a session
    /// that keeps dying mid-turn retires to HTTP instead of retrying sockets indefinitely. The
    /// returned action is the same one a transport failure produces: [`CodexNext::End`] once model
    /// output began (the stream cannot be replayed), else [`CodexNext::HttpFallback`].
    pub fn abort_with_failure(&mut self) -> CodexNext {
        self.socket_failure()
    }

    /// Close the persistent connection and clear all retained delta state.
    pub fn close(&mut self) {
        self.abort_active();
        self.done = true;
    }
}

impl<C: CodexWsConnector> Drop for CodexWebSocket<C> {
    fn drop(&mut self) {
        self.close();
    }
}

fn item_replays(produced: &Value, replayed: &Value) -> bool {
    match (produced, replayed) {
        (Value::Object(produced), Value::Object(replayed)) => {
            let keys = produced
                .keys()
                .chain(replayed.keys())
                .collect::<BTreeSet<_>>();
            keys.into_iter()
                .all(|key| match (produced.get(key), replayed.get(key)) {
                    (Some(produced), Some(replayed)) => item_replays(produced, replayed),
                    (produced, replayed) => {
                        matches!(key.as_str(), "id" | "status")
                            || produced.is_none_or(empty_json_value)
                                && replayed.is_none_or(empty_json_value)
                    }
                })
        }
        (Value::Array(produced), Value::Array(replayed)) => {
            produced.len() == replayed.len()
                && produced
                    .iter()
                    .zip(replayed)
                    .all(|(produced, replayed)| item_replays(produced, replayed))
        }
        _ => produced == replayed,
    }
}

fn empty_json_value(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(value) => !value,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(value) => value.is_empty(),
        Value::Array(value) => value.is_empty(),
        Value::Object(value) => value.is_empty(),
    }
}

/// MiniMax access and refresh token pair. All formatting is redacted.
#[derive(Clone, PartialEq, Eq)]
pub struct MinimaxGrant {
    /// OAuth access token.
    pub access_token: Zeroizing<String>,
    /// Single-use OAuth refresh token.
    pub refresh_token: Zeroizing<String>,
    /// Access-token expiry as Unix seconds.
    pub expires_at_unix: i64,
}

impl MinimaxGrant {
    /// Whether the access token outlives the refresh skew at `now_unix`.
    #[must_use]
    pub fn is_fresh(&self, now_unix: i64) -> bool {
        !self.access_token.is_empty()
            && !self.refresh_token.is_empty()
            && self
                .expires_at_unix
                .checked_sub(now_unix)
                .is_some_and(|remaining| remaining > MINIMAX_REFRESH_SKEW_SECONDS)
    }

    fn quarantined() -> Self {
        Self {
            access_token: Zeroizing::new(String::new()),
            refresh_token: Zeroizing::new(String::new()),
            expires_at_unix: 0,
        }
    }
}

impl fmt::Debug for MinimaxGrant {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxGrant")
            .field("access_token", &"[REDACTED]")
            .field("refresh_token", &"[REDACTED]")
            .field("expires_at_unix", &self.expires_at_unix)
            .finish()
    }
}

/// A grant together with the exact store selected by the locked read.
#[derive(Clone)]
pub struct MinimaxOwnedGrant<O> {
    /// Owning store identity. This is never recomputed during save.
    pub owner: O,
    /// Credentials loaded from that store.
    pub grant: MinimaxGrant,
}

impl<O: fmt::Debug> fmt::Debug for MinimaxOwnedGrant<O> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MinimaxOwnedGrant")
            .field("owner", &self.owner)
            .field("grant", &self.grant)
            .finish()
    }
}

/// Fail-closed MiniMax storage and refresh errors without credential-bearing text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinimaxAuthError {
    /// No login is available.
    NotLoggedIn,
    /// Refresh is required but no refresh token exists.
    MissingRefreshToken,
    /// Reading, probing, or writing the selected store failed.
    StoreUnavailable(&'static str),
    /// The authorization server rejected refresh.
    RefreshRejected {
        /// Whether local credentials must be quarantined and the user must sign in again.
        relogin_required: bool,
    },
}

impl fmt::Display for MinimaxAuthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotLoggedIn => formatter.write_str("MiniMax OAuth login is not available"),
            Self::MissingRefreshToken => {
                formatter.write_str("MiniMax OAuth refresh token is missing")
            }
            Self::StoreUnavailable(operation) => {
                write!(
                    formatter,
                    "MiniMax credential store failed during {operation}"
                )
            }
            Self::RefreshRejected {
                relogin_required: true,
            } => formatter.write_str("MiniMax OAuth refresh was rejected; sign in again"),
            Self::RefreshRejected {
                relogin_required: false,
            } => formatter.write_str("MiniMax OAuth refresh failed"),
        }
    }
}

impl Error for MinimaxAuthError {}

/// Storage and network operations required by [`minimax_fresh_grant`].
pub trait MinimaxRefreshBackend {
    /// Stable identity of an owning store.
    type Owner: Clone + Eq;

    /// Read the active profile's effective login under only the active profile's lock.
    fn read_active(&mut self) -> Result<Option<MinimaxOwnedGrant<Self::Owner>>, MinimaxAuthError>;
    /// Lock the already selected owner and re-read its login.
    fn read_owner(&mut self, owner: &Self::Owner)
    -> Result<Option<MinimaxGrant>, MinimaxAuthError>;
    /// Prove that an atomic replacement can be persisted before spending the refresh token.
    fn probe_atomic_write(
        &mut self,
        owner: &Self::Owner,
        reserve_bytes: usize,
    ) -> Result<(), MinimaxAuthError>;
    /// Exchange the single-use grant for a new pair.
    fn refresh(&mut self, current: &MinimaxGrant) -> Result<MinimaxGrant, MinimaxAuthError>;
    /// Save only to the selected owner.
    fn save_owner(
        &mut self,
        owner: &Self::Owner,
        grant: &MinimaxGrant,
    ) -> Result<(), MinimaxAuthError>;
}

/// Return a fresh login without locking a borrowed store unless refresh is actually needed.
///
/// The owner is chosen once from the first read. Refresh re-reads under that owner's lock, probes
/// saveability before the exchange, and saves the new pair or terminal quarantine to that same owner.
pub fn minimax_fresh_grant<B: MinimaxRefreshBackend>(
    backend: &mut B,
    now_unix: i64,
    force: bool,
) -> Result<MinimaxGrant, MinimaxAuthError> {
    let Some(selected) = backend.read_active()? else {
        return Err(MinimaxAuthError::NotLoggedIn);
    };
    if !force && selected.grant.is_fresh(now_unix) {
        return Ok(selected.grant);
    }
    let owner = selected.owner;
    let Some(current) = backend.read_owner(&owner)? else {
        return Err(MinimaxAuthError::NotLoggedIn);
    };
    if current.access_token.is_empty() {
        return Err(MinimaxAuthError::NotLoggedIn);
    }
    // Upstream `_refresh_minimax_oauth_state` refuses a missing refresh token before any
    // freshness skip: a login that cannot be renewed must force re-authentication now, forced
    // or not, instead of being returned as fresh.
    if current.refresh_token.is_empty() {
        return Err(MinimaxAuthError::MissingRefreshToken);
    }
    if !force && current.is_fresh(now_unix) {
        return Ok(current);
    }
    backend.probe_atomic_write(&owner, MINIMAX_SAVE_RESERVE_BYTES)?;
    match backend.refresh(&current) {
        Ok(refreshed) => {
            backend.save_owner(&owner, &refreshed)?;
            Ok(refreshed)
        }
        Err(error) => {
            if matches!(
                error,
                MinimaxAuthError::RefreshRejected {
                    relogin_required: true
                }
            ) {
                let _discarded = backend.save_owner(&owner, &MinimaxGrant::quarantined());
            }
            Err(error)
        }
    }
}

/// Whether a mirrored MiniMax OAuth pool row must be pruned with its backing login.
#[must_use]
pub fn minimax_mirror_is_stale(provider: &str, source: &str, backing_login_exists: bool) -> bool {
    !backing_login_exists && provider == "minimax-oauth" && source == "oauth"
}

/// Case-insensitive response headers used by retry parsing.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RetryHeaders(BTreeMap<String, String>);

impl RetryHeaders {
    /// Insert one header, replacing any ASCII-case variant.
    pub fn insert(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let name = name.into();
        self.0
            .retain(|candidate, _| !candidate.eq_ignore_ascii_case(&name));
        self.0.insert(name, value.into());
    }

    /// Construct from header pairs.
    #[must_use]
    pub fn from_pairs<const N: usize>(pairs: [(&str, &str); N]) -> Self {
        let mut headers = Self::default();
        for (name, value) in pairs {
            headers.insert(name, value);
        }
        headers
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(candidate, _)| candidate.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

impl fmt::Debug for RetryHeaders {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("RetryHeaders")
            .field(&self.0.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Parse provider retry hints with millisecond precedence, sub-second flooring, and a bounded cap.
///
/// Malformed or non-finite `retry-after-ms` values fall back to `Retry-After`. A positive delay below
/// one second becomes one second; zero stays zero. HTTP dates are interpreted relative to `now_unix`.
#[must_use]
pub fn parse_retry_after(headers: &RetryHeaders, now_unix: i64, cap: Duration) -> Option<Duration> {
    let from_seconds = |seconds: f64| {
        let seconds = seconds.max(0.0).min(cap.as_secs_f64());
        Duration::try_from_secs_f64(seconds).ok()
    };
    let from_millis = headers
        .get("retry-after-ms")
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite())
        .and_then(|millis| {
            if millis > 0.0 {
                from_seconds((millis / 1000.0).max(1.0))
            } else {
                Some(Duration::ZERO)
            }
        });
    let raw = from_millis.or_else(|| {
        let value = headers.get("retry-after")?.trim();
        if let Ok(seconds) = value.parse::<f64>() {
            return seconds.is_finite().then(|| from_seconds(seconds)).flatten();
        }
        OffsetDateTime::parse(value, &Rfc2822)
            .ok()
            .and_then(|date| {
                let seconds = date.unix_timestamp().saturating_sub(now_unix).max(0);
                u64::try_from(seconds)
                    .ok()
                    .map(Duration::from_secs)
                    .map(|delay| delay.min(cap))
            })
    });
    raw.map(|delay| delay.min(cap))
}

/// Copy supported quota reset hints from a raw Responses event or failed response error object.
#[must_use]
pub fn responses_reset_fields(event: &Value) -> BTreeMap<String, Value> {
    let mut fields = BTreeMap::new();
    for source in [Some(event), event.get("error")].into_iter().flatten() {
        let Some(object) = source.as_object() else {
            continue;
        };
        for key in ["resets_at", "reset_at", "resets_in_seconds", "retry_after"] {
            if let Some(value) = object.get(key).filter(|value| match value {
                Value::String(value) => !value.is_empty(),
                Value::Number(_) => true,
                _ => false,
            }) {
                fields.insert(key.to_owned(), value.clone());
            }
        }
    }
    fields
}

/// Build the HTTP-success failure object for a failed, cancelled, or incomplete Responses turn.
#[must_use]
pub fn failed_responses_error(event: &Value) -> Option<BTreeMap<String, Value>> {
    let response = event.get("response").unwrap_or(event);
    let error_value = response.get("error")?;
    let error = error_value.as_object()?;
    let mut result = BTreeMap::new();
    for key in ["code", "message", "type"] {
        if let Some(value) = error
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            result.insert(key.to_owned(), Value::String(value.to_owned()));
        }
    }
    if !result.contains_key("code")
        && error.get("type").and_then(Value::as_str) == Some("usage_limit_reached")
    {
        let _ = result.insert(
            "code".to_owned(),
            Value::String("usage_limit_reached".to_owned()),
        );
    }
    result.extend(responses_reset_fields(response));
    result.extend(responses_reset_fields(error_value));
    Some(result)
}

/// Recovery action for a failed provider turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderRecovery {
    /// Compact the conversation and retry without treating the turn as permanently failed.
    CompactAndRetry,
    /// Apply ordinary fatal/non-compaction error handling.
    Other,
}

/// Classify context-length and provider message-count failures that compaction can repair.
#[must_use]
pub fn provider_recovery(status: u16, message: &str) -> ProviderRecovery {
    if status == 400 && is_compaction_trigger(message) {
        ProviderRecovery::CompactAndRetry
    } else {
        ProviderRecovery::Other
    }
}

/// Return whether an error describes history that compaction can shorten.
#[must_use]
pub fn is_compaction_trigger(message: &str) -> bool {
    let lowered = message.to_lowercase();
    lowered.contains("prompt too long")
        || lowered.contains("prompt is too long")
        || is_message_count_cap(&lowered)
}

fn is_message_count_cap(lowered: &str) -> bool {
    ["'messages': array too long", "'input': array too long"]
        .iter()
        .any(|pattern| lowered.contains(pattern))
}

/// Parse a small set of explicit token-window statements, never a message-count cap.
#[must_use]
pub fn stated_context_window(message: &str) -> Option<u32> {
    let lowered = message.to_lowercase();
    if is_message_count_cap(&lowered) {
        return None;
    }
    for prefix in ["maximum context length", "context window"] {
        let Some(start) = lowered.find(prefix) else {
            continue;
        };
        let tail = lowered.get(start + prefix.len()..).unwrap_or_default();
        let digits = tail
            .trim_start_matches(|character: char| !character.is_ascii_digit())
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>();
        if let Ok(value) = digits.parse::<u32>()
            && (1024..=10_000_000).contains(&value)
        {
            return Some(value);
        }
    }
    None
}

/// Whether open work remains active after a compaction summary.
#[must_use]
pub const fn open_work_continues_after_compaction(
    has_following_message_notice_or_tool_result: bool,
    cancelled_or_replaced: bool,
) -> bool {
    has_following_message_notice_or_tool_result && !cancelled_or_replaced
}

/// The phase of one announced message item in a Codex Responses stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodexMessagePhase {
    /// The final answer.
    Answer,
    /// Mid-turn narration, never the final answer.
    Commentary,
    /// Reasoning text.
    Analysis,
}

/// One event of a Codex Responses stream, reduced to what the cut-answer state machine reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodexStreamEvent {
    /// `response.output_item.added` with a message item of the given phase and id.
    MessageAdded {
        /// The announced message's id.
        item_id: String,
        /// The message phase, when the item names one.
        phase: Option<CodexMessagePhase>,
    },
    /// `response.output_item.added` with a non-message item.
    OtherItemAdded,
    /// `response.output_item.done` with a message item of the given phase.
    MessageDone {
        /// The finished message's phase, when the item names one.
        phase: Option<CodexMessagePhase>,
    },
    /// `response.output_item.done` with a non-message item.
    OtherItemDone,
    /// `response.output_text.delta` carrying `delta` for `item_id`.
    TextDelta {
        /// The delta's item id, when the event names one.
        item_id: Option<String>,
        /// The streamed text.
        delta: String,
    },
    /// `response.output_text.done` for `item_id`.
    TextDone {
        /// The done event's item id, when it names one.
        item_id: Option<String>,
    },
    /// `response.refusal.delta` carrying `delta`.
    RefusalDelta {
        /// The streamed refusal text.
        delta: String,
    },
    /// A terminal frame (`response.completed`, `response.incomplete`, or `response.failed`).
    Terminal,
    /// A function call was announced.
    FunctionCall,
    /// A custom tool call finished.
    CustomToolCallDone,
}

/// The cut-answer state of one Codex Responses stream.
///
/// Ports `agent/codex_runtime.py::_CodexResponseAssembler`: an announced answer that neither
/// finished nor reached a terminal frame stopped mid-sentence, and its text must be continued
/// rather than asked again from the start.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CodexAnswerAssembler {
    saw_answer_item_added: bool,
    answer_open: bool,
    active_text_item_started: bool,
    text_deltas: Vec<String>,
    unsettled_text: Vec<String>,
    has_tool_calls: bool,
    custom_tool_calls: usize,
    message_phases: BTreeMap<String, Option<CodexMessagePhase>>,
    active_message_phase: Option<CodexMessagePhase>,
    saw_terminal: bool,
}

impl CodexAnswerAssembler {
    /// An empty assembler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one stream event.
    pub fn feed(&mut self, event: &CodexStreamEvent) {
        match event {
            CodexStreamEvent::MessageAdded { item_id, phase } => {
                self.active_message_phase = *phase;
                self.active_text_item_started = false;
                let _ = self.message_phases.insert(item_id.clone(), *phase);
                if !matches!(
                    phase,
                    Some(CodexMessagePhase::Commentary | CodexMessagePhase::Analysis)
                ) {
                    self.saw_answer_item_added = true;
                    self.answer_open = true;
                }
            }
            CodexStreamEvent::OtherItemAdded => {
                self.active_message_phase = None;
            }
            CodexStreamEvent::MessageDone { phase } => {
                if !matches!(
                    phase,
                    Some(CodexMessagePhase::Commentary | CodexMessagePhase::Analysis)
                ) {
                    self.answer_open = false;
                    self.unsettled_text.clear();
                }
            }
            CodexStreamEvent::OtherItemDone => {}
            CodexStreamEvent::TextDelta { item_id, delta } => {
                if delta.is_empty() {
                    return;
                }
                let phase = item_id
                    .as_deref()
                    .and_then(|id| self.message_phases.get(id))
                    .map_or(self.active_message_phase, |phase| *phase);
                if matches!(
                    phase,
                    Some(CodexMessagePhase::Commentary | CodexMessagePhase::Analysis)
                ) {
                    return;
                }
                let mut delta_text = delta.clone();
                if !self.active_text_item_started {
                    if !self.text_deltas.is_empty() {
                        delta_text = format!("\n\n{delta_text}");
                    }
                    self.active_text_item_started = true;
                }
                self.text_deltas.push(delta_text.clone());
                self.unsettled_text.push(delta_text);
                self.answer_open = true;
            }
            CodexStreamEvent::TextDone { item_id } => {
                let phase = item_id
                    .as_deref()
                    .and_then(|id| self.message_phases.get(id))
                    .map_or(self.active_message_phase, |phase| *phase);
                self.answer_open = self.answer_open
                    && matches!(
                        phase,
                        Some(CodexMessagePhase::Commentary | CodexMessagePhase::Analysis)
                    );
            }
            CodexStreamEvent::RefusalDelta { delta } => {
                if !delta.is_empty() {
                    self.text_deltas.push(delta.clone());
                    self.unsettled_text.push(delta.clone());
                }
            }
            CodexStreamEvent::Terminal => {
                self.saw_terminal = true;
            }
            CodexStreamEvent::FunctionCall => {
                self.has_tool_calls = true;
            }
            CodexStreamEvent::CustomToolCallDone => {
                self.custom_tool_calls += 1;
            }
        }
    }

    /// Whether the assembler holds an answer worth continuing: text of an announced answer
    /// arrived, and no client tool call whose loss a continuation would hide.
    #[must_use]
    pub fn holds_answer(&self) -> bool {
        self.saw_answer_item_added
            && !self.text_deltas.is_empty()
            && !self.has_tool_calls
            && self.custom_tool_calls == 0
    }

    /// The stream's cut-answer result.
    #[must_use]
    pub fn result(&self) -> CodexAnswerResult {
        let cut_answer = !self.saw_terminal && self.answer_open && self.holds_answer();
        let cut_text = if cut_answer {
            self.unsettled_text.concat()
        } else {
            String::new()
        };
        CodexAnswerResult {
            cut_answer,
            cut_text,
            saw_terminal: self.saw_terminal,
            holds_answer: self.holds_answer(),
        }
    }
}

/// The cut-answer result of one Codex Responses stream.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CodexAnswerResult {
    /// Whether an announced answer stopped mid-sentence.
    pub cut_answer: bool,
    /// The answer text no done message item carries yet.
    pub cut_text: String,
    /// Whether a terminal frame arrived.
    pub saw_terminal: bool,
    /// Whether the assembler holds an answer worth continuing.
    pub holds_answer: bool,
}

/// Whether a stream exception may be swallowed because a watchdog ended the silent connection
/// and the assembler holds an answer: the answer text is kept either way.
///
/// Ports `_consume_codex_event_stream`'s `ended_by_us` guard: `None` (no watchdog) or a
/// watchdog that did not kill the connection re-raises, and so does an assembler with no
/// answer to keep.
#[must_use]
pub fn swallow_stream_error(ended_by_us: Option<bool>, holds_answer: bool) -> bool {
    ended_by_us == Some(true) && holds_answer
}

/// The facts `_settle_unended_answer` reads about one ended Codex stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct UnendedAnswerFacts {
    /// Whether a terminal frame arrived.
    pub saw_terminal: bool,
    /// Whether an announced answer stopped mid-sentence.
    pub cut_answer: bool,
    /// Whether the user interrupted the request.
    pub interrupted: bool,
    /// Whether a watchdog killed the silent connection.
    pub killed: bool,
    /// Whether the endpoint is OpenAI's own.
    pub official_openai_host: bool,
    /// Whether the endpoint is the official Codex backend.
    pub official_codex_base_url: bool,
}

/// The decision `_settle_unended_answer` makes for a stream that ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnendedAnswerDecision {
    /// A terminal frame arrived: the endpoint is remembered as one that finishes its answers.
    SawTerminal,
    /// The answer was cut and must be continued.
    Continue {
        /// The stub id the turn loop stamps on the response.
        stub_id: &'static str,
        /// Whether the server or a proxy closed the stream cleanly, with no transport
        /// exception.
        clean_eof: bool,
    },
    /// The answer was cut but the endpoint may just end this way: deliver the text as received.
    DeliverAsReceived,
    /// Nothing to settle: no terminal frame and no cut answer, or the user interrupted.
    Nothing,
}

/// Decide what to do with a Codex Responses stream that ended.
///
/// An announced answer that neither finished nor reached a terminal frame stopped
/// mid-sentence: mark it for the turn loop to continue, like a dropped chat stream. The text
/// is already on screen, so it is never asked again from the start. It was cut when a watchdog
/// ended the silent stream (`killed`), or when the endpoint always sends a final event and did
/// not: OpenAI's own, and any seen sending one in this session. Any other endpoint may just end
/// its answers this way, so the text stands.
#[must_use]
pub fn settle_unended_answer(
    facts: UnendedAnswerFacts,
    endpoint: &str,
    seen_endpoints: &mut BTreeSet<String>,
) -> UnendedAnswerDecision {
    if facts.saw_terminal {
        let _ = seen_endpoints.insert(endpoint.to_owned());
        return UnendedAnswerDecision::SawTerminal;
    }
    if !facts.cut_answer || facts.interrupted {
        return UnendedAnswerDecision::Nothing;
    }
    let continue_answer = facts.killed
        || seen_endpoints.contains(endpoint)
        || facts.official_openai_host
        || facts.official_codex_base_url;
    if !continue_answer {
        return UnendedAnswerDecision::DeliverAsReceived;
    }
    UnendedAnswerDecision::Continue {
        stub_id: crate::stream_recovery::PARTIAL_STREAM_STUB_ID,
        clean_eof: !facts.killed,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use serde_json::json;

    use super::*;

    struct MockConnection {
        replies: VecDeque<Result<Option<Value>, String>>,
        sent: Arc<Mutex<Vec<Value>>>,
        closes: Arc<AtomicUsize>,
        open: bool,
        ping: bool,
    }

    impl CodexWsConnection for MockConnection {
        fn send(&mut self, frame: &Value) -> Result<(), String> {
            self.sent.lock().unwrap().push(frame.clone());
            Ok(())
        }

        fn receive(&mut self, _timeout: Duration) -> Result<Option<Value>, String> {
            self.replies
                .pop_front()
                .unwrap_or_else(|| Err("no reply".to_owned()))
        }

        fn is_open(&self) -> bool {
            self.open
        }

        fn ping(&mut self, _timeout: Duration) -> bool {
            self.ping
        }

        fn close(&mut self) {
            self.open = false;
            self.closes.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct MockConnector {
        connections: VecDeque<MockConnection>,
        opens: Arc<AtomicUsize>,
    }

    impl CodexWsConnector for MockConnector {
        type Connection = MockConnection;

        fn connect(&mut self, _handshake: &CodexWsHandshake) -> Result<Self::Connection, String> {
            self.opens.fetch_add(1, Ordering::SeqCst);
            self.connections
                .pop_front()
                .ok_or_else(|| "no connection".to_owned())
        }
    }

    fn completed(id: &str, items: &[Value]) -> Vec<Result<Option<Value>, String>> {
        let mut replies = vec![Ok(Some(json!({
            "type": "response.created", "response": {"id": id}
        })))];
        replies.extend(items.iter().enumerate().map(|(index, item)| {
            Ok(Some(json!({
                "type": "response.output_item.done", "output_index": index, "item": item
            })))
        }));
        replies.push(Ok(Some(json!({
            "type": "response.completed", "response": {"id": id}
        }))));
        replies
    }

    type Harness = (
        CodexWebSocket<MockConnector>,
        Arc<AtomicUsize>,
        Arc<Mutex<Vec<Value>>>,
        Arc<AtomicUsize>,
    );

    fn harness(batches: Vec<Vec<Result<Option<Value>, String>>>) -> Harness {
        let opens = Arc::new(AtomicUsize::new(0));
        let sent = Arc::new(Mutex::new(Vec::new()));
        let closes = Arc::new(AtomicUsize::new(0));
        let connections = batches
            .into_iter()
            .map(|replies| MockConnection {
                replies: replies.into(),
                sent: Arc::clone(&sent),
                closes: Arc::clone(&closes),
                open: true,
                ping: true,
            })
            .collect();
        let session = CodexWebSocket::new(MockConnector {
            connections,
            opens: Arc::clone(&opens),
        });
        (session, opens, sent, closes)
    }

    fn handshake(token: &str) -> CodexWsHandshake {
        CodexWsHandshake::new(
            "wss://codex.example.invalid/responses",
            BTreeMap::from([("Authorization".to_owned(), format!("Bearer {token}"))]),
        )
        .unwrap()
    }

    fn body(items: &[Value]) -> Value {
        json!({"model": "unit-model", "store": false, "input": items})
    }

    fn drain(session: &mut CodexWebSocket<MockConnector>) {
        loop {
            match session.next_event(None).unwrap() {
                CodexNext::Event(_) => {}
                CodexNext::End => break,
                CodexNext::HttpFallback => panic!("unexpected HTTP fallback"),
            }
        }
    }

    #[test]
    fn disabled_or_incompatible_websocket_policy_never_opens_a_socket() {
        let (mut session, opens, _, _) = harness(Vec::new());
        for change in 0..7 {
            let mut policy = CodexWebSocketPolicy::default();
            match change {
                0 => policy.codex_websocket = false,
                1 => policy.chatgpt_login_route = false,
                2 => policy.official_endpoint = false,
                3 => policy.has_extra_query = true,
                4 => policy.has_custom_http_client = true,
                5 => policy.has_http_response_observer = true,
                _ => policy.proxy_supported = false,
            }
            assert_eq!(
                session
                    .open(
                        policy,
                        &handshake("unit-token"),
                        &body(&[json!({"role": "user"})]),
                        None,
                        Duration::ZERO,
                    )
                    .unwrap(),
                CodexOpen::HttpFallback
            );
        }
        assert_eq!(opens.load(Ordering::SeqCst), 0);
        assert!(!session.is_connected());
    }

    #[test]
    fn only_a_provable_history_extension_sends_new_items() {
        let produced = json!({
            "type": "function_call", "id": "server-item", "status": "completed",
            "call_id": "call-1", "name": "read_file", "arguments": "{}", "annotations": []
        });
        let replay = json!({
            "type": "function_call", "call_id": "call-1", "name": "read_file", "arguments": "{}"
        });
        let user = json!({"type": "message", "role": "user", "content": "read"});
        let result = json!({"type": "function_call_output", "call_id": "call-1", "output": "done"});
        let second_answer = json!({"type": "message", "role": "assistant", "content": []});
        let (mut session, opens, sent, _) = harness(vec![
            [
                completed("response-1", &[produced]),
                completed("response-2", std::slice::from_ref(&second_answer)),
                completed("response-3", &[]),
            ]
            .concat(),
        ]);
        let key = handshake("unit-token");
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &key,
                    &body(std::slice::from_ref(&user)),
                    None,
                    Duration::ZERO,
                )
                .unwrap(),
            CodexOpen::WebSocket
        );
        drain(&mut session);
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &key,
                    &body(&[user.clone(), replay.clone(), result.clone()]),
                    None,
                    Duration::from_secs(1),
                )
                .unwrap(),
            CodexOpen::WebSocket
        );
        drain(&mut session);
        let altered = json!({"type": "message", "role": "assistant", "content": "changed"});
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &key,
                    &body(&[user, replay, result.clone(), altered]),
                    None,
                    Duration::from_secs(2),
                )
                .unwrap(),
            CodexOpen::WebSocket
        );
        drain(&mut session);

        let frames = sent.lock().unwrap();
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0]["input"].as_array().unwrap().len(), 1);
        assert_eq!(frames[1]["previous_response_id"], "response-1");
        assert_eq!(frames[1]["input"], json!([result]));
        assert!(frames[2].get("previous_response_id").is_none());
        assert_eq!(frames[2]["input"].as_array().unwrap().len(), 4);
        assert_eq!(opens.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn changed_non_input_fields_force_full_history_on_the_same_socket() {
        let item = json!({"type": "reasoning", "summary": []});
        let (mut session, opens, sent, _) = harness(vec![
            [
                completed("response-1", std::slice::from_ref(&item)),
                completed("response-2", &[]),
            ]
            .concat(),
        ]);
        let key = handshake("unit-token");
        let user = json!({"type": "message", "role": "user"});
        session
            .open(
                CodexWebSocketPolicy::default(),
                &key,
                &body(std::slice::from_ref(&user)),
                None,
                Duration::ZERO,
            )
            .unwrap();
        drain(&mut session);
        let mut next = body(&[user, item, json!({"type": "message", "role": "user"})]);
        next["instructions"] = json!("be thorough");
        session
            .open(
                CodexWebSocketPolicy::default(),
                &key,
                &next,
                None,
                Duration::from_secs(1),
            )
            .unwrap();
        drain(&mut session);
        let frames = sent.lock().unwrap();
        assert!(frames[1].get("previous_response_id").is_none());
        assert_eq!(frames[1]["input"].as_array().unwrap().len(), 3);
        assert_eq!(opens.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn changed_credential_reconnects_and_cannot_reuse_delta_history() {
        let item = json!({"type": "function_call", "call_id": "call-1"});
        let (mut session, opens, sent, _) = harness(vec![
            completed("response-1", std::slice::from_ref(&item)),
            completed("response-2", &[]),
        ]);
        let user = json!({"type": "message", "role": "user"});
        session
            .open(
                CodexWebSocketPolicy::default(),
                &handshake("first-unit-token"),
                &body(std::slice::from_ref(&user)),
                None,
                Duration::ZERO,
            )
            .unwrap();
        drain(&mut session);
        session
            .open(
                CodexWebSocketPolicy::default(),
                &handshake("second-unit-token"),
                &body(&[user, item, json!({"type": "message", "role": "user"})]),
                None,
                Duration::from_secs(1),
            )
            .unwrap();
        drain(&mut session);
        assert_eq!(opens.load(Ordering::SeqCst), 2);
        let frames = sent.lock().unwrap();
        assert!(frames[1].get("previous_response_id").is_none());
    }

    #[test]
    fn transport_drops_fall_back_twice_then_leave_the_session_on_http() {
        let (mut session, opens, _, _) = harness(vec![Vec::new(), Vec::new(), Vec::new()]);
        for expected_failures in 1..=2_u8 {
            assert_eq!(
                session
                    .open(
                        CodexWebSocketPolicy::default(),
                        &handshake("unit-token"),
                        &body(&[json!({"role": "user"})]),
                        None,
                        Duration::ZERO,
                    )
                    .unwrap(),
                CodexOpen::HttpFallback
            );
            assert_eq!(session.failures(), expected_failures);
        }
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &handshake("unit-token"),
                    &body(&[json!({"role": "user"})]),
                    None,
                    Duration::ZERO,
                )
                .unwrap(),
            CodexOpen::HttpFallback
        );
        assert_eq!(opens.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn vague_bad_request_falls_back_but_coded_error_keeps_http_status_and_headers() {
        let vague = vec![Ok(Some(json!({
            "type": "error", "status": 400,
            "error": {"type": "invalid_request_error", "code": null, "message": "refused"}
        })))];
        let coded = vec![Ok(Some(json!({
            "type": "error", "status": 429,
            "headers": {"Retry-After": "90", "Authorization": "must-not-be-logged"},
            "error": {"type": "usage_limit_reached", "code": "usage_limit_reached", "message": "limited"}
        })))];
        let (mut session, _, _, _) = harness(vec![vague, coded]);
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &handshake("unit-token"),
                    &body(&[json!({"role": "user"})]),
                    None,
                    Duration::ZERO,
                )
                .unwrap(),
            CodexOpen::HttpFallback
        );
        let error = session
            .open(
                CodexWebSocketPolicy::default(),
                &handshake("unit-token"),
                &body(&[json!({"role": "user"})]),
                None,
                Duration::from_secs(1),
            )
            .unwrap_err();
        let CodexTurnError::Api(api) = error else {
            panic!("expected structured API error");
        };
        assert_eq!(api.status(), Some(429));
        assert_eq!(api.code(), Some("usage_limit_reached"));
        assert_eq!(api.header("retry-after"), Some("90"));
        let debug = format!("{api:?}");
        assert!(!debug.contains("must-not-be-logged"));
        assert!(!api.to_string().contains("limited"));
    }

    #[test]
    fn drop_after_output_is_a_stream_error_not_an_http_replay() {
        let replies = vec![
            Ok(Some(
                json!({"type": "response.created", "response": {"id": "r"}}),
            )),
            Ok(Some(
                json!({"type": "response.output_text.delta", "delta": "partial"}),
            )),
            Err("closed".to_owned()),
        ];
        let (mut session, _, _, _) = harness(vec![replies]);
        session
            .open(
                CodexWebSocketPolicy::default(),
                &handshake("unit-token"),
                &body(&[json!({"role": "user"})]),
                None,
                Duration::ZERO,
            )
            .unwrap();
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        assert!(matches!(
            session.next_event(None).unwrap_err(),
            CodexTurnError::DroppedMidResponse
        ));
    }

    #[test]
    fn interrupt_closes_the_socket_and_clears_incremental_state() {
        let item = json!({"type": "function_call", "call_id": "call-1"});
        let replies = vec![Ok(Some(json!({
            "type": "response.created", "response": {"id": "r"}
        })))];
        let (mut session, opens, sent, closes) = harness(vec![
            [
                completed("response-1", std::slice::from_ref(&item)),
                replies,
            ]
            .concat(),
            completed("response-3", &[]),
        ]);
        let key = handshake("unit-token");
        session
            .open(
                CodexWebSocketPolicy::default(),
                &key,
                &body(&[json!({"role": "user"})]),
                None,
                Duration::ZERO,
            )
            .unwrap();
        drain(&mut session);
        session
            .open(
                CodexWebSocketPolicy::default(),
                &key,
                &body(&[
                    json!({"role": "user"}),
                    item.clone(),
                    json!({"role": "user"}),
                ]),
                None,
                Duration::from_secs(1),
            )
            .unwrap();
        session.interrupt();
        assert!(!session.is_connected());
        assert_eq!(session.failures(), 0);
        session
            .open(
                CodexWebSocketPolicy::default(),
                &key,
                &body(&[json!({"role": "user"}), item, json!({"role": "user"})]),
                None,
                Duration::from_secs(2),
            )
            .unwrap();
        drain(&mut session);
        let frames = sent.lock().unwrap();
        assert!(frames[2].get("previous_response_id").is_none());
        assert_eq!(opens.load(Ordering::SeqCst), 2);
        assert_eq!(closes.load(Ordering::SeqCst), 1);
    }

    /// Connection whose events only arrive once the requested timeout covers their gap, recording
    /// every receive timeout so a test can pin exactly what the session waited with.
    struct GapConnection {
        events: VecDeque<(Value, Duration)>,
        timeouts: Arc<Mutex<Vec<Duration>>>,
    }

    impl CodexWsConnection for GapConnection {
        fn send(&mut self, _frame: &Value) -> Result<(), String> {
            Ok(())
        }

        fn receive(&mut self, timeout: Duration) -> Result<Option<Value>, String> {
            self.timeouts.lock().unwrap().push(timeout);
            match self.events.pop_front() {
                Some((event, required)) if timeout >= required => Ok(Some(event)),
                Some((event, required)) => {
                    self.events.push_front((event, required));
                    Err("receive timed out".to_owned())
                }
                None => Ok(None),
            }
        }

        fn is_open(&self) -> bool {
            true
        }

        fn close(&mut self) {}
    }

    struct GapConnector {
        connection: Option<GapConnection>,
    }

    impl CodexWsConnector for GapConnector {
        type Connection = GapConnection;

        fn connect(&mut self, _handshake: &CodexWsHandshake) -> Result<Self::Connection, String> {
            self.connection
                .take()
                .ok_or_else(|| "no connection".to_owned())
        }
    }

    #[test]
    fn metadata_frames_wait_on_the_session_read_timeout_not_the_first_frame_deadline() {
        let timeouts = Arc::new(Mutex::new(Vec::new()));
        let events = VecDeque::from([
            (
                json!({"type": "response.created", "response": {"id": "r"}}),
                Duration::ZERO,
            ),
            (
                json!({"type": "response.output_text.delta", "delta": "half"}),
                Duration::ZERO,
            ),
            (json!({"type": "codex.rate_limits"}), Duration::ZERO),
            (
                json!({"type": "response.completed", "response": {"id": "r"}}),
                // A 90-second provider gap after the metadata frame: only a 120-second session
                // read timeout covers it, so a 30-second reset would falsely drop the response.
                Duration::from_secs(90),
            ),
        ]);
        let mut session = CodexWebSocket::new(GapConnector {
            connection: Some(GapConnection {
                events,
                timeouts: Arc::clone(&timeouts),
            }),
        });
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &handshake("unit-token"),
                    &body(&[json!({"role": "user"})]),
                    Some(Duration::from_secs(120)),
                    Duration::ZERO,
                )
                .unwrap(),
            CodexOpen::WebSocket
        );
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        match session.next_event(None).unwrap() {
            CodexNext::Event(event) => assert_eq!(event["type"], "response.completed"),
            other => panic!("expected the completed event after the metadata gap, got {other:?}"),
        }
        assert!(matches!(session.next_event(None).unwrap(), CodexNext::End));
        assert_eq!(
            timeouts.lock().unwrap().as_slice(),
            [
                Duration::from_secs(30),
                Duration::from_secs(120),
                Duration::from_secs(120),
                Duration::from_secs(120)
            ]
        );
    }

    #[test]
    fn watchdog_abort_charges_a_failure_and_retires_the_session_to_http() {
        let (mut session, opens, _, _) = harness(vec![completed("response-1", &[])]);
        let key = handshake("unit-token");
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &key,
                    &body(&[json!({"role": "user"})]),
                    None,
                    Duration::ZERO,
                )
                .unwrap(),
            CodexOpen::WebSocket
        );
        assert!(matches!(
            session.abort_with_failure(),
            CodexNext::HttpFallback
        ));
        assert_eq!(session.failures(), 1);
        assert!(!session.is_connected());
        assert!(matches!(
            session.abort_with_failure(),
            CodexNext::HttpFallback
        ));
        assert_eq!(session.failures(), 2);
        assert_eq!(
            session
                .open(
                    CodexWebSocketPolicy::default(),
                    &key,
                    &body(&[json!({"role": "user"})]),
                    None,
                    Duration::from_secs(1),
                )
                .unwrap(),
            CodexOpen::HttpFallback
        );
        assert_eq!(opens.load(Ordering::SeqCst), 1);

        let replies = vec![
            Ok(Some(
                json!({"type": "response.created", "response": {"id": "r"}}),
            )),
            Ok(Some(
                json!({"type": "response.output_text.delta", "delta": "half"}),
            )),
        ];
        let (mut session, _, _, _) = harness(vec![replies]);
        session
            .open(
                CodexWebSocketPolicy::default(),
                &handshake("unit-token"),
                &body(&[json!({"role": "user"})]),
                None,
                Duration::ZERO,
            )
            .unwrap();
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        // Consume the delta so the kill lands mid-response, after model output began.
        assert!(matches!(
            session.next_event(None).unwrap(),
            CodexNext::Event(_)
        ));
        assert!(matches!(session.abort_with_failure(), CodexNext::End));
        assert_eq!(session.failures(), 1);
        assert!(!session.is_connected());
    }

    #[test]
    fn sensitive_handshake_grant_header_and_session_debug_are_redacted() {
        let secret = "synthetic-credential-value";
        let key = handshake(secret);
        let debug = format!("{key:?}");
        assert!(!debug.contains(secret));
        assert!(!debug.contains("codex.example.invalid"));
        let grant = MinimaxGrant {
            access_token: Zeroizing::new(secret.to_owned()),
            refresh_token: Zeroizing::new(secret.to_owned()),
            expires_at_unix: 10_000,
        };
        let debug = format!("{grant:?}");
        assert!(!debug.contains(secret));
        let sent = SentResponse {
            response_id: secret.to_owned(),
            fields: json!({"credential": secret}),
            items: vec![json!({"content": secret})],
            output: vec![json!({"content": secret})],
        };
        assert!(!format!("{sent:?}").contains(secret));
        let (session, _, _, _) = harness(Vec::new());
        assert!(!format!("{session:?}").contains(secret));
        let headers = RetryHeaders::from_pairs([("Authorization", secret)]);
        assert!(!format!("{headers:?}").contains(secret));
    }

    #[allow(dead_code)]
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Owner {
        Root,
        Profile,
    }

    struct MockMinimax {
        active: Option<MinimaxOwnedGrant<Owner>>,
        locked: Option<MinimaxGrant>,
        refreshed: Result<MinimaxGrant, MinimaxAuthError>,
        events: Vec<String>,
    }

    impl MinimaxRefreshBackend for MockMinimax {
        type Owner = Owner;

        fn read_active(&mut self) -> Result<Option<MinimaxOwnedGrant<Owner>>, MinimaxAuthError> {
            self.events.push("read-active".to_owned());
            Ok(self.active.clone())
        }

        fn read_owner(&mut self, owner: &Owner) -> Result<Option<MinimaxGrant>, MinimaxAuthError> {
            self.events.push(format!("lock-{owner:?}"));
            Ok(self.locked.clone())
        }

        fn probe_atomic_write(
            &mut self,
            owner: &Owner,
            reserve_bytes: usize,
        ) -> Result<(), MinimaxAuthError> {
            self.events.push(format!("probe-{owner:?}-{reserve_bytes}"));
            if self.events.iter().any(|event| event == "probe-fails") {
                Err(MinimaxAuthError::StoreUnavailable("probe"))
            } else {
                Ok(())
            }
        }

        fn refresh(&mut self, _current: &MinimaxGrant) -> Result<MinimaxGrant, MinimaxAuthError> {
            self.events.push("refresh".to_owned());
            self.refreshed.clone()
        }

        fn save_owner(
            &mut self,
            owner: &Owner,
            grant: &MinimaxGrant,
        ) -> Result<(), MinimaxAuthError> {
            self.events.push(format!(
                "save-{owner:?}-access-empty-{}",
                grant.access_token.is_empty()
            ));
            Ok(())
        }
    }

    fn grant(access: &str, refresh: &str, expires: i64) -> MinimaxGrant {
        MinimaxGrant {
            access_token: Zeroizing::new(access.to_owned()),
            refresh_token: Zeroizing::new(refresh.to_owned()),
            expires_at_unix: expires,
        }
    }

    fn minimax(now: i64) -> MockMinimax {
        MockMinimax {
            active: Some(MinimaxOwnedGrant {
                owner: Owner::Root,
                grant: grant("old-access", "old-refresh", now),
            }),
            locked: Some(grant("old-access", "old-refresh", now)),
            refreshed: Ok(grant("new-access", "new-refresh", now + 10_000)),
            events: Vec::new(),
        }
    }

    #[test]
    fn fresh_borrowed_login_never_locks_or_probes_its_root_store() {
        let now = 1_000;
        let mut backend = minimax(now);
        let fresh = grant("fresh-access", "fresh-refresh", now + 10_000);
        backend.active = Some(MinimaxOwnedGrant {
            owner: Owner::Root,
            grant: fresh.clone(),
        });
        assert_eq!(
            minimax_fresh_grant(&mut backend, now, false).unwrap(),
            fresh
        );
        assert_eq!(backend.events, ["read-active"]);
    }

    #[test]
    fn refresh_owner_is_selected_once_probed_then_saved_to_root() {
        let now = 1_000;
        let mut backend = minimax(now);
        let refreshed = minimax_fresh_grant(&mut backend, now, false).unwrap();
        assert_eq!(refreshed.access_token.as_str(), "new-access");
        assert_eq!(
            backend.events,
            [
                "read-active",
                "lock-Root",
                "probe-Root-4096",
                "refresh",
                "save-Root-access-empty-false"
            ]
        );
        assert!(!backend.events.iter().any(|event| event.contains("Profile")));
    }

    #[test]
    fn waiter_adopts_a_rotated_fresh_grant_without_spending_another_token() {
        let now = 1_000;
        let mut backend = minimax(now);
        backend.locked = Some(grant("rotated-access", "rotated-refresh", now + 10_000));
        let result = minimax_fresh_grant(&mut backend, now, false).unwrap();
        assert_eq!(result.access_token.as_str(), "rotated-access");
        assert_eq!(backend.events, ["read-active", "lock-Root"]);
    }

    #[test]
    fn failed_save_probe_never_spends_the_refresh_token() {
        let now = 1_000;
        let mut backend = minimax(now);
        backend.events.push("probe-fails".to_owned());
        assert!(matches!(
            minimax_fresh_grant(&mut backend, now, false),
            Err(MinimaxAuthError::StoreUnavailable("probe"))
        ));
        assert!(!backend.events.iter().any(|event| event == "refresh"));
    }

    #[test]
    fn terminal_refresh_quarantines_only_the_owning_store() {
        let now = 1_000;
        let mut backend = minimax(now);
        backend.refreshed = Err(MinimaxAuthError::RefreshRejected {
            relogin_required: true,
        });
        assert!(matches!(
            minimax_fresh_grant(&mut backend, now, false),
            Err(MinimaxAuthError::RefreshRejected {
                relogin_required: true
            })
        ));
        assert_eq!(
            backend.events.last().map(String::as_str),
            Some("save-Root-access-empty-true")
        );
    }

    #[test]
    fn missing_refresh_token_fails_before_probe_and_mirror_rows_follow_login() {
        let now = 1_000;
        let mut backend = minimax(now);
        backend.locked = Some(grant("access", "", now));
        assert_eq!(
            minimax_fresh_grant(&mut backend, now, false).unwrap_err(),
            MinimaxAuthError::MissingRefreshToken
        );
        assert!(
            !backend
                .events
                .iter()
                .any(|event| event.starts_with("probe"))
        );
        assert!(minimax_mirror_is_stale("minimax-oauth", "oauth", false));
        assert!(!minimax_mirror_is_stale("minimax-oauth", "oauth", true));
        assert!(!minimax_mirror_is_stale("other", "oauth", false));
    }

    #[test]
    fn empty_refresh_token_is_refused_before_the_freshness_skip() {
        let now = 1_000;
        // A fresh access token without a refresh token can never be renewed, so it must fail
        // closed (upstream `no_refresh_token`) instead of being returned as fresh.
        let mut backend = minimax(now);
        backend.locked = Some(grant("access", "", now + 10_000));
        assert_eq!(
            minimax_fresh_grant(&mut backend, now, false).unwrap_err(),
            MinimaxAuthError::MissingRefreshToken
        );
        assert_eq!(backend.events, ["read-active", "lock-Root"]);

        let mut forced = minimax(now);
        forced.locked = Some(grant("access", "", now + 10_000));
        assert_eq!(
            minimax_fresh_grant(&mut forced, now, true).unwrap_err(),
            MinimaxAuthError::MissingRefreshToken
        );
        assert!(!forced.events.iter().any(|event| event.starts_with("probe")));
    }

    #[test]
    fn minimax_refresh_skew_is_sixty_seconds() {
        assert_eq!(MINIMAX_REFRESH_SKEW_SECONDS, 60);
        let now = 1_000;
        assert!(!grant("access", "refresh", now + 60).is_fresh(now));
        assert!(grant("access", "refresh", now + 61).is_fresh(now));
    }

    #[test]
    fn missing_access_token_is_logged_out_and_never_calls_refresh() {
        let now = 1_000;
        let mut backend = minimax(now);
        backend.locked = Some(grant("", "unused-refresh", now));
        assert_eq!(
            minimax_fresh_grant(&mut backend, now, false).unwrap_err(),
            MinimaxAuthError::NotLoggedIn
        );
        assert!(!backend.events.iter().any(|event| event == "refresh"));
    }

    #[test]
    fn retry_after_ms_wins_floors_subseconds_and_is_capped() {
        let headers = RetryHeaders::from_pairs([("retry-after-ms", "20"), ("Retry-After", "120")]);
        assert_eq!(
            parse_retry_after(&headers, 1_000, DEFAULT_RETRY_AFTER_CAP),
            Some(Duration::from_secs(1))
        );
        let headers = RetryHeaders::from_pairs([("Retry-After-Ms", "999999")]);
        assert_eq!(
            parse_retry_after(&headers, 1_000, Duration::from_secs(30)),
            Some(Duration::from_secs(30))
        );
        let headers =
            RetryHeaders::from_pairs([("retry-after-ms", "not-a-number"), ("retry-after", "3")]);
        assert_eq!(
            parse_retry_after(&headers, 1_000, DEFAULT_RETRY_AFTER_CAP),
            Some(Duration::from_secs(3))
        );
        let headers = RetryHeaders::from_pairs([("retry-after-ms", "0")]);
        assert_eq!(
            parse_retry_after(&headers, 1_000, DEFAULT_RETRY_AFTER_CAP),
            Some(Duration::ZERO)
        );
        let headers = RetryHeaders::from_pairs([("retry-after-ms", "inf"), ("Retry-After", "4")]);
        assert_eq!(
            parse_retry_after(&headers, 1_000, DEFAULT_RETRY_AFTER_CAP),
            Some(Duration::from_secs(4))
        );
    }

    #[test]
    fn responses_failures_keep_nested_quota_reset_hints() {
        let event = json!({
            "type": "response.failed",
            "response": {
                "id": "r",
                "resets_at": 1900,
                "error": {
                    "type": "usage_limit_reached",
                    "message": "limited",
                    "resets_in_seconds": 90,
                    "retry_after": "85"
                }
            }
        });
        let error = failed_responses_error(&event).unwrap();
        assert_eq!(error.get("code"), Some(&json!("usage_limit_reached")));
        assert_eq!(error.get("resets_at"), Some(&json!(1900)));
        assert_eq!(error.get("resets_in_seconds"), Some(&json!(90)));
        assert_eq!(error.get("retry_after"), Some(&json!("85")));
        let fields = responses_reset_fields(&event);
        assert!(fields.is_empty());
        assert!(
            responses_reset_fields(&event["response"]["error"]).contains_key("resets_in_seconds")
        );
    }

    #[test]
    fn compaction_triggers_include_prompt_and_message_count_caps_not_tool_caps() {
        assert_eq!(
            provider_recovery(400, "Prompt too long"),
            ProviderRecovery::CompactAndRetry
        );
        let messages =
            "Invalid 'messages': array too long. Expected an array with maximum length 2048";
        assert!(is_compaction_trigger(messages));
        assert_eq!(stated_context_window(messages), None);
        let input = "Invalid 'input': array too long. Expected maximum length 16384";
        assert!(is_compaction_trigger(input));
        for other in [
            "Invalid 'tools': array too long. Expected maximum length 128",
            "Invalid 'messages[3].tool_calls': array too long",
        ] {
            assert!(!is_compaction_trigger(other));
            assert_eq!(provider_recovery(400, other), ProviderRecovery::Other);
        }
        assert_eq!(
            stated_context_window("maximum context length 131072 tokens"),
            Some(131_072)
        );
        assert_eq!(
            provider_recovery(500, "Prompt too long"),
            ProviderRecovery::Other
        );
    }

    #[test]
    fn compaction_keeps_open_work_only_with_follow_up_and_without_cancellation() {
        assert!(COMPACTION_SUMMARY_PREFIX.starts_with(COMPACTION_MARKER));
        assert!(COMPACTION_SUMMARY_PREFIX.contains("compaction does not end a task"));
        assert!(open_work_continues_after_compaction(true, false));
        assert!(!open_work_continues_after_compaction(false, false));
        assert!(!open_work_continues_after_compaction(true, true));
    }

    fn answer_event(text: &str) -> CodexStreamEvent {
        CodexStreamEvent::TextDelta {
            item_id: Some("answer-1".to_owned()),
            delta: text.to_owned(),
        }
    }

    const fn unended_facts() -> UnendedAnswerFacts {
        UnendedAnswerFacts {
            saw_terminal: false,
            cut_answer: true,
            interrupted: false,
            killed: false,
            official_openai_host: false,
            official_codex_base_url: false,
        }
    }

    #[test]
    fn a_cut_answer_is_continued_whatever_finished_before_it() {
        let mut assembler = CodexAnswerAssembler::new();
        // A finished commentary item before the answer does not hide the cut.
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "commentary-1".to_owned(),
            phase: Some(CodexMessagePhase::Commentary),
        });
        assembler.feed(&CodexStreamEvent::MessageDone {
            phase: Some(CodexMessagePhase::Commentary),
        });
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        assembler.feed(&answer_event("Half"));
        // A later part opens the answer again, and its text is kept.
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-2".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        assembler.feed(&CodexStreamEvent::TextDelta {
            item_id: Some("answer-2".to_owned()),
            delta: " an answer".to_owned(),
        });
        let result = assembler.result();
        assert!(result.holds_answer);
        assert!(result.cut_answer);
        assert!(!result.saw_terminal);
        assert_eq!(result.cut_text, "Half\n\n an answer");
    }

    #[test]
    fn a_cut_after_a_completed_reasoning_item_is_still_an_unfinished_answer() {
        let mut assembler = CodexAnswerAssembler::new();
        assembler.feed(&CodexStreamEvent::OtherItemAdded);
        assembler.feed(&CodexStreamEvent::OtherItemDone);
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        assembler.feed(&answer_event("Reasoned then cut"));
        let result = assembler.result();
        assert!(result.cut_answer);
        assert_eq!(result.cut_text, "Reasoned then cut");
    }

    #[test]
    fn a_tool_call_or_custom_tool_call_hides_the_answer_from_continuation() {
        let mut assembler = CodexAnswerAssembler::new();
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        assembler.feed(&answer_event("Half"));
        assembler.feed(&CodexStreamEvent::FunctionCall);
        assert!(!assembler.holds_answer());
        assert!(!assembler.result().cut_answer);

        let mut custom = CodexAnswerAssembler::new();
        custom.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        custom.feed(&answer_event("Half"));
        custom.feed(&CodexStreamEvent::CustomToolCallDone);
        assert!(!custom.holds_answer());
    }

    #[test]
    fn a_terminal_frame_or_a_finished_answer_is_not_a_cut() {
        let mut assembler = CodexAnswerAssembler::new();
        assembler.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        assembler.feed(&answer_event("Done"));
        assembler.feed(&CodexStreamEvent::MessageDone {
            phase: Some(CodexMessagePhase::Answer),
        });
        assert!(!assembler.result().cut_answer);
        assert_eq!(assembler.result().cut_text, String::new());

        let mut terminal = CodexAnswerAssembler::new();
        terminal.feed(&CodexStreamEvent::MessageAdded {
            item_id: "answer-1".to_owned(),
            phase: Some(CodexMessagePhase::Answer),
        });
        terminal.feed(&answer_event("Done"));
        terminal.feed(&CodexStreamEvent::Terminal);
        assert!(!terminal.result().cut_answer);
    }

    #[test]
    fn a_watchdog_kill_lets_the_stream_error_be_swallowed_only_with_an_answer() {
        assert!(swallow_stream_error(Some(true), true));
        assert!(!swallow_stream_error(Some(true), false));
        assert!(!swallow_stream_error(Some(false), true));
        assert!(!swallow_stream_error(None, true));
    }

    #[test]
    fn an_endpoint_that_never_finishes_is_delivered_as_received_not_continued() {
        let facts = unended_facts();
        let mut seen = BTreeSet::new();
        assert_eq!(
            settle_unended_answer(facts, "https://proxy.example/v1", &mut seen),
            UnendedAnswerDecision::DeliverAsReceived
        );
        // An endpoint seen sending a terminal frame is continued.
        let mut seen = BTreeSet::from(["https://proxy.example/v1".to_owned()]);
        assert!(matches!(
            settle_unended_answer(facts, "https://proxy.example/v1", &mut seen),
            UnendedAnswerDecision::Continue {
                clean_eof: true,
                ..
            }
        ));
        // A watchdog kill is continued, and the EOF was not clean.
        let killed = UnendedAnswerFacts {
            killed: true,
            ..facts
        };
        assert!(matches!(
            settle_unended_answer(killed, "https://proxy.example/v1", &mut BTreeSet::new()),
            UnendedAnswerDecision::Continue {
                clean_eof: false,
                ..
            }
        ));
        // OpenAI's own hosts are continued.
        let official = UnendedAnswerFacts {
            official_openai_host: true,
            ..facts
        };
        assert!(matches!(
            settle_unended_answer(official, "https://api.openai.com/v1", &mut BTreeSet::new()),
            UnendedAnswerDecision::Continue {
                clean_eof: true,
                ..
            }
        ));
    }

    #[test]
    fn a_terminal_frame_teaches_the_endpoint_and_an_interrupt_settles_nothing() {
        let mut seen = BTreeSet::new();
        let terminal = UnendedAnswerFacts {
            saw_terminal: true,
            ..unended_facts()
        };
        assert_eq!(
            settle_unended_answer(terminal, "https://proxy.example/v1", &mut seen),
            UnendedAnswerDecision::SawTerminal
        );
        assert!(seen.contains("https://proxy.example/v1"));
        let interrupted = UnendedAnswerFacts {
            interrupted: true,
            ..unended_facts()
        };
        assert_eq!(
            settle_unended_answer(interrupted, "https://proxy.example/v1", &mut seen),
            UnendedAnswerDecision::Nothing
        );
    }
}
