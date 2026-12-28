//! Transient outages during compaction: a failed summary call is never a verdict on the session.
//!
//! Port of upstream #176344 (`8915089c04a`, `3a960ff269b`). A summary call that fails on a
//! transport, DNS, timeout, or 5xx outage aborts the compaction pass before it could test whether
//! the history can shrink. Such a pass is classified strictly as transient: it arms the
//! summary-failure cooldown, never adds a strike to the ineffective circuit breaker, and never
//! ends the turn `compression_exhausted`, the flag the gateway answers by resetting the chat. The
//! session keeps every row and the turn goes on to the model, whose own outage handling waits or
//! reports the real error.
//!
//! The evidence is per pass and reset when a pass begins, so an outage that is already over never
//! hides a session that really cannot be compressed. A completed pass that reclaimed nothing on a
//! request above the model window still fails closed, whatever failed before it.

#![forbid(unsafe_code)]

use std::fmt;

use hermes_core::Message;
use serde::{Deserialize, Serialize};

/// Text that marks a summary cut off at the output cap.
const TRUNCATED_MARKER: &str = "finish_reason=length";
/// Text that marks a stalled stream; a stall is a timeout, never a closed stream.
const STREAM_STALL_MARKER: &str = "stream stalled";
/// Wording of a missing credential.
const MISSING_CREDENTIAL_MARKERS: [&str; 3] = [
    "no api key was found",
    "no api key found",
    "no credentials were found",
];
/// Wording of a dropped connection, a failed name lookup, or a closed stream.
const NETWORK_MARKERS: [&str; 25] = [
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
    "server disconnected",
    "peer closed connection",
    "connection reset by peer",
    "connection was closed",
    "network connection lost",
    "unexpected eof",
    "incomplete chunked read",
    "connection reset",
    "response ended prematurely",
    "remoteprotocolerror",
    "closed stream prematurely",
];
/// Wording of a failed TLS check; upstream files it as a closed stream, not an unknown error.
const TLS_MARKERS: [&str; 8] = [
    "certificate verify failed",
    "certificate_verify_failed",
    "unable to get local issuer certificate",
    "self-signed certificate",
    "self signed certificate",
    "certificate has expired",
    "hostname mismatch, certificate is not valid",
    "unable to verify the first certificate",
];
/// Wording of an overloaded provider.
const OVERLOADED_MARKERS: [&str; 3] = ["overloaded", "at capacity", "over capacity"];
/// Wording of a summary model that does not exist.
const MODEL_NOT_FOUND_MARKERS: [&str; 3] =
    ["model_not_found", "does not exist", "no available channel"];
/// Wording of an empty reply.
const EMPTY_CONTENT_MARKERS: [&str; 4] = [
    "empty content",
    "refusal content",
    "llm returned none response",
    "llm returned invalid response",
];
/// Wording of a body that is not JSON.
const INVALID_JSON_MARKERS: [&str; 1] = ["expecting value"];
/// Wording of a timed-out call.
const TIMEOUT_MARKERS: [&str; 2] = ["timeout", "timed out"];

/// Cooldown rungs a repeated timeout or truncated summary escalates through.
pub const TIMEOUT_COOLDOWN_LADDER: [f64; 3] = [60.0, 300.0, 900.0];
/// Cooldown for a summary that came back malformed, empty, or on a dropped stream.
pub const SHORT_SUMMARY_COOLDOWN_SECONDS: f64 = 30.0;
/// Cooldown for every other failed summary call.
pub const SUMMARY_COOLDOWN_SECONDS: f64 = 60.0;

/// Class of a failed summary call, in the order upstream records it.
///
/// Several facts can hold at once (a 504 is both a timeout and a 5xx); `classify` keeps the most
/// specific one, in upstream's precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SummaryFailure {
    /// Access or quota refusal: 401, 402, 403, or a missing credential.
    #[serde(rename = "summary_auth_failure")]
    Auth,
    /// `summary_network_failure`: the transport dropped, name lookup failed, the TLS check failed,
    /// or the stream closed prematurely.
    #[serde(rename = "summary_network_failure")]
    Network,
    /// The call timed out: 408, 429, 502, 504, a stall, or timeout wording.
    #[serde(rename = "summary_timeout_failure")]
    Timeout,
    /// The provider answered a 5xx.
    #[serde(rename = "summary_server_failure")]
    Server,
    /// The provider is overloaded (503, 529, or the wording of it).
    #[serde(rename = "summary_overload_failure")]
    Overloaded,
    /// The configured summary model does not exist (404).
    #[serde(rename = "summary_model_not_found_failure")]
    ModelNotFound,
    /// The summary hit the output cap.
    #[serde(rename = "summary_truncated_failure")]
    Truncated,
    /// The provider returned empty content.
    #[serde(rename = "summary_empty_content_failure")]
    EmptyContent,
    /// The provider returned a body that is not JSON.
    #[serde(rename = "summary_json_decode_failure")]
    InvalidJson,
    /// Any other failure.
    #[serde(rename = "summary_failure")]
    Other,
}

impl SummaryFailure {
    /// Every class, in precedence order.
    pub const ALL: [Self; 10] = [
        Self::Auth,
        Self::Network,
        Self::Timeout,
        Self::Server,
        Self::Overloaded,
        Self::ModelNotFound,
        Self::Truncated,
        Self::EmptyContent,
        Self::InvalidJson,
        Self::Other,
    ];

    /// Stable telemetry name (`failure_class`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auth => "summary_auth_failure",
            Self::Network => "summary_network_failure",
            Self::Timeout => "summary_timeout_failure",
            Self::Server => "summary_server_failure",
            Self::Overloaded => "summary_overload_failure",
            Self::ModelNotFound => "summary_model_not_found_failure",
            Self::Truncated => "summary_truncated_failure",
            Self::EmptyContent => "summary_empty_content_failure",
            Self::InvalidJson => "summary_json_decode_failure",
            Self::Other => "summary_failure",
        }
    }

    /// Parse one telemetry name exactly.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|class| class.as_str() == name)
    }

    /// An outage that waiting out resolves: transport, name lookup, timeout, overload, or a 5xx.
    ///
    /// Auth, a missing model, and a malformed summary are not outages. Every class still aborts the
    /// pass, since none of them says whether the history can shrink.
    #[must_use]
    pub const fn is_transient(self) -> bool {
        matches!(
            self,
            Self::Network | Self::Timeout | Self::Server | Self::Overloaded
        )
    }

    /// Classify a failed summary call from its status, text, and transport context.
    ///
    /// `transport` is set when the error classifier saw a transport failure (a timeout or a
    /// dropped connection) behind the error. `text` is matched case-insensitively.
    #[must_use]
    pub fn classify(status: Option<u16>, text: &str, transport: bool) -> Self {
        let text = text.to_lowercase();
        let status_is = |codes: &[u16]| status.is_some_and(|code| codes.contains(&code));
        if status_is(&[401, 402, 403]) || contains_any(&text, &MISSING_CREDENTIAL_MARKERS) {
            return Self::Auth;
        }
        if text.contains(STREAM_STALL_MARKER) {
            return Self::Timeout;
        }
        if transport || contains_any(&text, &NETWORK_MARKERS) || contains_any(&text, &TLS_MARKERS) {
            return Self::Network;
        }
        if text.contains(TRUNCATED_MARKER) {
            return Self::Truncated;
        }
        if contains_any(&text, &EMPTY_CONTENT_MARKERS) {
            return Self::EmptyContent;
        }
        if status_is(&[503, 529]) || contains_any(&text, &OVERLOADED_MARKERS) {
            return Self::Overloaded;
        }
        if status_is(&[408, 429, 502, 504]) || contains_any(&text, &TIMEOUT_MARKERS) {
            return Self::Timeout;
        }
        if status.is_some_and(|code| (500..600).contains(&code)) {
            return Self::Server;
        }
        if status_is(&[404]) || contains_any(&text, &MODEL_NOT_FOUND_MARKERS) {
            return Self::ModelNotFound;
        }
        if contains_any(&text, &INVALID_JSON_MARKERS) {
            return Self::InvalidJson;
        }
        Self::Other
    }
}

impl fmt::Display for SummaryFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How a failed summary pass changes the automatic-compaction latches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SummaryLatchPlan {
    /// Seconds the summary-failure cooldown is armed for.
    pub cooldown_seconds: f64,
    /// Strikes added to the ineffective circuit breaker; a failed call is always zero.
    pub ineffective_strikes: u32,
    /// The class that aborted the pass.
    pub failure: SummaryFailure,
}

/// Latch changes for a failed summary call.
///
/// Timeouts escalate through [`TIMEOUT_COOLDOWN_LADDER`] on their own counter, truncated summaries
/// on a separate one; a malformed, empty, or dropped-stream reply takes the short cooldown and
/// every other class the default one. `consecutive_*` counts include the failure being recorded.
/// No failed call ever adds an ineffective strike: only a pass that ran to completion and reclaimed
/// nothing can.
#[must_use]
pub fn summary_latch_plan(
    failure: SummaryFailure,
    consecutive_timeouts: u32,
    consecutive_truncations: u32,
) -> SummaryLatchPlan {
    let cooldown_seconds = match failure {
        SummaryFailure::Timeout => cooldown_rung(consecutive_timeouts),
        SummaryFailure::Truncated => cooldown_rung(consecutive_truncations),
        SummaryFailure::InvalidJson | SummaryFailure::Network | SummaryFailure::EmptyContent => {
            SHORT_SUMMARY_COOLDOWN_SECONDS
        }
        _ => SUMMARY_COOLDOWN_SECONDS,
    };
    SummaryLatchPlan {
        cooldown_seconds,
        ineffective_strikes: 0,
        failure,
    }
}

fn cooldown_rung(consecutive: u32) -> f64 {
    match consecutive {
        0 | 1 => TIMEOUT_COOLDOWN_LADDER[0],
        2 => TIMEOUT_COOLDOWN_LADDER[1],
        _ => TIMEOUT_COOLDOWN_LADDER[2],
    }
}

fn contains_any(text: &str, markers: &[&str]) -> bool {
    markers.iter().any(|marker| text.contains(marker))
}

/// Whether a request is known to exceed the model's context window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowFit {
    /// The request is at most the window.
    Fits,
    /// The request is strictly above the window.
    Exceeds,
    /// The window or the estimate is unknown, so neither answer is safe.
    Unknown,
}

/// Whether `request_tokens` can be sent to a model with `context_length`.
///
/// A missing window (zero, or none) or a missing estimate answers `Unknown`: callers keep their
/// conservative default instead of treating "unknown" as "fits".
#[must_use]
pub const fn request_exceeds_model_window(
    request_tokens: Option<usize>,
    context_length: Option<usize>,
) -> WindowFit {
    match (request_tokens, context_length) {
        (Some(tokens), Some(window)) if window > 0 => {
            if tokens > window {
                WindowFit::Exceeds
            } else {
                WindowFit::Fits
            }
        }
        _ => WindowFit::Unknown,
    }
}

/// Whether an automatic pass was skipped by a guard that only waits: the summary-failure cooldown
/// or the structural backoff. `ineffective`, `disabled`, and `below_threshold` are not transient.
#[must_use]
pub fn is_transient_block_reason(reason: &str) -> bool {
    reason.starts_with("cooldown") || reason.starts_with("structural_backoff")
}

/// Why a turn-start pass says nothing about whether the session can shrink.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Deferral {
    /// A transient guard (the summary-failure cooldown or structural backoff) skipped the pass.
    TransientBlock(String),
    /// The summary call failed or the pass was configured to abort; every row is kept.
    Aborted(Option<SummaryFailure>),
}

impl Deferral {
    /// Stable reason for the deferred turn result.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TransientBlock(_) => "transient_block",
            Self::Aborted(_) => "summary_aborted",
        }
    }
}

/// What a turn does when its turn-start pass reclaimed nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnStartVerdict {
    /// The request is not known to exceed the window: send it as-is.
    SendAsIs,
    /// The pass says nothing about the session: keep it and go on to the model.
    Deferred(Deferral),
    /// The pass hit the host timeout while the request is over the window: stop the turn without
    /// sending, and keep the session.
    StoppedTimedOut,
    /// A completed pass reclaimed nothing on an over-window request: stop the turn and start a
    /// new session.
    FailClosed,
}

/// Per-pass evidence a compressor keeps about outages.
///
/// Every field is reset by [`OutageState::begin_pass`], so nothing here outlives the pass that
/// produced it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutageState {
    aborted: bool,
    timed_out: bool,
    failure: Option<SummaryFailure>,
    transient_block: Option<String>,
}

impl OutageState {
    /// Reset the evidence: a new compaction pass is starting.
    pub fn begin_pass(&mut self) {
        *self = Self::default();
    }

    /// Record a failed summary call: the pass aborted and every row is kept.
    pub fn note_summary_failure(&mut self, failure: SummaryFailure) {
        self.aborted = true;
        self.failure = Some(failure);
    }

    /// Record an abort no summary call caused (a configured abort or an engine refusal).
    pub fn note_abort(&mut self) {
        self.aborted = true;
    }

    /// Record that the pass hit the host timeout before it could commit.
    pub fn note_timeout(&mut self) {
        self.timed_out = true;
    }

    /// Record why an automatic pass was blocked, when the reason is a transient guard.
    pub fn note_block_reason(&mut self, reason: &str) {
        if is_transient_block_reason(reason) {
            self.transient_block = Some(reason.to_owned());
        }
    }

    /// Whether the pass aborted before it could test the history.
    #[must_use]
    pub const fn aborted(&self) -> bool {
        self.aborted
    }

    /// Whether the pass hit the host timeout.
    #[must_use]
    pub const fn timed_out(&self) -> bool {
        self.timed_out
    }

    /// The class of the summary failure that aborted the pass, when a summary call failed.
    #[must_use]
    pub const fn failure(&self) -> Option<SummaryFailure> {
        self.failure
    }

    /// The transient guard that skipped the automatic pass, when one did.
    #[must_use]
    pub fn transient_block(&self) -> Option<&str> {
        self.transient_block.as_deref()
    }

    /// The pass aborted or hit the host timeout, so it did not show whether the history can shrink.
    #[must_use]
    pub const fn proved_nothing(&self) -> bool {
        self.aborted || self.timed_out
    }

    /// A transient guard skipped the automatic pass; consumers defer instead of counting it
    /// toward `compression_exhausted`.
    #[must_use]
    pub fn blocked_transiently(&self) -> bool {
        self.transient_block
            .as_deref()
            .is_some_and(is_transient_block_reason)
    }
}

/// What the turn does with a request whose turn-start pass reclaimed nothing.
///
/// Only a request known to exceed the model window can fail closed, and then only when a
/// completed pass did the reclaiming. A pass a transient guard skipped, a pass whose summary call
/// failed, and a pass that hit the host timeout say nothing about the session and defer
/// (upstream #176344: a deferral never ends the turn `compression_exhausted`).
#[must_use]
pub fn fail_closed_on_insufficient_progress(
    state: &OutageState,
    fit: WindowFit,
) -> TurnStartVerdict {
    if fit != WindowFit::Exceeds {
        return TurnStartVerdict::SendAsIs;
    }
    if state.timed_out() {
        return TurnStartVerdict::StoppedTimedOut;
    }
    if let Some(reason) = state.transient_block() {
        return TurnStartVerdict::Deferred(Deferral::TransientBlock(reason.to_owned()));
    }
    if state.aborted() {
        return TurnStartVerdict::Deferred(Deferral::Aborted(state.failure()));
    }
    TurnStartVerdict::FailClosed
}

/// Session state a failed turn leaves behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionAfterFailedTurn {
    /// Rows the session keeps; an outage never empties or replaces them.
    pub messages: Vec<Message>,
    /// `compression_exhausted`: whether the gateway may move future input off this session.
    pub compression_exhausted: bool,
}

impl SessionAfterFailedTurn {
    /// What the gateway does with the chat next.
    #[must_use]
    pub const fn chat_action(&self) -> ChatAction {
        if self.compression_exhausted {
            ChatAction::Reset
        } else {
            ChatAction::Keep
        }
    }
}

/// What the gateway does with a chat after a failed turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChatAction {
    /// Keep the conversation as it is.
    Keep,
    /// Move future input off a session that was proven too large to compress.
    Reset,
}

/// Settle a failed turn: the rows it keeps and whether it is stamped `compression_exhausted`.
///
/// Port of upstream `fail_turn`: the flag the caller asks for is dropped whenever the last pass
/// proved nothing (it aborted or hit the host timeout), and the rows are handed back unchanged
/// either way, so a gateway that answers the flag by resetting the chat never resets a session
/// over an outage.
#[must_use]
pub fn settle_failed_turn(
    messages: Vec<Message>,
    requested_exhausted: bool,
    state: &OutageState,
) -> SessionAfterFailedTurn {
    SessionAfterFailedTurn {
        compression_exhausted: requested_exhausted && !state.proved_nothing(),
        messages,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::{
        ChatAction, Deferral, OutageState, SHORT_SUMMARY_COOLDOWN_SECONDS,
        SUMMARY_COOLDOWN_SECONDS, SummaryFailure, SummaryLatchPlan, TIMEOUT_COOLDOWN_LADDER,
        TurnStartVerdict, WindowFit, fail_closed_on_insufficient_progress,
        is_transient_block_reason, request_exceeds_model_window, settle_failed_turn,
        summary_latch_plan,
    };
    use crate::compaction::guard::{
        GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, Trigger, block_reason, is_tripped,
    };
    use crate::compaction::policy::CompactionPolicy;
    use crate::compaction::session::{
        CompactionEngineAdapter, CompactionOutcome, CompactionSession, EngineResult,
    };

    /// Window and request of the upstream test: a 128K model and a paste that takes the chat over it.
    const WINDOW: Option<usize> = Some(128_000);
    const OVER_WINDOW: Option<usize> = Some(130_000);

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Outage {
        ConnectionLost,
        Error500,
        Error503,
        Error401,
        BackendBack,
    }

    fn summary_call(outage: Outage) -> Result<(), SummaryFailure> {
        match outage {
            Outage::ConnectionLost => Err(SummaryFailure::classify(
                None,
                "ConnectionResetError(54, 'Connection reset by peer')",
                true,
            )),
            Outage::Error500 => Err(SummaryFailure::classify(
                Some(500),
                "Internal Server Error",
                false,
            )),
            Outage::Error503 => Err(SummaryFailure::classify(
                Some(503),
                "Service Unavailable",
                false,
            )),
            Outage::Error401 => Err(SummaryFailure::classify(
                Some(401),
                "invalid api key",
                false,
            )),
            Outage::BackendBack => Ok(()),
        }
    }

    fn chat() -> Vec<hermes_core::Message> {
        (0..10)
            .flat_map(|index| {
                let text = format!("word {index} {}", "x".repeat(2_000));
                [
                    hermes_core::Message::user(text.clone()),
                    hermes_core::Message::assistant(text, None, Vec::new()),
                ]
            })
            .collect()
    }

    /// One turn-start pass as upstream runs it: the summary call is answered by `outage`, the pass
    /// made no progress, and the request is over the window.
    fn turn_start_pass(state: &mut OutageState, outage: Outage) -> TurnStartVerdict {
        if let Err(failure) = summary_call(outage) {
            state.note_summary_failure(failure);
        }
        fail_closed_on_insufficient_progress(
            state,
            request_exceeds_model_window(OVER_WINDOW, WINDOW),
        )
    }

    #[test]
    fn classifies_the_upstream_outage_shapes() {
        let cases = [
            (
                None,
                "Connection reset by peer",
                true,
                SummaryFailure::Network,
            ),
            (None, "getaddrinfo failed", false, SummaryFailure::Network),
            (
                None,
                "name or service not known",
                false,
                SummaryFailure::Network,
            ),
            (
                None,
                "certificate verify failed",
                false,
                SummaryFailure::Network,
            ),
            (None, "", true, SummaryFailure::Network),
            (Some(502), "Bad Gateway", false, SummaryFailure::Timeout),
            (Some(504), "Gateway Timeout", false, SummaryFailure::Timeout),
            (None, "stream stalled", true, SummaryFailure::Timeout),
            (
                Some(500),
                "Internal Server Error",
                false,
                SummaryFailure::Server,
            ),
            (
                Some(503),
                "Service Unavailable",
                false,
                SummaryFailure::Overloaded,
            ),
            (
                Some(529),
                "overloaded_error",
                false,
                SummaryFailure::Overloaded,
            ),
            (Some(401), "invalid api key", false, SummaryFailure::Auth),
            (
                Some(403),
                "service is overloaded",
                false,
                SummaryFailure::Auth,
            ),
            (None, "No API key was found.", false, SummaryFailure::Auth),
            (
                Some(404),
                "model_not_found",
                false,
                SummaryFailure::ModelNotFound,
            ),
            (
                Some(429),
                "rate limit exceeded",
                false,
                SummaryFailure::Timeout,
            ),
            (
                Some(200),
                "finish_reason=length",
                false,
                SummaryFailure::Truncated,
            ),
            (
                Some(200),
                "LLM returned empty content",
                false,
                SummaryFailure::EmptyContent,
            ),
            (
                None,
                "Expecting value: line 1 column 1",
                false,
                SummaryFailure::InvalidJson,
            ),
            (Some(400), "bad request", false, SummaryFailure::Other),
            (None, "", false, SummaryFailure::Other),
        ];
        for (status, text, transport, expected) in cases {
            assert_eq!(
                SummaryFailure::classify(status, text, transport),
                expected,
                "{status:?} {text:?} transport={transport}"
            );
        }
    }

    #[test]
    fn transient_classes_are_the_outages_and_names_round_trip() {
        let transient: Vec<SummaryFailure> = SummaryFailure::ALL
            .into_iter()
            .filter(|class| class.is_transient())
            .collect();
        assert_eq!(
            transient,
            vec![
                SummaryFailure::Network,
                SummaryFailure::Timeout,
                SummaryFailure::Server,
                SummaryFailure::Overloaded,
            ]
        );
        for class in SummaryFailure::ALL {
            let name = class.as_str();
            assert_eq!(SummaryFailure::from_name(name), Some(class));
            assert_eq!(format!("{class}"), name);
            assert_eq!(serde_json::to_value(class).ok(), Some(json!(name)));
            let decoded: Option<SummaryFailure> = serde_json::from_value(json!(name)).ok();
            assert_eq!(decoded, Some(class));
        }
        assert_eq!(
            SummaryFailure::from_name("summary_network_failure"),
            Some(SummaryFailure::Network)
        );
        assert_eq!(SummaryFailure::from_name("Summary_Network_Failure"), None);
        assert_eq!(SummaryFailure::from_name(""), None);
    }

    #[test]
    fn a_failed_summary_call_arms_a_cooldown_and_never_a_breaker_strike() {
        let plans: Vec<SummaryLatchPlan> = SummaryFailure::ALL
            .into_iter()
            .map(|class| summary_latch_plan(class, 1, 1))
            .collect();
        assert!(plans.iter().all(|plan| plan.ineffective_strikes == 0));
        assert!(
            plans
                .iter()
                .all(|plan| plan.cooldown_seconds >= SHORT_SUMMARY_COOLDOWN_SECONDS)
        );
        for (failure, expected) in [
            (SummaryFailure::Timeout, TIMEOUT_COOLDOWN_LADDER[0]),
            (SummaryFailure::Truncated, TIMEOUT_COOLDOWN_LADDER[0]),
            (SummaryFailure::InvalidJson, SHORT_SUMMARY_COOLDOWN_SECONDS),
            (SummaryFailure::Network, SHORT_SUMMARY_COOLDOWN_SECONDS),
            (SummaryFailure::EmptyContent, SHORT_SUMMARY_COOLDOWN_SECONDS),
            (SummaryFailure::Server, SUMMARY_COOLDOWN_SECONDS),
            (SummaryFailure::Overloaded, SUMMARY_COOLDOWN_SECONDS),
            (SummaryFailure::Auth, SUMMARY_COOLDOWN_SECONDS),
        ] {
            let plan = summary_latch_plan(failure, 1, 1);
            assert!(
                (plan.cooldown_seconds - expected).abs() < f64::EPSILON,
                "{failure:?}"
            );
            assert_eq!(plan.failure, failure);
        }
    }

    #[test]
    fn repeated_timeouts_and_truncations_escalate_on_their_own_counters() {
        for (count, expected) in [(0, 60.0), (1, 60.0), (2, 300.0), (3, 900.0), (9, 900.0)] {
            let timeout = summary_latch_plan(SummaryFailure::Timeout, count, 1);
            assert!(
                (timeout.cooldown_seconds - expected).abs() < f64::EPSILON,
                "timeout x{count}"
            );
            let truncated = summary_latch_plan(SummaryFailure::Truncated, 1, count);
            assert!(
                (truncated.cooldown_seconds - expected).abs() < f64::EPSILON,
                "truncated x{count}"
            );
            let other = summary_latch_plan(SummaryFailure::Server, count, count);
            assert!((other.cooldown_seconds - 60.0).abs() < f64::EPSILON);
        }
        assert_eq!(TIMEOUT_COOLDOWN_LADDER.len(), 3);
    }

    #[test]
    fn only_cooldown_and_structural_backoff_reasons_are_transient() {
        assert!(is_transient_block_reason("cooldown:590"));
        assert!(is_transient_block_reason("structural_backoff:12"));
        for reason in [
            "ineffective",
            "disabled",
            "below_threshold",
            "rapid_refill",
            "",
            "cooldown",
        ] {
            let expected = reason == "cooldown";
            assert_eq!(is_transient_block_reason(reason), expected, "{reason}");
        }
        let mut state = OutageState::default();
        state.note_block_reason("ineffective");
        assert!(!state.blocked_transiently());
        state.note_block_reason("cooldown:590");
        assert!(state.blocked_transiently());
        assert_eq!(state.transient_block(), Some("cooldown:590"));
    }

    #[test]
    fn guard_reasons_from_a_real_cooldown_are_transient_and_breaker_reasons_are_not() {
        let snapshot = GuardSnapshot {
            summary_failure_cooldown_until: 610.0,
            ..GuardSnapshot::default()
        };
        let reason = block_reason(&snapshot, 10.0, false);
        assert!(reason.as_deref().is_some_and(is_transient_block_reason));
        assert!(
            !block_reason(&snapshot, 10.0, true).is_some_and(|r| is_transient_block_reason(&r))
        );

        let tripped = GuardSnapshot {
            ineffective_count: INEFFECTIVE_BREAKER_STRIKES,
            ..GuardSnapshot::default()
        };
        assert!(
            block_reason(&tripped, 10.0, false)
                .as_deref()
                .is_some_and(|reason| !is_transient_block_reason(reason))
        );
    }

    #[test]
    fn a_sticky_network_flag_no_longer_blocks_transiently() {
        // Upstream dropped the read of `_last_summary_network_failure`: it is sticky until a
        // summary succeeds, so it answered a chat that really cannot be compressed "temporarily
        // paused". Only the transient guard's block reason marks a transient block.
        let mut state = OutageState::default();
        state.note_summary_failure(SummaryFailure::Network);
        assert!(!state.blocked_transiently());
        assert_eq!(state.failure(), Some(SummaryFailure::Network));
        assert!(state.aborted());
        assert!(state.proved_nothing());

        state.begin_pass();
        assert_eq!(state, OutageState::default());
        assert!(!state.aborted());
        assert!(!state.proved_nothing());
        assert_eq!(state.failure(), None);
    }

    #[test]
    fn failed_summary_keeps_the_session_and_only_a_real_no_op_exhausts_it() {
        for outage in [
            Outage::ConnectionLost,
            Outage::Error500,
            Outage::Error503,
            Outage::Error401,
        ] {
            let history = chat();
            let mut state = OutageState::default();

            // Real usage is on record and the paste takes the chat over the window: turn-start
            // compression runs, and its summary call fails.
            state.begin_pass();
            let verdict = turn_start_pass(&mut state, outage);
            let settled = settle_failed_turn(
                history.clone(),
                matches!(verdict, TurnStartVerdict::FailClosed),
                &state,
            );

            assert!(
                matches!(
                    verdict,
                    TurnStartVerdict::Deferred(Deferral::Aborted(Some(_)))
                ),
                "{outage:?}: {verdict:?}"
            );
            assert!(!settled.compression_exhausted, "{outage:?}");
            assert_eq!(settled.chat_action(), ChatAction::Keep);
            assert_eq!(
                settled.messages, history,
                "{outage:?}: prior turns were discarded"
            );

            // Backend back, and nothing in this chat can be compressed: that still exhausts,
            // whatever failed before.
            state.begin_pass();
            let real_no_op = turn_start_pass(&mut state, Outage::BackendBack);
            assert_eq!(real_no_op, TurnStartVerdict::FailClosed, "{outage:?}");
            let settled = settle_failed_turn(
                history.clone(),
                matches!(real_no_op, TurnStartVerdict::FailClosed),
                &state,
            );
            assert!(settled.compression_exhausted, "{outage:?}");
            assert_eq!(settled.chat_action(), ChatAction::Reset);
            assert_eq!(settled.messages, history);
        }
    }

    #[test]
    fn a_timed_out_or_transiently_blocked_pass_never_fails_closed() {
        let mut state = OutageState::default();
        state.note_timeout();
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Exceeds),
            TurnStartVerdict::StoppedTimedOut
        );
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Fits),
            TurnStartVerdict::SendAsIs
        );
        let settled = settle_failed_turn(Vec::new(), true, &state);
        assert!(!settled.compression_exhausted);

        state.begin_pass();
        state.note_block_reason("structural_backoff:30");
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Exceeds),
            TurnStartVerdict::Deferred(Deferral::TransientBlock(
                "structural_backoff:30".to_owned()
            ))
        );
        state.note_summary_failure(SummaryFailure::Overloaded);
        // The transient guard wins over the abort: it is the reason the pass did not run.
        assert!(matches!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Exceeds),
            TurnStartVerdict::Deferred(Deferral::TransientBlock(_))
        ));
    }

    #[test]
    fn an_abort_without_a_summary_call_still_defers() {
        let mut state = OutageState::default();
        state.note_abort();
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Exceeds),
            TurnStartVerdict::Deferred(Deferral::Aborted(None))
        );
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Unknown),
            TurnStartVerdict::SendAsIs
        );
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Fits),
            TurnStartVerdict::SendAsIs
        );
    }

    #[test]
    fn only_an_over_window_request_can_fail_closed() {
        for (tokens, window, expected) in [
            (Some(100), Some(100), WindowFit::Fits),
            (Some(101), Some(100), WindowFit::Exceeds),
            (Some(0), Some(1), WindowFit::Fits),
            (Some(1), Some(0), WindowFit::Unknown),
            (Some(1), None, WindowFit::Unknown),
            (None, Some(1), WindowFit::Unknown),
            (None, None, WindowFit::Unknown),
        ] {
            assert_eq!(request_exceeds_model_window(tokens, window), expected);
        }
        let state = OutageState::default();
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Exceeds),
            TurnStartVerdict::FailClosed
        );
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Unknown),
            TurnStartVerdict::SendAsIs
        );
        assert_eq!(
            fail_closed_on_insufficient_progress(&state, WindowFit::Fits),
            TurnStartVerdict::SendAsIs
        );
    }

    #[test]
    fn the_exhausted_flag_is_dropped_whenever_the_pass_proved_nothing() {
        for state in [
            {
                let mut state = OutageState::default();
                state.note_summary_failure(SummaryFailure::Server);
                state
            },
            {
                let mut state = OutageState::default();
                state.note_timeout();
                state
            },
            {
                let mut state = OutageState::default();
                state.note_abort();
                state
            },
        ] {
            let settled = settle_failed_turn(Vec::new(), true, &state);
            assert!(!settled.compression_exhausted);
        }
        let clean = OutageState::default();
        assert!(settle_failed_turn(Vec::new(), true, &clean).compression_exhausted);
        assert!(!settle_failed_turn(Vec::new(), false, &clean).compression_exhausted);
    }

    struct OutageEngine;

    impl CompactionEngineAdapter for OutageEngine {
        fn count_tokens(&self, messages: &[hermes_core::Message]) -> usize {
            messages.len()
        }

        fn compact(
            &mut self,
            _messages: Vec<hermes_core::Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            Err("ConnectionResetError(54, 'Connection reset by peer')".to_owned())
        }
    }

    struct NoOpEngine;

    impl CompactionEngineAdapter for NoOpEngine {
        fn count_tokens(&self, messages: &[hermes_core::Message]) -> usize {
            messages.len()
        }

        fn compact(
            &mut self,
            messages: Vec<hermes_core::Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            Ok(EngineResult {
                messages,
                fallback_used: false,
                aborted: false,
            })
        }
    }

    fn policy() -> CompactionPolicy {
        CompactionPolicy::from_config(None, None, None, None)
    }

    #[test]
    fn repeated_outages_never_trip_the_ineffective_breaker_through_the_session() {
        let mut session = CompactionSession::new(policy());
        let rows = chat();
        let mut engine = OutageEngine;
        for pass in 0..(INEFFECTIVE_BREAKER_STRIKES + 3) {
            let now = f64::from(pass);
            let report = session.run(&rows, Trigger::PreApi, &mut engine, now, now, None);
            assert_eq!(report.outcome, CompactionOutcome::Aborted);
            assert_eq!(report.messages, rows);
            assert_eq!(session.guard_snapshot.ineffective_count, 0);
            assert!(!is_tripped(session.guard_snapshot.ineffective_count));
            assert!(session.guard_snapshot.summary_failure_cooldown_until > now);
        }
    }

    #[test]
    fn a_completed_no_op_still_trips_the_breaker() {
        let mut session = CompactionSession::new(policy());
        let rows = chat();
        let mut engine = NoOpEngine;
        for pass in 0..INEFFECTIVE_BREAKER_STRIKES {
            let now = f64::from(pass);
            let report = session.run(&rows, Trigger::PreApi, &mut engine, now, now, None);
            assert_eq!(report.outcome, CompactionOutcome::Nothing);
            assert_eq!(session.guard_snapshot.ineffective_count, pass + 1);
        }
        assert!(is_tripped(session.guard_snapshot.ineffective_count));
    }
}
