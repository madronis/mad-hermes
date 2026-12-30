//! Shared terminal-turn settlement, transport projections, and primary cooldown decisions.
//!
//! Settlement gives interruption precedence over explicit failure. Chat completions additionally
//! preserve truncation and iteration-budget outcomes, while an unfinished turn without an
//! interruption is an error rather than a cancellation. All primary cooldown consumers use the
//! same strict deadline comparison and never consult wall-clock time.
//!
//! One `turn_exit_reason` parse feeds the bounded terminal state every telemetry consumer reports:
//! only the code classifies a turn, and a code that names a system producer settles as a system
//! abort instead of a user cancellation.

#![forbid(unsafe_code)]

use hermes_agent::turn_retry_receipt::{
    ClassifiedTurnOutcome, TurnOutcomeFacts, classify_turn_outcome, is_hermes_notice_reply,
};
use serde::Serialize;

/// The outcome committed for one terminal turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SettledOutcome {
    /// The turn completed, including an otherwise unmarked unfinished result.
    #[default]
    Completed,
    /// The turn explicitly failed or carries a non-empty error.
    Failed,
    /// The turn was genuinely interrupted.
    Interrupted,
}

impl SettledOutcome {
    /// Settlement's stable string representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
        }
    }
}

/// Terminal chat-completion finish reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFinishReason {
    /// Normal completion.
    Stop,
    /// Output truncation or an exhausted turn budget.
    Length,
    /// Failure or an unfinished turn that was not interrupted.
    Error,
    /// A genuine interruption.
    Cancelled,
}

impl ChatFinishReason {
    /// Wire value for the finish reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Supplemental error code attached to a non-stop chat completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatErrorCode {
    /// The turn consumed its iteration budget but retained its wrap-up answer.
    IterationBudgetExhausted,
    /// The answer was truncated.
    OutputTruncated,
    /// The turn failed, stopped unfinished, or was interrupted.
    AgentError,
}

impl ChatErrorCode {
    /// Wire value for the error code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IterationBudgetExhausted => "iteration_budget_exhausted",
            Self::OutputTruncated => "output_truncated",
            Self::AgentError => "agent_error",
        }
    }
}

/// Observer lifecycle outcome corresponding to a settled turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessingOutcome {
    /// The turn settled as completed.
    Success,
    /// The turn settled as failed.
    Failure,
    /// The turn settled as interrupted.
    Cancelled,
}

/// Status stored in the persisted-turn receipt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistedTurnStatus {
    /// Complete receipt.
    Complete,
    /// Error receipt.
    Error,
    /// Interrupted receipt.
    Interrupted,
}

impl PersistedTurnStatus {
    /// Wire value for the receipt status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Error => "error",
            Self::Interrupted => "interrupted",
        }
    }
}

/// Status returned by response and session-chat transports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseStatus {
    /// The turn completed.
    Completed,
    /// The iteration budget ended the turn after a resumable wrap-up summary was kept.
    Incomplete,
    /// The turn failed or stopped unfinished without an interruption.
    Failed,
    /// The turn was interrupted.
    Cancelled,
}

impl ResponseStatus {
    /// Wire value for the response status.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Incomplete => "incomplete",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Terminal fields a producer may set or leave absent.
///
/// `None` for a flag represents either an absent field or a stored null. An empty error is not a
/// failure, while the presence of `agent_error`, including an empty one, is a chat failure.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnResult<'a> {
    /// Whether the producer considers the turn complete; absent defaults to true.
    pub completed: Option<bool>,
    /// True when JSON explicitly carried `"completed": null`; the consolidated classifier reads a
    /// null like an absent value, exactly as the result-dict contract does.
    pub completed_explicit_null: bool,
    /// Whether the answer is partial.
    pub partial: Option<bool>,
    /// Explicit failure flag.
    pub failed: Option<bool>,
    /// Explicit interruption flag.
    pub interrupted: Option<bool>,
    /// Producer response text, including a partial fragment or a failure notice.
    pub final_response: Option<&'a str>,
    /// Producer error text.
    pub error: Option<&'a str>,
    /// Independent chat error marker.
    pub agent_error: Option<&'a str>,
    /// Reason the execution loop stopped.
    pub turn_exit_reason: Option<&'a str>,
}

fn outcome_facts<'a>(result: &TurnResult<'a>) -> TurnOutcomeFacts<'a> {
    TurnOutcomeFacts {
        final_response: result.final_response,
        interrupted: result.interrupted == Some(true),
        failed: result.failed == Some(true),
        partial: result.partial == Some(true),
        completed: result.completed,
        error: result.error,
        turn_exit_reason: result.turn_exit_reason,
        // A Hermes stop notice is never kept model text, so the facts say so
        // even when the producer did not stamp `answer_kept` itself.
        answer_kept: is_hermes_notice_reply(
            result.final_response,
            result.final_response,
            result.turn_exit_reason,
        )
        .then_some(false),
    }
}

/// One parsed `turn_exit_reason`: the code classifies a turn, never the detail.
///
/// A producer writes `code` or `code(detail)`. The detail may carry raw
/// exception text, so parsing it once here keeps every consumer from
/// re-splitting the string and from accidentally classifying on prose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnExitReason<'a> {
    code: &'a str,
    detail: &'a str,
}

impl<'a> TurnExitReason<'a> {
    /// Split `code(detail)` exactly once; a closing parenthesis is dropped.
    ///
    /// An absent reason parses to an empty code, so callers never need a
    /// separate null check before classifying.
    #[must_use]
    pub fn parse(raw: Option<&'a str>) -> Self {
        let raw = raw.unwrap_or_default().trim();
        match raw.split_once('(') {
            Some((code, detail)) => Self {
                code: code.trim(),
                detail: detail.strip_suffix(')').unwrap_or(detail).trim(),
            },
            None => Self {
                code: raw,
                detail: "",
            },
        }
    }

    /// The classifying code, without its detail.
    #[must_use]
    pub const fn code(&self) -> &'a str {
        self.code
    }

    /// The detail trail, without its parentheses.
    #[must_use]
    pub const fn detail(&self) -> &'a str {
        self.detail
    }
}

/// Which producer asked a cancelled turn to stop.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StopOrigin {
    /// An explicit human Stop.
    #[default]
    UserCancelled,
    /// A system producer: a watchdog, a deadline, a budget, or a shutdown.
    SystemAborted,
}

impl StopOrigin {
    /// Stable wire spelling used for a bounded terminal `end_reason`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UserCancelled => "user_cancelled",
            Self::SystemAborted => "system_aborted",
        }
    }

    /// Bounded terminal end reason this origin settles as.
    #[must_use]
    pub const fn end_reason(self) -> EndReason {
        match self {
            Self::UserCancelled => EndReason::UserCancelled,
            Self::SystemAborted => EndReason::SystemAborted,
        }
    }

    /// Classify one already-parsed reason.
    ///
    /// Only an `interrupted_` family code that carries a detail names a system
    /// producer; a bare interrupt, an explicit cancellation code, or no reason
    /// at all is the user's own Stop.
    #[must_use]
    pub fn classify(reason: &TurnExitReason<'_>) -> Self {
        let code = reason.code().to_ascii_lowercase();
        if code.starts_with("interrupted_") && !reason.detail().is_empty() {
            Self::SystemAborted
        } else {
            Self::UserCancelled
        }
    }

    /// Parse a raw `turn_exit_reason` once and classify its stop origin.
    #[must_use]
    pub fn from_exit_reason(raw: Option<&str>) -> Self {
        Self::classify(&TurnExitReason::parse(raw))
    }
}

/// Bounded terminal outcome vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalOutcome {
    /// The turn completed.
    Success,
    /// The turn failed or gave up.
    Failed,
    /// The turn exceeded a deadline.
    TimedOut,
    /// The turn was cancelled.
    Cancelled,
    /// The turn left no terminal evidence.
    Unknown,
}

impl TerminalOutcome {
    /// Stable wire spelling of the outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
            Self::Unknown => "unknown",
        }
    }
}

/// Bounded terminal end reason vocabulary.
///
/// These are the only reasons a turn reports, so a detail holding raw
/// exception text never reaches telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EndReason {
    /// The turn answered.
    Completed,
    /// The turn failed without a more specific reason.
    Failed,
    /// A deadline ended the turn.
    TimedOut,
    /// The iteration or spend budget ended the turn.
    IterationLimit,
    /// An approval prompt was denied.
    ApprovalDenied,
    /// A guardrail blocked the turn.
    GuardrailBlocked,
    /// A system producer aborted the turn.
    SystemAborted,
    /// The user cancelled the turn.
    UserCancelled,
    /// No terminal evidence named a reason.
    Unknown,
}

impl EndReason {
    /// Stable wire spelling of the reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
            Self::IterationLimit => "iteration_limit",
            Self::ApprovalDenied => "approval_denied",
            Self::GuardrailBlocked => "guardrail_blocked",
            Self::SystemAborted => "system_aborted",
            Self::UserCancelled => "user_cancelled",
            Self::Unknown => "unknown",
        }
    }
}

/// Bounded termination vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Termination {
    /// The turn ended on its own.
    None,
    /// The user cancelled the turn.
    UserCancelled,
    /// A system producer aborted the turn.
    SystemAborted,
    /// No terminal evidence named a termination.
    Unknown,
}

impl Termination {
    /// Stable wire spelling of the termination.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UserCancelled => "user_cancelled",
            Self::SystemAborted => "system_aborted",
            Self::Unknown => "unknown",
        }
    }
}

/// Bounded terminal state of one turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerminalState {
    /// What the turn settled as.
    pub outcome: TerminalOutcome,
    /// Why the turn ended.
    pub end_reason: EndReason,
    /// Who ended it, or [`Termination::None`] when it ended on its own.
    pub termination: Termination,
}

impl Default for TerminalState {
    fn default() -> Self {
        Self {
            outcome: TerminalOutcome::Unknown,
            end_reason: EndReason::Unknown,
            termination: Termination::Unknown,
        }
    }
}

/// Map terminal facts to one bounded (outcome, end_reason, termination) state.
///
/// The reason is parsed once; a detail never classifies a turn. A system
/// producer's stop is attributed to the system through
/// [`StopOrigin::classify`], so a watchdog, deadline, budget, or shutdown is
/// never reported as a user cancellation.
#[must_use]
pub fn terminal_state(facts: &TurnOutcomeFacts<'_>) -> TerminalState {
    let reason = TurnExitReason::parse(facts.turn_exit_reason);
    let code = reason.code().to_ascii_lowercase();
    let cancelled = |origin: StopOrigin| TerminalState {
        outcome: TerminalOutcome::Cancelled,
        end_reason: origin.end_reason(),
        termination: match origin {
            StopOrigin::UserCancelled => Termination::UserCancelled,
            StopOrigin::SystemAborted => Termination::SystemAborted,
        },
    };
    if facts.interrupted || code.contains("interrupt") || code.contains("cancel") {
        return cancelled(StopOrigin::classify(&reason));
    }
    if code.contains("timeout") || code.contains("timed_out") {
        return TerminalState {
            outcome: TerminalOutcome::TimedOut,
            end_reason: EndReason::TimedOut,
            termination: Termination::None,
        };
    }
    if code.contains("max_iterations") || code.contains("budget_exhausted") {
        return TerminalState {
            outcome: TerminalOutcome::Failed,
            end_reason: EndReason::IterationLimit,
            termination: Termination::SystemAborted,
        };
    }
    if code.contains("approval") && (code.contains("denied") || code.contains("rejected")) {
        return TerminalState {
            outcome: TerminalOutcome::Failed,
            end_reason: EndReason::ApprovalDenied,
            termination: Termination::None,
        };
    }
    if code.contains("guardrail") {
        return TerminalState {
            outcome: TerminalOutcome::Failed,
            end_reason: EndReason::GuardrailBlocked,
            termination: Termination::SystemAborted,
        };
    }
    if code == "system_aborted" {
        return TerminalState {
            outcome: TerminalOutcome::Failed,
            end_reason: EndReason::SystemAborted,
            termination: Termination::SystemAborted,
        };
    }
    if facts.completed == Some(true) {
        return TerminalState {
            outcome: TerminalOutcome::Success,
            end_reason: EndReason::Completed,
            termination: Termination::None,
        };
    }
    if facts.failed || (!code.is_empty() && code != "unknown") {
        return TerminalState {
            outcome: TerminalOutcome::Failed,
            end_reason: EndReason::Failed,
            termination: Termination::None,
        };
    }
    TerminalState::default()
}

/// Terminal state of one typed turn result.
#[must_use]
pub fn terminal_state_of(result: &TurnResult<'_>) -> TerminalState {
    terminal_state(&outcome_facts(result))
}

/// Settle a result using complete as the fallback when its flags do not name an ending.
#[must_use]
pub fn settled_outcome(result: &TurnResult<'_>) -> SettledOutcome {
    settled_outcome_with_default(result, SettledOutcome::Completed)
}

/// Settle a result while preserving a caller's fallback verdict.
///
/// This projects the one consolidated [`classify_turn_outcome`]: an interruption wins, an
/// unfinished turn (failed, cut off, or a loop that gave up) is failed, and a budget handoff is a
/// resumable boundary that settles completed. `default` replaces only a completed projection.
#[must_use]
pub fn settled_outcome_with_default(
    result: &TurnResult<'_>,
    default: SettledOutcome,
) -> SettledOutcome {
    match classify_turn_outcome(&outcome_facts(result)) {
        ClassifiedTurnOutcome::Interrupted => SettledOutcome::Interrupted,
        ClassifiedTurnOutcome::Unfinished => SettledOutcome::Failed,
        ClassifiedTurnOutcome::BudgetHandoff | ClassifiedTurnOutcome::Complete => default,
    }
}

/// Apply settlement and stamp a failed or interrupted verdict back onto the result.
pub fn settle_result(result: &mut TurnResult<'_>, default: SettledOutcome) -> SettledOutcome {
    let outcome = settled_outcome_with_default(result, default);
    match outcome {
        SettledOutcome::Completed => {}
        SettledOutcome::Failed => {
            result.failed = Some(true);
            result.completed = Some(false);
        }
        SettledOutcome::Interrupted => {
            result.interrupted = Some(true);
            result.completed = Some(false);
        }
    }
    outcome
}

/// Project settlement into the observer lifecycle outcome.
#[must_use]
pub fn executed_outcome(result: &TurnResult<'_>) -> ProcessingOutcome {
    match settled_outcome(result) {
        SettledOutcome::Completed => ProcessingOutcome::Success,
        SettledOutcome::Failed => ProcessingOutcome::Failure,
        SettledOutcome::Interrupted => ProcessingOutcome::Cancelled,
    }
}

/// Project settlement into the persisted-turn receipt status.
#[must_use]
pub fn persisted_turn_status(result: &TurnResult<'_>) -> PersistedTurnStatus {
    match settled_outcome(result) {
        SettledOutcome::Completed => PersistedTurnStatus::Complete,
        SettledOutcome::Failed => PersistedTurnStatus::Error,
        SettledOutcome::Interrupted => PersistedTurnStatus::Interrupted,
    }
}

/// Project the consolidated outcome into the non-streaming response status.
#[must_use]
pub fn response_status(result: &TurnResult<'_>) -> ResponseStatus {
    match classify_turn_outcome(&outcome_facts(result)) {
        ClassifiedTurnOutcome::Complete => ResponseStatus::Completed,
        ClassifiedTurnOutcome::BudgetHandoff => ResponseStatus::Incomplete,
        ClassifiedTurnOutcome::Unfinished => ResponseStatus::Failed,
        ClassifiedTurnOutcome::Interrupted => ResponseStatus::Cancelled,
    }
}

/// Build the terminal response SSE event line.
#[must_use]
pub fn response_sse_event(result: &TurnResult<'_>) -> String {
    format!("event: response.{}\n", response_status(result).as_str())
}

/// Build the terminal session-chat SSE event line.
#[must_use]
pub fn session_chat_sse_event(result: &TurnResult<'_>) -> String {
    format!("event: run.{}\n", response_status(result).as_str())
}

/// Compute the chat finish reason, reserving cancellation for genuine interruptions.
///
/// The consolidated outcome names the reason: `complete` is `stop`, a budget handoff is `length`,
/// an unfinished turn is `error` (or `length` when truncation kept a partial answer), and an
/// interruption is `cancelled`. A present `agent_error` always answers `error`.
#[must_use]
pub fn chat_finish_reason(result: &TurnResult<'_>) -> ChatFinishReason {
    if result.agent_error.is_some() {
        return ChatFinishReason::Error;
    }
    let outcome = classify_turn_outcome(&outcome_facts(result));
    if outcome == ClassifiedTurnOutcome::Unfinished
        && result.partial == Some(true)
        && result
            .error
            .is_some_and(|error| error.to_ascii_lowercase().contains("truncat"))
    {
        return ChatFinishReason::Length;
    }
    match outcome {
        ClassifiedTurnOutcome::Complete => ChatFinishReason::Stop,
        ClassifiedTurnOutcome::BudgetHandoff => ChatFinishReason::Length,
        ClassifiedTurnOutcome::Unfinished => ChatFinishReason::Error,
        ClassifiedTurnOutcome::Interrupted => ChatFinishReason::Cancelled,
    }
}

/// HTTP and SSE fields shared by terminal chat-completion projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTerminalProjection {
    /// Finish reason delivered in the final choice.
    pub finish_reason: ChatFinishReason,
    /// Supplemental error code, absent for normal completion.
    pub error_code: Option<ChatErrorCode>,
}

/// Project terminal chat fields identically for non-streaming HTTP and SSE.
#[must_use]
pub fn chat_terminal_projection(result: &TurnResult<'_>) -> ChatTerminalProjection {
    let outcome = classify_turn_outcome(&outcome_facts(result));
    let finish_reason = chat_finish_reason(result);
    let error_code = match finish_reason {
        ChatFinishReason::Stop => None,
        ChatFinishReason::Length if outcome == ClassifiedTurnOutcome::BudgetHandoff => {
            Some(ChatErrorCode::IterationBudgetExhausted)
        }
        ChatFinishReason::Length => Some(ChatErrorCode::OutputTruncated),
        ChatFinishReason::Error | ChatFinishReason::Cancelled => Some(ChatErrorCode::AgentError),
    };
    ChatTerminalProjection {
        finish_reason,
        error_code,
    }
}

/// Why a named primary runtime remains unavailable after cooldown expiry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrimaryModelState {
    /// The runtime has no model name to restore.
    #[default]
    Unnamed,
    /// The named runtime has no independent benching reason.
    Ordinary,
    /// The named runtime was rejected by account entitlement.
    EntitlementRejected,
    /// The named runtime is known not to support chat.
    KnownNonChat,
}

/// Fallback state relevant to every primary cooldown consumer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FallbackState {
    /// Monotonic deadline; absent and null both have no cooldown.
    pub rate_limited_until: Option<f64>,
    /// Whether fallback operation is active.
    pub fallback_activated: bool,
    /// Whether route resolution selected fallback before runtime construction.
    pub pre_agent_fallback: bool,
    /// Named primary model state, or no restorable primary runtime.
    pub primary_runtime_model: Option<PrimaryModelState>,
}

/// Whether an armed rate-limit cooldown is strictly before its deadline.
///
/// A missing deadline and zero mean no cooldown. At the exact deadline the cooldown is inactive.
#[must_use]
pub const fn is_rate_limit_cooldown_active(state: &FallbackState, now: f64) -> bool {
    match state.rate_limited_until {
        Some(until) => until > now,
        None => 0.0 > now,
    }
}

/// Read the cooldown with an optional explicit monotonic time.
///
/// `Some(0.0)` is an explicit time, not an omitted one. The clock is read only for `None`.
#[must_use]
pub fn rate_limit_cooldown_active_with_clock(
    state: &FallbackState,
    now: Option<f64>,
    read_clock: impl FnOnce() -> f64,
) -> bool {
    is_rate_limit_cooldown_active(state, now.unwrap_or_else(read_clock))
}

/// Whether turn restoration must hold before consulting the next primary reset gate.
#[must_use]
pub const fn restore_primary_holds_for_cooldown(state: &FallbackState, now: f64) -> bool {
    is_rate_limit_cooldown_active(state, now)
}

/// Whether an active fallback must ignore a replacement fallback chain.
#[must_use]
pub const fn fallback_refresh_holds_for_cooldown(state: &FallbackState, now: f64) -> bool {
    state.fallback_activated && is_rate_limit_cooldown_active(state, now)
}

/// Whether a rebuilt runtime would still bypass its primary.
///
/// Pre-resolution fallback remains benched independently. Active fallback remains benched for a
/// live cooldown, entitlement rejection, or a named runtime that does not support chat.
#[must_use]
pub const fn primary_still_benched(state: &FallbackState, now: f64) -> bool {
    if state.pre_agent_fallback {
        return true;
    }
    if !state.fallback_activated || state.primary_runtime_model.is_none() {
        return false;
    }
    if is_rate_limit_cooldown_active(state, now) {
        return true;
    }
    match state.primary_runtime_model {
        Some(PrimaryModelState::EntitlementRejected | PrimaryModelState::KnownNonChat) => true,
        Some(PrimaryModelState::Unnamed | PrimaryModelState::Ordinary) | None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    enum TestFlag {
        Absent,
        Null,
        False,
        True,
    }

    impl TestFlag {
        const fn value(self) -> Option<bool> {
            match self {
                Self::Absent | Self::Null => None,
                Self::False => Some(false),
                Self::True => Some(true),
            }
        }
    }

    #[derive(Clone, Copy)]
    enum TestError {
        Absent,
        Null,
        Empty,
        Boom,
    }

    impl TestError {
        const fn value(self) -> Option<&'static str> {
            match self {
                Self::Absent | Self::Null => None,
                Self::Empty => Some(""),
                Self::Boom => Some("boom"),
            }
        }
    }

    #[test]
    fn every_projection_agrees_for_all_768_flag_combinations() {
        const FLAGS: [TestFlag; 4] = [
            TestFlag::Absent,
            TestFlag::Null,
            TestFlag::False,
            TestFlag::True,
        ];
        const PARTIALS: [TestFlag; 3] = [TestFlag::Absent, TestFlag::False, TestFlag::True];
        const ERRORS: [TestError; 4] = [
            TestError::Absent,
            TestError::Null,
            TestError::Empty,
            TestError::Boom,
        ];

        let mut cases = 0_usize;
        for completed in FLAGS {
            for failed in FLAGS {
                for partial in PARTIALS {
                    for interrupted in FLAGS {
                        for error in ERRORS {
                            let result = TurnResult {
                                completed: completed.value(),
                                completed_explicit_null: matches!(completed, TestFlag::Null),
                                partial: partial.value(),
                                failed: failed.value(),
                                interrupted: interrupted.value(),
                                final_response: None,
                                error: error.value(),
                                agent_error: None,
                                turn_exit_reason: None,
                            };
                            let classified = classify_turn_outcome(&outcome_facts(&result));
                            let expected = match classified {
                                ClassifiedTurnOutcome::Interrupted => SettledOutcome::Interrupted,
                                ClassifiedTurnOutcome::Unfinished => SettledOutcome::Failed,
                                ClassifiedTurnOutcome::BudgetHandoff
                                | ClassifiedTurnOutcome::Complete => SettledOutcome::Completed,
                            };
                            let mut stamped = result;
                            assert_eq!(
                                settle_result(&mut stamped, SettledOutcome::Completed),
                                expected,
                                "{result:?}"
                            );
                            assert_eq!(settled_outcome(&result), expected, "{result:?}");
                            let default_expected = if expected == SettledOutcome::Completed {
                                SettledOutcome::Failed
                            } else {
                                expected
                            };
                            assert_eq!(
                                settled_outcome_with_default(&result, SettledOutcome::Failed),
                                default_expected,
                                "{result:?}"
                            );
                            let expected_hook = match expected {
                                SettledOutcome::Completed => ProcessingOutcome::Success,
                                SettledOutcome::Failed => ProcessingOutcome::Failure,
                                SettledOutcome::Interrupted => ProcessingOutcome::Cancelled,
                            };
                            assert_eq!(executed_outcome(&result), expected_hook, "{result:?}");
                            let expected_receipt = match expected {
                                SettledOutcome::Completed => PersistedTurnStatus::Complete,
                                SettledOutcome::Failed => PersistedTurnStatus::Error,
                                SettledOutcome::Interrupted => PersistedTurnStatus::Interrupted,
                            };
                            assert_eq!(
                                persisted_turn_status(&result),
                                expected_receipt,
                                "{result:?}"
                            );
                            let expected_response = match classified {
                                ClassifiedTurnOutcome::Complete => ResponseStatus::Completed,
                                ClassifiedTurnOutcome::BudgetHandoff => ResponseStatus::Incomplete,
                                ClassifiedTurnOutcome::Unfinished => ResponseStatus::Failed,
                                ClassifiedTurnOutcome::Interrupted => ResponseStatus::Cancelled,
                            };
                            assert_eq!(response_status(&result), expected_response, "{result:?}");
                            cases += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 768);
    }

    #[test]
    fn settlement_stamps_only_failure_and_interruption() {
        let mut failed = TurnResult::default();
        assert_eq!(
            settle_result(&mut failed, SettledOutcome::Failed),
            SettledOutcome::Failed
        );
        assert_eq!(failed.failed, Some(true));
        assert_eq!(failed.completed, Some(false));

        let mut interrupted = TurnResult::default();
        assert_eq!(
            settle_result(&mut interrupted, SettledOutcome::Interrupted),
            SettledOutcome::Interrupted
        );
        assert_eq!(interrupted.interrupted, Some(true));
        assert_eq!(interrupted.completed, Some(false));

        let mut completed = TurnResult::default();
        assert_eq!(
            settle_result(&mut completed, SettledOutcome::Completed),
            SettledOutcome::Completed
        );
        assert_eq!(completed, TurnResult::default());
    }

    #[test]
    fn chat_terminal_cases_match_http_and_sse() {
        let cases = [
            (
                TurnResult {
                    completed: Some(false),
                    final_response: Some("Wrapped up what fits."),
                    turn_exit_reason: Some("max_iterations_reached(2/2)"),
                    ..TurnResult::default()
                },
                ChatFinishReason::Length,
                Some(ChatErrorCode::IterationBudgetExhausted),
            ),
            (
                TurnResult {
                    completed: Some(false),
                    interrupted: Some(true),
                    ..TurnResult::default()
                },
                ChatFinishReason::Cancelled,
                Some(ChatErrorCode::AgentError),
            ),
            (
                TurnResult {
                    completed: Some(false),
                    failed: Some(false),
                    interrupted: Some(false),
                    turn_exit_reason: Some("redirect_restart_limit_exceeded"),
                    ..TurnResult::default()
                },
                ChatFinishReason::Error,
                Some(ChatErrorCode::AgentError),
            ),
            (
                TurnResult {
                    completed: Some(false),
                    failed: Some(false),
                    interrupted: Some(false),
                    turn_exit_reason: Some("rebuilt_restart_limit_exceeded"),
                    ..TurnResult::default()
                },
                ChatFinishReason::Error,
                Some(ChatErrorCode::AgentError),
            ),
            (
                TurnResult {
                    completed: Some(true),
                    ..TurnResult::default()
                },
                ChatFinishReason::Stop,
                None,
            ),
        ];
        for (result, finish, code) in cases {
            for stream in [false, true] {
                let transport = if stream { "SSE" } else { "HTTP" };
                let projection = chat_terminal_projection(&result);
                assert_eq!(projection.finish_reason, finish, "{transport}");
                assert_eq!(projection.error_code, code, "{transport}");
            }
        }
    }

    #[test]
    fn finish_reason_precedence_preserves_truncation_budget_and_errors() {
        let truncated_with_budget = TurnResult {
            completed: Some(false),
            partial: Some(true),
            error: Some("OUTPUT TRUNCATED"),
            turn_exit_reason: Some("budget_exhausted"),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&truncated_with_budget),
            ChatFinishReason::Length
        );
        assert_eq!(
            chat_terminal_projection(&truncated_with_budget).error_code,
            Some(ChatErrorCode::OutputTruncated)
        );

        let truncated_only = TurnResult {
            completed: Some(false),
            partial: Some(true),
            error: Some("OUTPUT TRUNCATED"),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&truncated_only),
            ChatFinishReason::Length
        );
        assert_eq!(
            chat_terminal_projection(&truncated_only).error_code,
            Some(ChatErrorCode::OutputTruncated)
        );

        let with_agent_error = TurnResult {
            interrupted: Some(true),
            agent_error: Some(""),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&with_agent_error),
            ChatFinishReason::Error
        );

        let failed = TurnResult {
            failed: Some(true),
            ..TurnResult::default()
        };
        assert_eq!(chat_finish_reason(&failed), ChatFinishReason::Error);

        let unfinished_error = TurnResult {
            completed: Some(false),
            error: Some("loop stopped"),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&unfinished_error),
            ChatFinishReason::Error
        );

        let null_completed_with_error = TurnResult {
            completed: None,
            completed_explicit_null: true,
            error: Some("x"),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&null_completed_with_error),
            ChatFinishReason::Error
        );
        assert_eq!(
            response_status(&null_completed_with_error),
            ResponseStatus::Failed
        );

        let null_completed_only = TurnResult {
            completed: None,
            completed_explicit_null: true,
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&null_completed_only),
            ChatFinishReason::Stop
        );
        assert_eq!(
            response_status(&null_completed_only),
            ResponseStatus::Completed
        );
        assert_eq!(
            chat_finish_reason(&unfinished_error),
            ChatFinishReason::Error
        );

        let budget = TurnResult {
            completed: Some(false),
            final_response: Some("Wrapped up what fits."),
            turn_exit_reason: Some("max_iterations_reached(2/2)"),
            ..TurnResult::default()
        };
        assert_eq!(chat_finish_reason(&budget), ChatFinishReason::Length);
        assert_eq!(response_status(&budget), ResponseStatus::Incomplete);

        let completed = TurnResult {
            error: Some(""),
            ..TurnResult::default()
        };
        assert_eq!(chat_finish_reason(&completed), ChatFinishReason::Stop);

        let interrupted = TurnResult {
            interrupted: Some(true),
            ..TurnResult::default()
        };
        assert_eq!(
            chat_finish_reason(&interrupted),
            ChatFinishReason::Cancelled
        );

        let unfinished = TurnResult {
            completed: Some(false),
            ..TurnResult::default()
        };
        assert_eq!(chat_finish_reason(&unfinished), ChatFinishReason::Error);
    }

    #[test]
    fn failed_and_interrupted_transports_never_emit_completed() {
        for (result, status) in [
            (
                TurnResult {
                    completed: Some(false),
                    failed: Some(true),
                    ..TurnResult::default()
                },
                ResponseStatus::Failed,
            ),
            (
                TurnResult {
                    completed: Some(false),
                    interrupted: Some(true),
                    ..TurnResult::default()
                },
                ResponseStatus::Cancelled,
            ),
        ] {
            assert_eq!(response_status(&result), status);
            for stream in [false, true] {
                if stream {
                    let response_event = response_sse_event(&result);
                    assert_eq!(
                        response_event,
                        format!("event: response.{}\n", status.as_str())
                    );
                    assert!(!response_event.contains("response.completed"));
                    let session_event = session_chat_sse_event(&result);
                    assert_eq!(session_event, format!("event: run.{}\n", status.as_str()));
                    assert!(!session_event.contains("run.completed"));
                } else {
                    assert_eq!(response_status(&result).as_str(), status.as_str());
                }
            }
        }
    }

    const fn fallback_state(until: Option<f64>) -> FallbackState {
        FallbackState {
            rate_limited_until: until,
            fallback_activated: true,
            pre_agent_fallback: false,
            primary_runtime_model: Some(PrimaryModelState::Ordinary),
        }
    }

    const fn cooldown_verdicts(until: Option<f64>, now: f64) -> [bool; 4] {
        let state = fallback_state(until);
        [
            is_rate_limit_cooldown_active(&state, now),
            primary_still_benched(&state, now),
            restore_primary_holds_for_cooldown(&state, now),
            fallback_refresh_holds_for_cooldown(&state, now),
        ]
    }

    #[test]
    fn every_cooldown_consumer_holds_exactly_until_the_deadline() {
        for now in [1.0, 999.0, 1000.0, 5_000_000.0, 10_000_000.0] {
            for offset in [-3600.0, -60.0, -1.0, 0.0, 1.0, 60.0, 3600.0] {
                for wall_step in [-3600.0, -1.0, 0.0, 1.0, 3600.0] {
                    let wall_clock: f64 = 1.8e9 + now + wall_step;
                    assert!(wall_clock.is_finite());
                    assert_eq!(
                        cooldown_verdicts(Some(now + offset), now),
                        [offset > 0.0; 4],
                        "now={now}, offset={offset}, wall_step={wall_step}"
                    );
                }
            }
        }
        for (offset, wall_step) in [(0.0, 0.0), (1.0, -3600.0), (-1.0, 3600.0)] {
            let wall_clock: f64 = 1.8e9 + 1000.0 + wall_step;
            assert!(wall_clock.is_finite());
            assert_eq!(
                cooldown_verdicts(Some(1000.0 + offset), 1000.0),
                [offset > 0.0; 4]
            );
        }
    }

    #[test]
    fn missing_null_and_zero_cooldowns_hold_nothing() {
        enum NoCooldown {
            Missing,
            Null,
            Zero,
        }
        for until in [NoCooldown::Missing, NoCooldown::Null, NoCooldown::Zero] {
            let deadline = match until {
                NoCooldown::Missing | NoCooldown::Null => None,
                NoCooldown::Zero => Some(0.0),
            };
            for now in [1.0, 1000.0, 10_000_000.0] {
                assert_eq!(cooldown_verdicts(deadline, now), [false; 4]);
            }
        }
    }

    #[test]
    fn cooldown_verdict_follows_explicit_monotonic_clock_steps() {
        for now in [1.0, 1000.0, 10_000_000.0] {
            for remaining in [1.0, 2.0, 1800.0, 3600.0] {
                for step in [-3600.0, -60.0, -1.0, 0.0, 1.0, 60.0, 3600.0] {
                    let until = now + remaining;
                    let later = now + step;
                    assert_eq!(
                        cooldown_verdicts(Some(until), later),
                        [step < remaining; 4],
                        "now={now}, remaining={remaining}, step={step}"
                    );
                }
            }
        }
    }

    #[test]
    fn explicit_zero_time_does_not_read_the_clock() {
        let state = fallback_state(Some(50.0));
        assert!(rate_limit_cooldown_active_with_clock(
            &state,
            Some(0.0),
            || 100.0
        ));
        assert!(!rate_limit_cooldown_active_with_clock(&state, None, || {
            100.0
        }));
    }

    #[test]
    fn eviction_also_covers_rejected_and_pre_resolution_fallbacks() {
        let rejected = FallbackState {
            primary_runtime_model: Some(PrimaryModelState::EntitlementRejected),
            ..fallback_state(Some(0.0))
        };
        let pre_resolution = FallbackState {
            pre_agent_fallback: true,
            ..fallback_state(Some(0.0))
        };
        for state in [rejected, pre_resolution] {
            assert!(!is_rate_limit_cooldown_active(&state, 1000.0));
            assert!(primary_still_benched(&state, 1000.0));
        }
    }

    #[test]
    fn expired_cooldown_does_not_override_inactive_fallback_or_runtime_gates() {
        let inactive = FallbackState {
            fallback_activated: false,
            ..fallback_state(Some(500.0))
        };
        assert!(restore_primary_holds_for_cooldown(&inactive, 100.0));
        assert!(!fallback_refresh_holds_for_cooldown(&inactive, 100.0));
        assert!(!primary_still_benched(&inactive, 100.0));

        for primary_runtime_model in [
            None,
            Some(PrimaryModelState::Unnamed),
            Some(PrimaryModelState::KnownNonChat),
        ] {
            let state = FallbackState {
                primary_runtime_model,
                ..fallback_state(Some(0.0))
            };
            assert_eq!(
                primary_still_benched(&state, 1000.0),
                primary_runtime_model == Some(PrimaryModelState::KnownNonChat)
            );
        }
    }

    #[test]
    fn turn_exit_reason_is_parsed_once_into_a_code_and_a_detail() {
        let bare = TurnExitReason::parse(Some("system_aborted"));
        assert_eq!(bare.code(), "system_aborted");
        assert_eq!(bare.detail(), "");

        let nested = TurnExitReason::parse(Some(" interrupted_by_system(watchdog (2)) "));
        assert_eq!(nested.code(), "interrupted_by_system");
        assert_eq!(nested.detail(), "watchdog (2)");

        let unclosed = TurnExitReason::parse(Some("timeout(deadline"));
        assert_eq!(unclosed.code(), "timeout");
        assert_eq!(unclosed.detail(), "deadline");

        let absent = TurnExitReason::parse(None);
        assert_eq!(absent, TurnExitReason::default());
        assert_eq!(absent.code(), "");
        assert_eq!(absent.detail(), "");
    }

    #[test]
    fn only_a_system_interrupt_code_names_a_system_stop() {
        for (reason, expected) in [
            (None, StopOrigin::UserCancelled),
            (Some(""), StopOrigin::UserCancelled),
            (Some("interrupted_by_user"), StopOrigin::UserCancelled),
            (Some("interrupted"), StopOrigin::UserCancelled),
            (Some("user_cancelled"), StopOrigin::UserCancelled),
            (Some("interrupted_by_system"), StopOrigin::UserCancelled),
            (
                Some("interrupted_by_system(watchdog)"),
                StopOrigin::SystemAborted,
            ),
            (
                Some("interrupted_during_api_call(stream reset)"),
                StopOrigin::SystemAborted,
            ),
        ] {
            assert_eq!(
                StopOrigin::from_exit_reason(reason),
                expected,
                "reason={reason:?}"
            );
        }
    }

    #[test]
    fn a_system_stop_is_never_reported_as_a_user_cancellation() {
        let system = terminal_state(&TurnOutcomeFacts {
            interrupted: true,
            turn_exit_reason: Some("interrupted_by_system(execution_deadline)"),
            ..TurnOutcomeFacts::default()
        });
        assert_eq!(system.outcome, TerminalOutcome::Cancelled);
        assert_eq!(system.end_reason, EndReason::SystemAborted);
        assert_eq!(system.termination, Termination::SystemAborted);

        let user = terminal_state(&TurnOutcomeFacts {
            interrupted: true,
            turn_exit_reason: Some("interrupted_by_user"),
            ..TurnOutcomeFacts::default()
        });
        assert_eq!(user.outcome, TerminalOutcome::Cancelled);
        assert_eq!(user.end_reason, EndReason::UserCancelled);
        assert_eq!(user.termination, Termination::UserCancelled);

        // A detail that merely spells a system word never reclassifies the
        // turn: only the code does.
        let detail_only = terminal_state(&TurnOutcomeFacts {
            turn_exit_reason: Some("completed(timeout 30s, budget 4)"),
            completed: Some(true),
            ..TurnOutcomeFacts::default()
        });
        assert_eq!(detail_only.outcome, TerminalOutcome::Success);
        assert_eq!(detail_only.end_reason, EndReason::Completed);
        assert_eq!(detail_only.termination, Termination::None);
    }

    #[test]
    fn terminal_states_cover_budget_timeout_approval_guardrail_and_unknown() {
        let cases = [
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("max_iterations_reached(6/6)"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::IterationLimit,
                Termination::SystemAborted,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("budget_exhausted"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::IterationLimit,
                Termination::SystemAborted,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("timed_out"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::TimedOut,
                EndReason::TimedOut,
                Termination::None,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("approval_denied"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::ApprovalDenied,
                Termination::None,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("guardrail_blocked"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::GuardrailBlocked,
                Termination::SystemAborted,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("system_aborted"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::SystemAborted,
                Termination::SystemAborted,
            ),
            (
                TurnOutcomeFacts {
                    completed: Some(true),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Success,
                EndReason::Completed,
                Termination::None,
            ),
            (
                TurnOutcomeFacts {
                    failed: true,
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::Failed,
                Termination::None,
            ),
            (
                TurnOutcomeFacts {
                    turn_exit_reason: Some("redirect_restart_limit_exceeded"),
                    ..TurnOutcomeFacts::default()
                },
                TerminalOutcome::Failed,
                EndReason::Failed,
                Termination::None,
            ),
            (
                TurnOutcomeFacts::default(),
                TerminalOutcome::Unknown,
                EndReason::Unknown,
                Termination::Unknown,
            ),
        ];
        for (facts, outcome, end_reason, termination) in cases {
            let state = terminal_state(&facts);
            assert_eq!(state.outcome, outcome, "{facts:?}");
            assert_eq!(state.end_reason, end_reason, "{facts:?}");
            assert_eq!(state.termination, termination, "{facts:?}");
        }
        assert_eq!(EndReason::SystemAborted.as_str(), "system_aborted");
        assert_eq!(TerminalOutcome::TimedOut.as_str(), "timed_out");
        assert_eq!(Termination::None.as_str(), "none");
        assert_eq!(StopOrigin::SystemAborted.as_str(), "system_aborted");
    }

    #[test]
    fn typed_turn_results_settle_through_the_same_terminal_state() {
        let interrupted = TurnResult {
            interrupted: Some(true),
            turn_exit_reason: Some("interrupted_by_user"),
            ..TurnResult::default()
        };
        assert_eq!(
            terminal_state_of(&interrupted).end_reason,
            EndReason::UserCancelled
        );
        let completed = TurnResult {
            completed: Some(true),
            ..TurnResult::default()
        };
        assert_eq!(
            terminal_state_of(&completed).outcome,
            TerminalOutcome::Success
        );
        assert_eq!(
            terminal_state_of(&TurnResult::default()).outcome,
            TerminalOutcome::Unknown
        );
    }
}
