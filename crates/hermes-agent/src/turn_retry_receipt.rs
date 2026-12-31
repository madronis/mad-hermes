//! Per-turn retry receipts.
//!
//! A receipt opens on the first retry of a cause, counts every attempt of that
//! episode, and closes exactly once with a structured outcome. Receipts carry
//! counts only, never discarded response text, so exposing them on the turn
//! result cannot replay content a user already saw.
//!
//! Both the per-receipt counters and the resolved list are bounded: a hostile
//! retry loop can extend an episode forever without growing turn state.
//!
//! The module also owns the one canonical turn-outcome verdict every gateway
//! surface projects, so a status, exit code, or receipt never reads the turn
//! flags through a second, divergent table.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Maximum number of closed receipts retained on one turn result.
pub const MAX_RETRY_RECEIPTS: usize = 12;
/// Maximum attempts counted inside one receipt.
pub const MAX_RETRY_ATTEMPTS: u32 = 65_535;
/// Maximum visible characters counted as discarded or delivered per receipt.
pub const MAX_RETRY_CHARS: u64 = 1 << 30;
/// Maximum provider wait accumulated per receipt, in milliseconds.
pub const MAX_RETRY_WAIT_MS: u64 = 86_400_000;

/// Why a retry episode started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryCause {
    /// Tool-call arguments were not a JSON object.
    InvalidToolArgs,
    /// A tool call named a tool the turn does not offer.
    InvalidToolName,
    /// The turn waited before retrying a provider request.
    ProviderDelay,
}

impl RetryCause {
    /// Stable wire spelling used on the turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidToolArgs => "invalid_tool_args",
            Self::InvalidToolName => "invalid_tool_name",
            Self::ProviderDelay => "provider_delay",
        }
    }

    /// Human-facing label used in one-line status output.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InvalidToolArgs => "invalid tool arguments",
            Self::InvalidToolName => "unknown tool name",
            Self::ProviderDelay => "provider retry wait",
        }
    }
}

/// How a retry episode ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryOutcome {
    /// A later response or request went through.
    Succeeded,
    /// The recovery budget ran out and the turn failed.
    Exhausted,
    /// A user interrupt or shutdown ended the wait or turn first.
    Aborted,
}

impl RetryOutcome {
    /// Stable wire spelling used on the turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Succeeded => "succeeded",
            Self::Exhausted => "exhausted",
            Self::Aborted => "aborted",
        }
    }
}

/// Who asked for an interrupt that a retry settlement consumed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptIssuer {
    /// A person stopped the turn.
    User,
    /// A host or supervisor stopped the turn.
    System,
    /// A deadline stopped the turn.
    Timeout,
    /// Process shutdown stopped the turn.
    Shutdown,
}

impl InterruptIssuer {
    /// Stable wire spelling used on the turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::System => "system",
            Self::Timeout => "timeout",
            Self::Shutdown => "shutdown",
        }
    }
}

/// One closed retry episode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetryReceipt {
    /// Cause that opened the episode.
    pub cause: RetryCause,
    /// Retries counted in the episode, saturated at [`MAX_RETRY_ATTEMPTS`].
    pub attempts: u32,
    /// Visible characters in thrown-away responses that never reached the user.
    #[serde(default)]
    pub discarded_chars: u64,
    /// Visible characters that were already streamed to the user.
    #[serde(default)]
    pub delivered_chars: u64,
    /// Milliseconds spent waiting before provider retries.
    #[serde(default)]
    pub waited_ms: u64,
    /// Final outcome of the episode.
    #[serde(alias = "resolution")]
    pub outcome: RetryOutcome,
    /// Who issued the interrupt that closed the episode, when one did.
    ///
    /// Captured before settlement clears the pending interrupt, so the settled
    /// receipt keeps the attribution after the live turn state is reset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupt_issuer: Option<InterruptIssuer>,
}

impl RetryReceipt {
    /// Return the final outcome of the episode.
    #[must_use]
    pub const fn resolution(&self) -> RetryOutcome {
        self.outcome
    }

    /// Return the accumulated provider wait in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn waited_seconds(&self) -> f64 {
        self.waited_ms as f64 / 1_000.0
    }

    /// Render the one-line status description; counts only, never response text.
    #[must_use]
    pub fn describe(&self) -> String {
        let attempts = if self.attempts == 1 {
            "attempt"
        } else {
            "attempts"
        };
        let mut parts = vec![format!("{} {attempts}", self.attempts)];
        if self.waited_ms > 0 {
            parts.push(format!("waited {:.1}s", self.waited_seconds()));
        }
        if self.discarded_chars > 0 || self.delivered_chars > 0 {
            parts.push(format!(
                "{} chars discarded, {} already shown",
                self.discarded_chars, self.delivered_chars
            ));
        }
        format!(
            "Retry {}: {} ({})",
            self.outcome.as_str(),
            self.cause.label(),
            parts.join(", ")
        )
    }
}

/// Pending interrupt attribution for one turn.
///
/// A settlement captures the issuer before it clears the state, so the settled
/// receipt and the turn's final outcome keep naming who stopped the turn after
/// the live interrupt is reset.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InterruptState {
    pending: Option<InterruptIssuer>,
}

impl InterruptState {
    /// Create an empty state.
    #[must_use]
    pub const fn new() -> Self {
        Self { pending: None }
    }

    /// Record who issued the pending interrupt.
    pub fn request(&mut self, issuer: InterruptIssuer) {
        self.pending = Some(issuer);
    }

    /// Read the pending issuer without clearing it.
    #[must_use]
    pub const fn capture(&self) -> Option<InterruptIssuer> {
        self.pending
    }

    /// Clear the pending issuer after settlement consumed it.
    pub fn settle(&mut self) -> Option<InterruptIssuer> {
        self.pending.take()
    }
}

/// Bounded per-turn retry receipt state.
#[derive(Debug, Default)]
pub struct RetryReceiptLog {
    open: HashMap<RetryCause, RetryReceipt>,
    resolved: Vec<RetryReceipt>,
    dropped_receipts: u32,
}

impl RetryReceiptLog {
    /// Create an empty log for a new turn.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return how many closed receipts exceeded the retained-list bound.
    #[must_use]
    pub const fn dropped_receipts(&self) -> u32 {
        self.dropped_receipts
    }

    /// Return whether the log currently holds an open episode.
    #[must_use]
    pub fn has_open(&self, cause: RetryCause) -> bool {
        self.open.contains_key(&cause)
    }

    /// Book one retry.
    ///
    /// `response_text` belongs to a response the loop throws away when
    /// `discarded` is set. The visible portion already covered by
    /// `delivered_text` was streamed to the user; the rest never showed.
    pub fn note_attempt(
        &mut self,
        cause: RetryCause,
        response_text: Option<&str>,
        delivered_text: Option<&str>,
        discarded: bool,
        waited: Duration,
    ) {
        let receipt = self.open.entry(cause).or_insert_with(|| RetryReceipt {
            cause,
            attempts: 0,
            discarded_chars: 0,
            delivered_chars: 0,
            waited_ms: 0,
            outcome: RetryOutcome::Succeeded,
            interrupt_issuer: None,
        });
        receipt.attempts = receipt.attempts.saturating_add(1).min(MAX_RETRY_ATTEMPTS);
        let waited_ms = u64::try_from(waited.as_millis()).unwrap_or(MAX_RETRY_WAIT_MS);
        receipt.waited_ms = receipt
            .waited_ms
            .saturating_add(waited_ms)
            .min(MAX_RETRY_WAIT_MS);
        if discarded {
            let _ = note_discarded_chars(receipt, response_text, delivered_text);
        }
    }

    /// Close the open episode for `cause`, if any.
    ///
    /// Closing the same cause again returns `None` and never rewrites the first
    /// resolution, so one episode produces one receipt. Resolved receipts past
    /// [`MAX_RETRY_RECEIPTS`] are counted in [`Self::dropped_receipts`] rather
    /// than silently discarded.
    pub fn resolve(&mut self, cause: RetryCause, outcome: RetryOutcome) -> Option<RetryReceipt> {
        self.resolve_with_issuer(cause, outcome, None)
    }

    /// Close the open episode for `cause`, stamping the issuer that settled it.
    ///
    /// The issuer is stamped before the receipt is retained, so the copy
    /// [`Self::take_all`] later yields and the copy returned here carry the
    /// same attribution.
    fn resolve_with_issuer(
        &mut self,
        cause: RetryCause,
        outcome: RetryOutcome,
        issuer: Option<InterruptIssuer>,
    ) -> Option<RetryReceipt> {
        let mut receipt = self.open.remove(&cause)?;
        receipt.outcome = outcome;
        receipt.interrupt_issuer = issuer;
        if self.resolved.len() < MAX_RETRY_RECEIPTS {
            self.resolved.push(receipt.clone());
        } else {
            self.dropped_receipts = self.dropped_receipts.saturating_add(1);
        }
        Some(receipt)
    }

    /// Close every open episode with the turn's final outcome.
    ///
    /// Returns only the receipts closed by this call, so a caller that already
    /// announced a loop-level resolution does not announce it twice.
    pub fn close_open(&mut self, outcome: RetryOutcome) -> Vec<RetryReceipt> {
        self.close_open_with_issuer(outcome, None)
    }

    /// Close every open episode with one captured issuer.
    ///
    /// The issuer is stamped on each settled receipt before it is retained, so
    /// the returned list and the log's later [`Self::take_all`] projection keep
    /// the same attribution.
    fn close_open_with_issuer(
        &mut self,
        outcome: RetryOutcome,
        issuer: Option<InterruptIssuer>,
    ) -> Vec<RetryReceipt> {
        let causes: Vec<RetryCause> = self.open.keys().copied().collect();
        let mut closed = Vec::new();
        for cause in causes {
            if let Some(receipt) = self.resolve_with_issuer(cause, outcome, issuer) {
                closed.push(receipt);
            }
        }
        closed
    }

    /// Close every open episode, attributing it to the issuer captured before
    /// the settlement clears the turn's interrupt state.
    ///
    /// The pending issuer is read first, every open receipt is closed with that
    /// issuer stamped on both the retained and the returned copies, and only
    /// then is the live state cleared. A receipt closed here keeps the issuer
    /// even if the interrupt state is reset or reused afterwards.
    pub fn close_open_attributed(
        &mut self,
        outcome: RetryOutcome,
        interrupts: &mut InterruptState,
    ) -> Vec<RetryReceipt> {
        let issuer = interrupts.capture();
        let closed = self.close_open_with_issuer(outcome, issuer);
        interrupts.settle();
        closed
    }

    /// Take every receipt accumulated for the turn result.
    pub fn take_all(&mut self) -> Vec<RetryReceipt> {
        std::mem::take(&mut self.resolved)
    }
}

/// Key under which a turn boundary records its canonical outcome.
///
/// `run_conversation` stamps it once for wire readers (SDK consumers, plugins,
/// JSON emitters); in-process surfaces call [`classify_turn_outcome`] on the
/// result they hold so a later owner-applied flag (a gateway stop, settlement's
/// `failed` stamp) is never shadowed by an older record.
pub const TURN_OUTCOME_KEY: &str = "turn_outcome";

/// How one conversation turn ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassifiedTurnOutcome {
    /// A user interrupt or shutdown ended the turn first.
    Interrupted,
    /// The iteration budget ran out after a resumable wrap-up summary was kept.
    BudgetHandoff,
    /// The turn failed or was cut off before it finished.
    Unfinished,
    /// The turn finished with a normal reply.
    Complete,
}

impl ClassifiedTurnOutcome {
    /// Stable wire spelling used under [`TURN_OUTCOME_KEY`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interrupted => "interrupted",
            Self::BudgetHandoff => "budget_handoff",
            Self::Unfinished => "unfinished",
            Self::Complete => "complete",
        }
    }
}

/// Typed terminal facts that decide one turn's outcome.
///
/// The producer may set or omit each flag exactly as it does in the result
/// dict: an absent `completed` means an ordinary complete turn, while an
/// explicit `false` means the loop stopped before the work finished.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct TurnOutcomeFacts<'a> {
    /// Response text, including a partial fragment or a failure notice.
    pub final_response: Option<&'a str>,
    /// Whether the turn was interrupted.
    pub interrupted: bool,
    /// Whether the turn failed.
    pub failed: bool,
    /// Whether incomplete response text was retained.
    pub partial: bool,
    /// Explicit completion value; absent means an ordinary complete result.
    pub completed: Option<bool>,
    /// Failure or cut-off description.
    pub error: Option<&'a str>,
    /// Internal reason the turn loop exited.
    pub turn_exit_reason: Option<&'a str>,
    /// Producer declaration that response text contains a retained answer.
    pub answer_kept: Option<bool>,
}

impl<'a> TurnOutcomeFacts<'a> {
    /// Read the terminal facts from a turn-result object.
    ///
    /// A non-object result carries no flags; [`classify_turn_outcome_value`] reads
    /// that case as unfinished.
    #[must_use]
    pub fn from_value(result: &'a Value) -> Self {
        let Some(object) = result.as_object() else {
            return Self::default();
        };
        Self {
            final_response: object.get("final_response").and_then(Value::as_str),
            interrupted: json_flag(object, "interrupted"),
            failed: json_flag(object, "failed"),
            partial: json_flag(object, "partial"),
            completed: object.get("completed").and_then(Value::as_bool),
            error: object.get("error").and_then(Value::as_str),
            turn_exit_reason: object.get("turn_exit_reason").and_then(Value::as_str),
            answer_kept: object.get("answer_kept").map(json_truthy),
        }
    }
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|value| value != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

fn json_flag(object: &Map<String, Value>, key: &str) -> bool {
    object.get(key).is_some_and(json_truthy)
}

/// Whether a non-failed, non-interrupted iteration-limit turn kept a summary.
///
/// `completed` is false because the work did not finish in that turn, but the
/// turn is a resumable boundary rather than a provider failure.
#[must_use]
pub fn is_max_iteration_handoff(facts: &TurnOutcomeFacts<'_>) -> bool {
    !facts.failed
        && !facts.interrupted
        && facts.completed == Some(false)
        && facts
            .turn_exit_reason
            .is_some_and(|reason| reason.starts_with("max_iterations_reached("))
        && facts
            .final_response
            .is_some_and(|text| !text.trim().is_empty())
}

/// Classify every consumer's view of a turn through one ordered decision.
///
/// `unfinished` covers failed turns and cut-off ones that carry
/// `partial`/`error` but no `failed` key. A non-object result is unfinished.
#[must_use]
pub fn classify_turn_outcome(facts: &TurnOutcomeFacts<'_>) -> ClassifiedTurnOutcome {
    if facts.interrupted {
        return ClassifiedTurnOutcome::Interrupted;
    }
    if is_max_iteration_handoff(facts) {
        return ClassifiedTurnOutcome::BudgetHandoff;
    }
    if facts.failed
        || facts.error.is_some_and(|error| !error.is_empty())
        || facts.partial
        || facts.completed == Some(false)
    {
        ClassifiedTurnOutcome::Unfinished
    } else {
        ClassifiedTurnOutcome::Complete
    }
}

/// Classify a JSON turn result, reading it as unfinished when it is not an object.
#[must_use]
pub fn classify_turn_outcome_value(result: &Value) -> ClassifiedTurnOutcome {
    if !result.is_object() {
        return ClassifiedTurnOutcome::Unfinished;
    }
    classify_turn_outcome(&TurnOutcomeFacts::from_value(result))
}

/// Whether an unfinished turn's `final_response` is model answer text worth showing as done.
///
/// A producer that states `answer_kept` decides, except that text equal to
/// `error` is always the host's own copy. A Hermes stop notice on an
/// always-notice exit ([`HERMES_NOTICE_EXITS`]) is never model text. Without
/// `answer_kept`, a `failed` result's text is copy unless it is also `partial`.
#[must_use]
pub fn kept_answer_text(facts: &TurnOutcomeFacts<'_>) -> bool {
    let Some(text) = facts.final_response else {
        return false;
    };
    if text.trim().is_empty() {
        return false;
    }
    let error = facts.error.unwrap_or_default().trim();
    if let Some(kept) = facts.answer_kept {
        return kept && text.trim() != error;
    }
    if is_hermes_notice_reply(
        facts.final_response,
        facts.final_response,
        facts.turn_exit_reason,
    ) {
        return false;
    }
    (facts.partial || !facts.failed) && text.trim() != error
}

/// Exits whose `final_response` is always Hermes's own stop notice, never
/// model answer text (#179342).
pub const HERMES_NOTICE_EXITS: [&str; 3] = [
    "guardrail_halt",
    "empty_response_exhausted",
    "local_processing_error(",
];

/// Whether the reply is Hermes's own stop notice rather than model text: an
/// always-notice exit, or the completion explainer replaced an empty reply.
///
/// The producer stamps `answer_kept: false` from this so settlement never
/// marks the notice a partial model answer ([`kept_answer_text`]); only a
/// real, uninterrupted response is explained, so callers check `interrupted`
/// before consulting this.
#[must_use]
pub fn is_hermes_notice_reply(
    unexplained: Option<&str>,
    final_response: Option<&str>,
    turn_exit_reason: Option<&str>,
) -> bool {
    let explained_empty = final_response != unexplained
        && matches!(unexplained.unwrap_or_default().trim(), "" | "(empty)");
    let notice = explained_empty
        || HERMES_NOTICE_EXITS
            .iter()
            .any(|prefix| turn_exit_reason.unwrap_or_default().starts_with(prefix));
    notice && final_response.is_some_and(|text| !text.is_empty())
}

/// Stamp `answer_kept: false` into a turn result when its reply is Hermes's
/// own stop notice. Returns whether the field was written; a result that may
/// hold model text is left untouched.
pub fn stamp_hermes_notice_reply(
    result: &mut Value,
    unexplained: Option<&str>,
    turn_exit_reason: Option<&str>,
) -> bool {
    let final_response = result.get("final_response").and_then(Value::as_str);
    if !is_hermes_notice_reply(unexplained, final_response, turn_exit_reason) {
        return false;
    }
    let Some(object) = result.as_object_mut() else {
        return false;
    };
    object.insert("answer_kept".to_owned(), Value::Bool(false));
    true
}

/// Mark an unfinished turn `partial` only when it kept a real model answer.
///
/// A synthetic failure notice, whitespace, and an interrupted turn never
/// become `partial`. A Hermes stop notice on an always-notice exit is stamped
/// `answer_kept: false` here, so [`prepare_turn_result`] never marks it a
/// partial model answer. Returns whether the flag was set.
pub fn mark_partial_for_kept_answer(result: &mut Value) -> bool {
    let facts = TurnOutcomeFacts::from_value(result);
    if facts.interrupted {
        return false;
    }
    // The producer's explicit `answer_kept` decides; otherwise only a turn that
    // stopped short without faulting implies it kept its text.
    if facts.answer_kept.is_none()
        && is_hermes_notice_reply(
            facts.final_response,
            facts.final_response,
            facts.turn_exit_reason,
        )
    {
        let unexplained = facts.final_response.map(str::to_owned);
        let exit_reason = facts.turn_exit_reason.map(str::to_owned);
        let _ = stamp_hermes_notice_reply(result, unexplained.as_deref(), exit_reason.as_deref());
        return false;
    }
    let kept = facts
        .answer_kept
        .unwrap_or(facts.completed == Some(false) && !facts.failed);
    if !kept || !kept_answer_text(&facts) {
        return false;
    }
    let Some(object) = result.as_object_mut() else {
        return false;
    };
    object.insert("partial".to_owned(), Value::Bool(true));
    true
}

/// Stamp [`TURN_OUTCOME_KEY`] with the canonical verdict and return it.
///
/// A non-object result is classified as unfinished and cannot be stamped.
pub fn stamp_turn_outcome(result: &mut Value) -> ClassifiedTurnOutcome {
    let outcome = classify_turn_outcome_value(result);
    if let Some(object) = result.as_object_mut() {
        object.insert(
            TURN_OUTCOME_KEY.to_owned(),
            Value::String(outcome.as_str().to_owned()),
        );
    }
    outcome
}

/// Settle one result for storage: apply the caller's fallback, flags, and the canonical stamp.
///
/// `fallback` is the producer's own verdict (a worker that already knows the
/// turn failed). It replaces a complete or budget-handoff projection; a named
/// failure or interruption always wins. When the settled outcome is failed,
/// `partial` is set only for a kept real model answer. Returns the verdict the
/// canonical stamp now records, so a budget handoff keeps its boundary label
/// when the caller's fallback settles it as completed.
pub fn prepare_turn_result(
    result: &mut Value,
    fallback: ClassifiedTurnOutcome,
) -> ClassifiedTurnOutcome {
    let mut outcome = classify_turn_outcome_value(result);
    if matches!(
        outcome,
        ClassifiedTurnOutcome::Complete | ClassifiedTurnOutcome::BudgetHandoff
    ) {
        outcome = fallback;
    }
    if outcome == ClassifiedTurnOutcome::Unfinished {
        let _ = mark_partial_for_kept_answer(result);
    }
    if matches!(
        outcome,
        ClassifiedTurnOutcome::Unfinished | ClassifiedTurnOutcome::Interrupted
    ) {
        let Some(object) = result.as_object_mut() else {
            return outcome;
        };
        let flag = if outcome == ClassifiedTurnOutcome::Unfinished {
            "failed"
        } else {
            "interrupted"
        };
        object.insert(flag.to_owned(), Value::Bool(true));
        object.insert("completed".to_owned(), Value::Bool(false));
    }
    stamp_turn_outcome(result)
}

/// Accumulate discarded/delivered visible characters into one receipt.
///
/// Returns `false` without scanning when both counters already sit at
/// [`MAX_RETRY_CHARS`], so a hostile retry stream cannot keep paying an O(N)
/// `chars().count()` cost after the counters can no longer change.
fn note_discarded_chars(
    receipt: &mut RetryReceipt,
    response_text: Option<&str>,
    delivered_text: Option<&str>,
) -> bool {
    if receipt.delivered_chars >= MAX_RETRY_CHARS && receipt.discarded_chars >= MAX_RETRY_CHARS {
        return false;
    }
    let total = visible_chars(response_text);
    let delivered = visible_chars(delivered_text).min(total);
    receipt.delivered_chars = receipt
        .delivered_chars
        .saturating_add(delivered)
        .min(MAX_RETRY_CHARS);
    receipt.discarded_chars = receipt
        .discarded_chars
        .saturating_add(total.saturating_sub(delivered))
        .min(MAX_RETRY_CHARS);
    true
}

/// Count visible characters in a response carrier without retaining its text.
fn visible_chars(text: Option<&str>) -> u64 {
    let Some(text) = text else {
        return 0;
    };
    u64::try_from(text.trim().chars().count()).unwrap_or(MAX_RETRY_CHARS)
}

/// How a turn resumes after a successful fallback switch.
///
/// Every value is a distinct restart bound and refund. The enum is the one
/// owner of the resume vocabulary, so a new turn-loop site cannot invent a
/// fifth way to continue a switched turn without answering every contract
/// question below.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackResume {
    /// Break out of the retry loop into the restart path, which re-runs
    /// preparation against the fallback: restart armed, retry and
    /// compression counters zeroed.
    RestartAttempt,
    /// Continue the outer loop so preflight runs against the fallback's
    /// window. The empty call is refunded and the empty-retry streak cleared.
    OuterContinue,
    /// Hand a Codex reasoning-only stall back to the fallback: the Codex
    /// streaks are cleared and a grace call is granted when the stall used the
    /// last iteration.
    CodexStallHandoff,
    /// Re-run the same user turn on the generic loop after a Codex app-server
    /// failed before that loop started. Nothing in the loop exists yet to reset.
    RerunTurn,
}

impl FallbackResume {
    /// Stable wire spelling of this resume.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RestartAttempt => "restart_attempt",
            Self::OuterContinue => "outer_continue",
            Self::CodexStallHandoff => "codex_stall_handoff",
            Self::RerunTurn => "rerun_turn",
        }
    }

    /// Whether this resume zeroes the turn's retry and compression counters.
    #[must_use]
    pub const fn resets_retry_counters(self) -> bool {
        matches!(self, Self::RestartAttempt)
    }

    /// Whether this resume carries the refunded API call count.
    #[must_use]
    pub const fn carries_api_call_count(self) -> bool {
        matches!(self, Self::OuterContinue)
    }

    /// Whether this resume may grant the fallback one call beyond the budget.
    #[must_use]
    pub const fn grants_grace_call(self) -> bool {
        matches!(self, Self::CodexStallHandoff)
    }
}

/// A fallback switch that violates the [`PostFallbackTransition`] contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum FallbackTransitionError {
    /// A resume other than [`FallbackResume::RestartAttempt`] carried retry counters.
    #[error("retry counters are reset exactly on restart_attempt")]
    RetryCountersOutsideRestart,
    /// [`FallbackResume::RestartAttempt`] arrived without both counters.
    #[error("restart_attempt requires both retry counters")]
    MissingRestartCounters,
    /// [`FallbackResume::RestartAttempt`] arrived with a non-zero counter.
    #[error("restart_attempt zeroes both retry counters")]
    NonZeroRestartCounters,
    /// A resume other than [`FallbackResume::OuterContinue`] carried an API call count.
    #[error("api_call_count is carried exactly on outer_continue")]
    ApiCallCountOutsideOuterContinue,
    /// [`FallbackResume::OuterContinue`] arrived without the refunded call count.
    #[error("outer_continue requires the refunded api call count")]
    MissingRefundedCallCount,
    /// A resume other than [`FallbackResume::CodexStallHandoff`] granted a grace call.
    #[error("only codex_stall_handoff grants a grace call")]
    GraceCallOutsideCodexHandoff,
}

/// What a successful fallback switch left the turn with.
///
/// Counters a resume does not own are `None`: the call site keeps its own
/// value. Construction validates every cross-field invariant, so an exhaustive
/// match on [`FallbackResume`] cannot read a counter the resume never set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostFallbackTransition {
    resume: FallbackResume,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retry_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    compression_attempts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    api_call_count: Option<u32>,
    #[serde(default)]
    grace_call: bool,
}

impl PostFallbackTransition {
    /// Validate and build one switch result.
    ///
    /// # Errors
    ///
    /// Returns the first violated cross-field invariant: both retry counters
    /// are present and zero exactly on [`FallbackResume::RestartAttempt`], the
    /// refunded API call count is carried exactly on
    /// [`FallbackResume::OuterContinue`], and only
    /// [`FallbackResume::CodexStallHandoff`] may grant a grace call.
    pub fn new(
        resume: FallbackResume,
        retry_count: Option<u32>,
        compression_attempts: Option<u32>,
        api_call_count: Option<u32>,
        grace_call: bool,
    ) -> Result<Self, FallbackTransitionError> {
        let transition = Self {
            resume,
            retry_count,
            compression_attempts,
            api_call_count,
            grace_call,
        };
        transition.validate()?;
        Ok(transition)
    }

    /// Build the restart transition that zeroes both retry counters.
    #[must_use]
    pub const fn restart_attempt() -> Self {
        Self {
            resume: FallbackResume::RestartAttempt,
            retry_count: Some(0),
            compression_attempts: Some(0),
            api_call_count: None,
            grace_call: false,
        }
    }

    /// Build the outer-continue transition carrying the refunded call count.
    #[must_use]
    pub const fn outer_continue(refunded_api_call_count: u32) -> Self {
        Self {
            resume: FallbackResume::OuterContinue,
            retry_count: None,
            compression_attempts: None,
            api_call_count: Some(refunded_api_call_count),
            grace_call: false,
        }
    }

    /// Build the Codex stall handoff, optionally granting the grace call.
    #[must_use]
    pub const fn codex_stall_handoff(grace_call: bool) -> Self {
        Self {
            resume: FallbackResume::CodexStallHandoff,
            retry_count: None,
            compression_attempts: None,
            api_call_count: None,
            grace_call,
        }
    }

    /// Build the re-run transition that resets nothing inside the loop.
    #[must_use]
    pub const fn rerun_turn() -> Self {
        Self {
            resume: FallbackResume::RerunTurn,
            retry_count: None,
            compression_attempts: None,
            api_call_count: None,
            grace_call: false,
        }
    }

    fn validate(&self) -> Result<(), FallbackTransitionError> {
        match self.resume {
            FallbackResume::RestartAttempt => match (self.retry_count, self.compression_attempts) {
                (Some(0), Some(0)) => {}
                (Some(_), Some(_)) => {
                    return Err(FallbackTransitionError::NonZeroRestartCounters);
                }
                _ => return Err(FallbackTransitionError::MissingRestartCounters),
            },
            FallbackResume::OuterContinue
            | FallbackResume::CodexStallHandoff
            | FallbackResume::RerunTurn => {
                if self.retry_count.is_some() || self.compression_attempts.is_some() {
                    return Err(FallbackTransitionError::RetryCountersOutsideRestart);
                }
            }
        }
        match self.resume {
            FallbackResume::OuterContinue => {
                if self.api_call_count.is_none() {
                    return Err(FallbackTransitionError::MissingRefundedCallCount);
                }
            }
            FallbackResume::RestartAttempt
            | FallbackResume::CodexStallHandoff
            | FallbackResume::RerunTurn => {
                if self.api_call_count.is_some() {
                    return Err(FallbackTransitionError::ApiCallCountOutsideOuterContinue);
                }
            }
        }
        if self.grace_call && !self.resume.grants_grace_call() {
            return Err(FallbackTransitionError::GraceCallOutsideCodexHandoff);
        }
        Ok(())
    }

    /// How the turn resumes.
    #[must_use]
    pub const fn resume(self) -> FallbackResume {
        self.resume
    }

    /// Whether the restart path was armed and the caller must break.
    #[must_use]
    pub const fn restart_armed(self) -> bool {
        self.resume.resets_retry_counters()
    }

    /// The retry and compression counters a restart resumes with.
    #[must_use]
    pub const fn restart_counters(self) -> Option<(u32, u32)> {
        match (self.retry_count, self.compression_attempts) {
            (Some(retry_count), Some(compression_attempts)) => {
                Some((retry_count, compression_attempts))
            }
            _ => None,
        }
    }

    /// The turn's call count after the outer-continue refund.
    #[must_use]
    pub const fn refunded_api_call_count(self) -> Option<u32> {
        self.api_call_count
    }

    /// Whether the fallback was granted one call beyond the budget.
    #[must_use]
    pub const fn grace_call(self) -> bool {
        self.grace_call
    }

    /// The restart retry count, when this resume owns it.
    #[must_use]
    pub const fn retry_count(self) -> Option<u32> {
        self.retry_count
    }

    /// The restart compression-attempt count, when this resume owns it.
    #[must_use]
    pub const fn compression_attempts(self) -> Option<u32> {
        self.compression_attempts
    }
}

/// Resolve one fallback attempt into its typed post-switch transition.
///
/// `switched` is what the provider chain answered: `None` means no fallback
/// took over, so the caller keeps its own terminal path and none of the
/// counters are read or validated. On a switch the inputs are validated with
/// [`PostFallbackTransition::new`].
///
/// # Errors
///
/// Returns the violated [`PostFallbackTransition`] invariant when a fallback
/// did take over and the inputs do not describe that resume.
pub fn activate_fallback_transition(
    switched: bool,
    resume: FallbackResume,
    retry_counters: Option<(u32, u32)>,
    refunded_api_call_count: Option<u32>,
    grace_call: bool,
) -> Result<Option<PostFallbackTransition>, FallbackTransitionError> {
    if !switched {
        return Ok(None);
    }
    let (retry_count, compression_attempts) = match retry_counters {
        Some((retry_count, compression_attempts)) => {
            (Some(retry_count), Some(compression_attempts))
        }
        None => (None, None),
    };
    PostFallbackTransition::new(
        resume,
        retry_count,
        compression_attempts,
        refunded_api_call_count,
        grace_call,
    )
    .map(Some)
}

/// Hermes's own line inside a streamed reply when the connection dropped inside a tool call.
pub const STREAM_RECONNECTING_NOTICE: &str =
    "\u{26a0} Connection dropped mid tool-call; reconnecting\u{2026}";
/// Hermes's own line inside a streamed reply when the connection dropped on the Codex route.
pub const CODEX_RECONNECTING_NOTICE: &str = "\u{26a0} Connection dropped; reconnecting\u{2026}";

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::truncation_billing_and_prompt::{
        STREAM_NOTICES_RE, stalled_tool_notice, without_stream_notices,
    };

    #[test]
    fn one_episode_counts_attempts_wait_and_discarded_text_once() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("discarded reply"),
            Some("discarded"),
            true,
            Duration::from_millis(150),
        );
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("kept reply"),
            None,
            false,
            Duration::from_millis(50),
        );
        assert!(log.has_open(RetryCause::InvalidToolArgs));

        let receipt = log
            .resolve(RetryCause::InvalidToolArgs, RetryOutcome::Succeeded)
            .unwrap();
        assert_eq!(receipt.cause, RetryCause::InvalidToolArgs);
        assert_eq!(receipt.attempts, 2);
        assert_eq!(receipt.waited_ms, 200);
        assert_eq!(receipt.delivered_chars, "discarded".chars().count() as u64);
        assert_eq!(
            receipt.discarded_chars,
            ("discarded reply".chars().count() - "discarded".chars().count()) as u64
        );
        assert_eq!(receipt.outcome, RetryOutcome::Succeeded);
        assert!(
            log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted)
                .is_none()
        );
        assert_eq!(log.take_all(), vec![receipt]);
        assert_eq!(log.take_all().len(), 0);
    }

    #[test]
    fn closing_open_episodes_uses_the_turn_outcome_without_rewriting() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolName,
            None,
            None,
            false,
            Duration::ZERO,
        );
        log.note_attempt(
            RetryCause::ProviderDelay,
            None,
            None,
            false,
            Duration::from_millis(1_250),
        );

        let closed = log.close_open(RetryOutcome::Aborted);
        assert_eq!(closed.len(), 2);
        assert!(
            closed
                .iter()
                .all(|receipt| receipt.outcome == RetryOutcome::Aborted)
        );
        assert_eq!(log.close_open(RetryOutcome::Exhausted).len(), 0);
        assert_eq!(log.take_all().len(), 2);
    }

    #[test]
    fn hostile_repetition_stays_bounded() {
        let mut log = RetryReceiptLog::new();
        for _ in 0..(MAX_RETRY_RECEIPTS + 5) {
            log.note_attempt(
                RetryCause::InvalidToolArgs,
                Some(&"x".repeat(64)),
                None,
                true,
                Duration::from_secs(3_600),
            );
            log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted);
        }
        let receipts = log.take_all();
        assert_eq!(receipts.len(), MAX_RETRY_RECEIPTS);
        assert!(receipts.iter().all(|receipt| receipt.attempts == 1
            && receipt.waited_ms == 3_600_000
            && receipt.discarded_chars == 64));

        for _ in 0..=u32::from(u16::MAX) {
            log.note_attempt(
                RetryCause::ProviderDelay,
                None,
                None,
                false,
                Duration::from_millis(u64::from(u32::MAX)),
            );
        }
        let receipt = log
            .resolve(RetryCause::ProviderDelay, RetryOutcome::Aborted)
            .unwrap();
        assert_eq!(receipt.attempts, MAX_RETRY_ATTEMPTS);
        assert_eq!(receipt.waited_ms, MAX_RETRY_WAIT_MS);
    }

    #[test]
    fn description_contains_counts_and_never_response_text() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolArgs,
            Some("secret response body"),
            Some("secret"),
            true,
            Duration::from_millis(40),
        );
        let receipt = log
            .resolve(RetryCause::InvalidToolArgs, RetryOutcome::Exhausted)
            .unwrap();
        let line = receipt.describe();
        assert_eq!(
            line,
            "Retry exhausted: invalid tool arguments (1 attempt, waited 0.0s, 14 chars discarded, 6 already shown)"
        );
        assert!(!line.contains("secret response body"));
        assert!(!line.contains("secret"));
    }

    #[test]
    fn receipt_serde_uses_stable_cause_and_outcome_spellings() {
        let receipt = RetryReceipt {
            cause: RetryCause::InvalidToolArgs,
            attempts: 3,
            discarded_chars: 40,
            delivered_chars: 2,
            waited_ms: 700,
            outcome: RetryOutcome::Exhausted,
            interrupt_issuer: None,
        };
        assert_eq!(
            serde_json::to_value(&receipt).unwrap(),
            serde_json::json!({
                "cause": "invalid_tool_args",
                "attempts": 3,
                "discarded_chars": 40,
                "delivered_chars": 2,
                "waited_ms": 700,
                "outcome": "exhausted",
            })
        );
        let restored: RetryReceipt = serde_json::from_value(serde_json::json!({
            "cause": "provider_delay",
            "attempts": 1,
            "outcome": "aborted",
        }))
        .unwrap();
        assert_eq!(restored.discarded_chars, 0);
        assert_eq!(restored.delivered_chars, 0);
        assert_eq!(restored.waited_ms, 0);
        assert_eq!(restored.cause, RetryCause::ProviderDelay);
        assert_eq!(restored.outcome, RetryOutcome::Aborted);
        assert_eq!(restored.interrupt_issuer, None);
    }

    #[test]
    fn saturated_char_counters_skip_further_visible_scans() {
        let mut receipt = RetryReceipt {
            cause: RetryCause::InvalidToolArgs,
            attempts: 1,
            discarded_chars: MAX_RETRY_CHARS,
            delivered_chars: MAX_RETRY_CHARS,
            waited_ms: 0,
            outcome: RetryOutcome::Exhausted,
            interrupt_issuer: None,
        };
        let oversized = "x".repeat(64);
        assert!(!note_discarded_chars(
            &mut receipt,
            Some(&oversized),
            Some(&oversized)
        ));
        assert_eq!(receipt.discarded_chars, MAX_RETRY_CHARS);
        assert_eq!(receipt.delivered_chars, MAX_RETRY_CHARS);
    }

    #[test]
    fn dropped_receipts_are_counted_instead_of_silently_lost() {
        let mut log = RetryReceiptLog::new();
        for _ in 0..(MAX_RETRY_RECEIPTS + 5) {
            log.note_attempt(
                RetryCause::InvalidToolArgs,
                None,
                None,
                false,
                Duration::ZERO,
            );
            assert!(
                log.resolve(RetryCause::InvalidToolArgs, RetryOutcome::Succeeded)
                    .is_some()
            );
        }
        assert_eq!(log.take_all().len(), MAX_RETRY_RECEIPTS);
        assert_eq!(log.dropped_receipts(), 5);
    }

    #[test]
    fn complete_and_failed_turns_classify_from_the_same_owner() {
        let complete = json!({
            "final_response": "The task is done.",
            "completed": true
        });
        assert_eq!(
            classify_turn_outcome_value(&complete),
            ClassifiedTurnOutcome::Complete
        );

        let failed_without_text = json!({"failed": true, "completed": false});
        assert_eq!(
            classify_turn_outcome_value(&failed_without_text),
            ClassifiedTurnOutcome::Unfinished
        );

        let mut synthetic_copy = json!({
            "failed": true,
            "completed": false,
            "final_response": "The provider timed out. Send /retry.",
            "error": "The provider timed out. Send /retry.",
            "answer_kept": true
        });
        assert_eq!(
            classify_turn_outcome_value(&synthetic_copy),
            ClassifiedTurnOutcome::Unfinished
        );
        assert!(!kept_answer_text(&TurnOutcomeFacts::from_value(
            &synthetic_copy
        )));
        let _ = prepare_turn_result(&mut synthetic_copy, ClassifiedTurnOutcome::Unfinished);
        assert_eq!(synthetic_copy.get("partial"), None);

        let kept = json!({
            "failed": true,
            "completed": false,
            "final_response": "Here is the half I finished.",
            "error": "The provider timed out.",
            "answer_kept": true
        });
        assert_eq!(
            classify_turn_outcome_value(&kept),
            ClassifiedTurnOutcome::Unfinished
        );
        assert!(kept_answer_text(&TurnOutcomeFacts::from_value(&kept)));
        let mut prepared = kept.clone();
        assert_eq!(
            prepare_turn_result(&mut prepared, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(prepared["partial"], json!(true));
        assert_eq!(prepared["failed"], json!(true));
        assert_eq!(prepared["completed"], json!(false));
        assert_eq!(prepared[TURN_OUTCOME_KEY], json!("unfinished"));

        let mut whitespace = json!({
            "failed": true,
            "completed": false,
            "final_response": "   \n\t",
            "answer_kept": true
        });
        let _ = prepare_turn_result(&mut whitespace, ClassifiedTurnOutcome::Unfinished);
        assert_eq!(whitespace.get("partial"), None);
    }

    #[test]
    fn interrupted_turns_never_become_partial() {
        for (result, expected) in [
            (
                json!({
                    "interrupted": true,
                    "final_response": "",
                    "completed": false
                }),
                ClassifiedTurnOutcome::Interrupted,
            ),
            (
                json!({
                    "interrupted": true,
                    "final_response": "half an answer",
                    "answer_kept": true,
                    "failed": true
                }),
                ClassifiedTurnOutcome::Interrupted,
            ),
        ] {
            let mut result = result;
            assert_eq!(
                prepare_turn_result(&mut result, ClassifiedTurnOutcome::Unfinished),
                expected
            );
            assert_eq!(result["interrupted"], json!(true));
            assert_eq!(result["completed"], json!(false));
            assert_eq!(result.get("partial"), None);
            assert_eq!(result[TURN_OUTCOME_KEY], json!(expected.as_str()));
        }
    }

    #[test]
    fn result_preparation_stamps_the_outcome_unconditionally() {
        let mut complete = json!({"final_response": "ok"});
        assert_eq!(
            prepare_turn_result(&mut complete, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::Complete
        );
        assert_eq!(complete[TURN_OUTCOME_KEY], json!("complete"));

        let mut forced = json!({"final_response": "ok", "completed": true});
        assert_eq!(
            prepare_turn_result(&mut forced, ClassifiedTurnOutcome::Unfinished),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(forced["failed"], json!(true));
        assert_eq!(forced["completed"], json!(false));
        assert_eq!(forced[TURN_OUTCOME_KEY], json!("unfinished"));

        let mut stamped = json!({"failed": true});
        assert_eq!(
            stamp_turn_outcome(&mut stamped),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(stamped[TURN_OUTCOME_KEY], json!("unfinished"));
    }

    #[test]
    fn iteration_budget_handoff_keeps_its_summary_as_a_boundary() {
        let mut handoff = json!({
            "completed": false,
            "final_response": "Wrapped up what fits.",
            "turn_exit_reason": "max_iterations_reached(3/3)"
        });
        assert_eq!(
            classify_turn_outcome_value(&handoff),
            ClassifiedTurnOutcome::BudgetHandoff
        );
        assert_eq!(
            prepare_turn_result(&mut handoff, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::BudgetHandoff
        );
        assert_eq!(handoff.get("failed"), None);
        assert_eq!(handoff[TURN_OUTCOME_KEY], json!("budget_handoff"));
    }

    #[test]
    fn classification_is_stable_across_repeated_stamping() {
        let mut result = json!({
            "failed": true,
            "completed": false,
            "final_response": "kept answer",
            "answer_kept": true,
            "error": "provider error"
        });
        let first = stamp_turn_outcome(&mut result);
        assert_eq!(first, ClassifiedTurnOutcome::Unfinished);
        let second = stamp_turn_outcome(&mut result);
        assert_eq!(second, first);
        assert_eq!(result[TURN_OUTCOME_KEY], json!("unfinished"));
    }

    #[test]
    fn interrupt_issuer_survives_settlement_clearing_the_live_state() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(RetryCause::ProviderDelay, None, None, false, Duration::ZERO);
        let mut interrupts = InterruptState::new();
        interrupts.request(InterruptIssuer::System);
        assert_eq!(interrupts.capture(), Some(InterruptIssuer::System));

        let closed = log.close_open_attributed(RetryOutcome::Aborted, &mut interrupts);

        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0].outcome, RetryOutcome::Aborted);
        assert_eq!(closed[0].interrupt_issuer, Some(InterruptIssuer::System));
        assert_eq!(interrupts.capture(), None);
        assert_eq!(
            log.take_all()[0].interrupt_issuer,
            Some(InterruptIssuer::System)
        );
    }

    #[test]
    fn attributed_settlement_stamps_every_retained_receipt() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(
            RetryCause::InvalidToolName,
            None,
            None,
            false,
            Duration::ZERO,
        );
        log.note_attempt(RetryCause::ProviderDelay, None, None, false, Duration::ZERO);
        let mut interrupts = InterruptState::new();
        interrupts.request(InterruptIssuer::Timeout);

        let closed = log.close_open_attributed(RetryOutcome::Aborted, &mut interrupts);

        assert_eq!(closed.len(), 2);
        assert!(
            closed
                .iter()
                .all(|receipt| receipt.interrupt_issuer == Some(InterruptIssuer::Timeout))
        );
        let retained = log.take_all();
        assert_eq!(retained.len(), 2);
        assert!(
            retained
                .iter()
                .all(|receipt| receipt.interrupt_issuer == Some(InterruptIssuer::Timeout))
        );
    }

    #[test]
    fn unattributed_settlement_never_invents_an_issuer() {
        let mut log = RetryReceiptLog::new();
        log.note_attempt(RetryCause::ProviderDelay, None, None, false, Duration::ZERO);
        let closed = log.close_open(RetryOutcome::Exhausted);

        assert_eq!(closed[0].interrupt_issuer, None);
        assert_eq!(log.take_all()[0].interrupt_issuer, None);
    }

    #[test]
    fn interrupt_attribution_uses_stable_spellings_and_serde() {
        assert_eq!(InterruptIssuer::User.as_str(), "user");
        assert_eq!(InterruptIssuer::System.as_str(), "system");
        assert_eq!(InterruptIssuer::Timeout.as_str(), "timeout");
        assert_eq!(InterruptIssuer::Shutdown.as_str(), "shutdown");

        let receipt = RetryReceipt {
            cause: RetryCause::ProviderDelay,
            attempts: 1,
            discarded_chars: 0,
            delivered_chars: 0,
            waited_ms: 0,
            outcome: RetryOutcome::Aborted,
            interrupt_issuer: Some(InterruptIssuer::Timeout),
        };
        let value = serde_json::to_value(&receipt).unwrap();
        assert_eq!(value["interrupt_issuer"], json!("timeout"));
        let restored: RetryReceipt = serde_json::from_value(value).unwrap();
        assert_eq!(restored.interrupt_issuer, Some(InterruptIssuer::Timeout));
    }

    #[test]
    fn a_hermes_stop_notice_at_the_cap_is_not_a_kept_answer() {
        // #179342: a Hermes-authored stop notice must never settle as `partial` model text.
        let explained = [
            ("redirect_restart_limit_exceeded", ""),
            ("rebuilt_restart_limit_exceeded", ""),
            ("empty_response_exhausted", "(empty)"),
        ];
        for (exit_reason, unexplained) in explained {
            let mut result = json!({
                "final_response": "Hermes stopped this turn.",
                "completed": false
            });
            assert!(
                stamp_hermes_notice_reply(&mut result, Some(unexplained), Some(exit_reason)),
                "{exit_reason}"
            );
            assert_eq!(result["answer_kept"], json!(false), "{exit_reason}");
            assert_eq!(
                prepare_turn_result(&mut result, ClassifiedTurnOutcome::Complete),
                ClassifiedTurnOutcome::Unfinished,
                "{exit_reason}"
            );
            assert_eq!(result.get("partial"), None, "{exit_reason}");
            assert_eq!(result["failed"], json!(true), "{exit_reason}");
        }

        for exit_reason in ["local_processing_error(KeyError: 'x')", "guardrail_halt"] {
            // The explainer never touches a long reply, so the notice comes from the exit prefix.
            let reply = "Hermes hit an internal error while processing the reply.";
            let mut result = json!({
                "final_response": reply,
                "completed": false
            });
            assert!(
                stamp_hermes_notice_reply(&mut result, Some(reply), Some(exit_reason)),
                "{exit_reason}"
            );
            assert_eq!(
                prepare_turn_result(&mut result, ClassifiedTurnOutcome::Complete),
                ClassifiedTurnOutcome::Unfinished,
                "{exit_reason}"
            );
            assert_eq!(result.get("partial"), None, "{exit_reason}");
        }
    }

    #[test]
    fn model_text_at_the_cap_still_reads_as_kept() {
        let reply = "Here is what I found so far.";
        let mut result = json!({
            "final_response": reply,
            "completed": false
        });
        assert!(!stamp_hermes_notice_reply(
            &mut result,
            Some(reply),
            Some("rebuilt_restart_limit_exceeded")
        ));
        assert_eq!(result.get("answer_kept"), None);
        assert_eq!(
            prepare_turn_result(&mut result, ClassifiedTurnOutcome::Complete),
            ClassifiedTurnOutcome::Unfinished
        );
        assert_eq!(result["partial"], json!(true));

        // An interrupted turn is never explained, so it is never stamped here either; a blank
        // reply is never a kept answer.
        let mut interrupted = json!({
            "final_response": "",
            "completed": false,
            "interrupted": true
        });
        assert!(!stamp_hermes_notice_reply(
            &mut interrupted,
            Some(""),
            Some("guardrail_halt")
        ));
        assert_eq!(interrupted.get("answer_kept"), None);
    }

    const ALL_RESUMES: [FallbackResume; 4] = [
        FallbackResume::RestartAttempt,
        FallbackResume::OuterContinue,
        FallbackResume::CodexStallHandoff,
        FallbackResume::RerunTurn,
    ];

    #[test]
    fn every_resume_has_a_stable_wire_spelling_and_explicit_capabilities() {
        for (resume, wire, resets, carries, grace) in [
            (
                FallbackResume::RestartAttempt,
                "restart_attempt",
                true,
                false,
                false,
            ),
            (
                FallbackResume::OuterContinue,
                "outer_continue",
                false,
                true,
                false,
            ),
            (
                FallbackResume::CodexStallHandoff,
                "codex_stall_handoff",
                false,
                false,
                true,
            ),
            (FallbackResume::RerunTurn, "rerun_turn", false, false, false),
        ] {
            assert_eq!(resume.as_str(), wire);
            assert_eq!(resume.resets_retry_counters(), resets, "{wire}");
            assert_eq!(resume.carries_api_call_count(), carries, "{wire}");
            assert_eq!(resume.grants_grace_call(), grace, "{wire}");
        }
    }

    #[test]
    fn restart_transition_zeroes_both_counters_and_arms_the_restart() {
        let transition = PostFallbackTransition::restart_attempt();
        assert_eq!(transition.resume(), FallbackResume::RestartAttempt);
        assert!(transition.restart_armed());
        assert_eq!(transition.restart_counters(), Some((0, 0)));
        assert_eq!(transition.refunded_api_call_count(), None);
        assert_eq!(transition.retry_count(), Some(0));
        assert_eq!(transition.compression_attempts(), Some(0));
        assert!(!transition.grace_call());
    }

    #[test]
    fn outer_continue_carries_only_the_refunded_call_count() {
        let transition = PostFallbackTransition::outer_continue(3);
        assert_eq!(transition.resume(), FallbackResume::OuterContinue);
        assert!(!transition.restart_armed());
        assert_eq!(transition.restart_counters(), None);
        assert_eq!(transition.refunded_api_call_count(), Some(3));
        assert_eq!(transition.retry_count(), None);
        assert_eq!(transition.compression_attempts(), None);
    }

    #[test]
    fn codex_handoff_grants_at_most_one_grace_call() {
        for grace in [false, true] {
            let transition = PostFallbackTransition::codex_stall_handoff(grace);
            assert_eq!(transition.resume(), FallbackResume::CodexStallHandoff);
            assert_eq!(transition.grace_call(), grace);
            assert_eq!(transition.restart_counters(), None);
            assert_eq!(transition.refunded_api_call_count(), None);
        }
    }

    #[test]
    fn rerun_turn_resets_nothing() {
        let transition = PostFallbackTransition::rerun_turn();
        assert_eq!(transition.resume(), FallbackResume::RerunTurn);
        assert!(!transition.restart_armed());
        assert_eq!(transition.restart_counters(), None);
        assert_eq!(transition.refunded_api_call_count(), None);
        assert!(!transition.grace_call());
    }

    #[test]
    fn contract_rejects_retry_counters_on_every_resume_that_does_not_own_them() {
        for resume in [
            FallbackResume::OuterContinue,
            FallbackResume::CodexStallHandoff,
            FallbackResume::RerunTurn,
        ] {
            for (retry, attempts) in [(Some(1), None), (None, Some(1)), (Some(1), Some(1))] {
                assert_eq!(
                    PostFallbackTransition::new(resume, retry, attempts, None, false).err(),
                    Some(FallbackTransitionError::RetryCountersOutsideRestart),
                    "{resume:?}"
                );
            }
        }
    }

    #[test]
    fn contract_rejects_a_restart_without_both_counters() {
        for (retry, attempts) in [(None, None), (Some(0), None), (None, Some(0))] {
            assert_eq!(
                PostFallbackTransition::new(
                    FallbackResume::RestartAttempt,
                    retry,
                    attempts,
                    None,
                    false
                )
                .err(),
                Some(FallbackTransitionError::MissingRestartCounters)
            );
        }
    }

    #[test]
    fn contract_refuses_a_restart_with_a_non_zero_counter() {
        for (retry, attempts) in [(Some(1), Some(0)), (Some(0), Some(1)), (Some(2), Some(3))] {
            assert_eq!(
                PostFallbackTransition::new(
                    FallbackResume::RestartAttempt,
                    retry,
                    attempts,
                    None,
                    false
                )
                .err(),
                Some(FallbackTransitionError::NonZeroRestartCounters)
            );
        }
    }

    #[test]
    fn contract_carries_the_refunded_call_count_exactly_on_outer_continue() {
        assert_eq!(
            PostFallbackTransition::new(FallbackResume::OuterContinue, None, None, None, false)
                .err(),
            Some(FallbackTransitionError::MissingRefundedCallCount)
        );
        for resume in [
            FallbackResume::RestartAttempt,
            FallbackResume::CodexStallHandoff,
            FallbackResume::RerunTurn,
        ] {
            let (retry, attempts) = if resume == FallbackResume::RestartAttempt {
                (Some(0), Some(0))
            } else {
                (None, None)
            };
            assert_eq!(
                PostFallbackTransition::new(resume, retry, attempts, Some(2), false).err(),
                Some(FallbackTransitionError::ApiCallCountOutsideOuterContinue),
                "{resume:?}"
            );
        }
    }

    #[test]
    fn contract_grants_a_grace_call_only_on_the_codex_handoff() {
        for resume in [
            FallbackResume::RestartAttempt,
            FallbackResume::OuterContinue,
            FallbackResume::RerunTurn,
        ] {
            let (retry, attempts, calls) = match resume {
                FallbackResume::RestartAttempt => (Some(0), Some(0), None),
                FallbackResume::OuterContinue => (None, None, Some(1)),
                _ => (None, None, None),
            };
            assert_eq!(
                PostFallbackTransition::new(resume, retry, attempts, calls, true).err(),
                Some(FallbackTransitionError::GraceCallOutsideCodexHandoff),
                "{resume:?}"
            );
        }
        assert!(
            PostFallbackTransition::new(FallbackResume::CodexStallHandoff, None, None, None, true)
                .is_ok()
        );
    }

    #[test]
    fn every_resume_constructor_round_trips_through_the_validator() {
        for resume in ALL_RESUMES {
            let built = match resume {
                FallbackResume::RestartAttempt => PostFallbackTransition::restart_attempt(),
                FallbackResume::OuterContinue => PostFallbackTransition::outer_continue(1),
                FallbackResume::CodexStallHandoff => {
                    PostFallbackTransition::codex_stall_handoff(true)
                }
                FallbackResume::RerunTurn => PostFallbackTransition::rerun_turn(),
            };
            assert_eq!(built.resume(), resume);
            assert_eq!(
                PostFallbackTransition::new(
                    built.resume(),
                    built.retry_count(),
                    built.compression_attempts(),
                    built.refunded_api_call_count(),
                    built.grace_call(),
                ),
                Ok(built)
            );
        }
    }

    #[test]
    fn a_transition_round_trips_through_its_stable_wire_spelling() {
        let transition = PostFallbackTransition::outer_continue(5);
        let value = serde_json::to_value(transition).unwrap();
        assert_eq!(value["resume"], json!("outer_continue"));
        assert_eq!(value["api_call_count"], json!(5));
        assert_eq!(value.get("retry_count"), None);
        let restored: PostFallbackTransition = serde_json::from_value(value).unwrap();
        assert_eq!(restored, transition);

        let restart = serde_json::to_value(PostFallbackTransition::restart_attempt()).unwrap();
        assert_eq!(restart["resume"], json!("restart_attempt"));
        assert_eq!(restart["retry_count"], json!(0));
        assert_eq!(restart["compression_attempts"], json!(0));
        assert_eq!(restart["grace_call"], json!(false));
    }

    #[test]
    fn no_fallback_switch_never_reads_or_validates_the_transition_inputs() {
        for resume in ALL_RESUMES {
            assert_eq!(
                activate_fallback_transition(false, resume, None, None, true),
                Ok(None),
                "{resume:?}"
            );
        }
    }

    #[test]
    fn a_fallback_switch_returns_the_validated_transition() {
        assert_eq!(
            activate_fallback_transition(
                true,
                FallbackResume::RestartAttempt,
                Some((0, 0)),
                None,
                false
            ),
            Ok(Some(PostFallbackTransition::restart_attempt()))
        );
        assert_eq!(
            activate_fallback_transition(true, FallbackResume::OuterContinue, None, Some(9), false),
            Ok(Some(PostFallbackTransition::outer_continue(9)))
        );
        assert_eq!(
            activate_fallback_transition(true, FallbackResume::CodexStallHandoff, None, None, true),
            Ok(Some(PostFallbackTransition::codex_stall_handoff(true)))
        );
        assert_eq!(
            activate_fallback_transition(true, FallbackResume::RestartAttempt, None, None, false),
            Err(FallbackTransitionError::MissingRestartCounters)
        );
        assert_eq!(
            activate_fallback_transition(
                true,
                FallbackResume::RestartAttempt,
                Some((1, 0)),
                None,
                false
            ),
            Err(FallbackTransitionError::NonZeroRestartCounters)
        );
    }
    #[test]
    fn stalled_tool_notice_names_three_tools_and_counts_the_rest() {
        assert_eq!(
            stalled_tool_notice(&["terminal", "read_file", "browser"]),
            "\u{26a0} Stream stalled mid tool-call (terminal, read_file, browser); the action \
             was not executed. Ask me to retry if you want to continue."
        );
        assert_eq!(
            stalled_tool_notice(&["a", "b", "c", "d", "e"]),
            "\u{26a0} Stream stalled mid tool-call (a, b, c, +2 more); the action was not \
             executed. Ask me to retry if you want to continue."
        );
        assert_eq!(
            stalled_tool_notice(&["only"]),
            "\u{26a0} Stream stalled mid tool-call (only); the action was not executed. Ask me \
             to retry if you want to continue."
        );
        let none: [&str; 0] = [];
        assert!(stalled_tool_notice(&none).contains("mid tool-call ();"));
    }

    #[test]
    fn stream_notices_are_removed_where_only_the_model_may_speak() {
        let stalled = stalled_tool_notice(&["terminal"]);
        let text = format!(
            "before\n\n{STREAM_RECONNECTING_NOTICE}\n\nmiddle\n\n{stalled}\n\nafter\n\n{CODEX_RECONNECTING_NOTICE}"
        );
        assert_eq!(without_stream_notices(&text), "before\n\nmiddle\n\nafter");
        let plain = "a reply with no notice";
        assert_eq!(without_stream_notices(plain), plain);
        assert!(STREAM_NOTICES_RE.is_some());
        assert_eq!(
            without_stream_notices(&format!("x{STREAM_RECONNECTING_NOTICE}")),
            "x"
        );
    }
}
