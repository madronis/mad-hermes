//! One session's compaction state and the single surface every compaction caller goes through.
//!
//! `CompactionSession` owns the per-session latches (`GuardSnapshot`), the parsed
//! `CompactionPolicy`, and the last known prompt size. Turns ask `before_request`, provider
//! overflow errors go to `on_overflow`, `/compress` asks `manual_check`, and every admitted pass
//! runs through `run`, which drives any `CompactionEngineAdapter` and folds the outcome back into
//! the latches. `reset` returns the session to a clean slate at a session boundary.
//!
//! `rebase` adopts a host-resolved route policy as the baseline restored by `reset` without
//! clearing latches or counters. Reapplying the current baseline is a no-op, preserving any
//! provider-stated window clamp until the host adopts a different policy. The host restores durable
//! latch state into `GuardSnapshot` and adopts the mutations carried by each `GuardDecision` back
//! into that state.
//!
//! The module is pure apart from the engine call: clocks are passed in, nothing is persisted.

#![forbid(unsafe_code)]

use std::fmt;

use hermes_core::Message;
use serde::{Deserialize, Serialize};

use crate::compaction::guard::{
    GuardDecision, GuardSnapshot, Trigger, TriggerClass, evaluate_local, trigger_class,
};
use crate::compaction::policy::{CompactionPolicy, compute_tail_budget, stated_window};
use crate::compaction::route_plan::{
    RouteCompactionFacts, RouteCompactionPlan, confirmed_window_budget,
    resolve_route_compaction_plan,
};

/// Cooldown armed on a failed summary after a fallback or aborted pass.
pub const SUMMARY_FAILURE_COOLDOWN_SECONDS: f64 = 600.0;

/// Cooldown armed when a split candidate cannot be measured safely.
pub const SPLIT_FAILURE_COOLDOWN_SECONDS: f64 = 60.0;

/// Aborted-attempt telemetry reason for a candidate that cannot be measured.
pub const SESSION_SPLIT_FAILED: &str = "session_split_failed";

/// Minimum transcript rows before a manual pass is admitted.
pub const MANUAL_MIN_MESSAGES: usize = 4;

/// What one `CompactionSession::run` pass did to the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionOutcome {
    /// The engine shrank the rows with a real summary.
    Compacted,
    /// The rows shrank, but behind a static fallback because the summary failed.
    Fallback,
    /// The engine refused or raised; rows are unchanged.
    Aborted,
    /// The engine returned more tokens than it received; rows are unchanged.
    Grew,
    /// The engine returned the same token count; nothing was reclaimed.
    Nothing,
}

impl CompactionOutcome {
    /// Stable lowercase outcome name.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Compacted => "compacted",
            Self::Fallback => "fallback",
            Self::Aborted => "aborted",
            Self::Grew => "grew",
            Self::Nothing => "nothing",
        }
    }
}

impl fmt::Display for CompactionOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Result of one `CompactionSession::run` pass.
///
/// `messages` is what the caller should keep: the engine rows for `Compacted` and `Fallback`, and
/// the untouched input for every other outcome. Equality and `Debug` omit `messages` so debug
/// logging never leaks transcript content and reports differing only in rows compare equal.
#[derive(Clone)]
pub struct CompactionReport {
    /// Outcome classification.
    pub outcome: CompactionOutcome,
    /// Token estimate before the pass.
    pub before_tokens: usize,
    /// Token estimate after the pass.
    pub after_tokens: usize,
    /// Row count before the pass.
    pub before_rows: usize,
    /// Row count after the pass.
    pub after_rows: usize,
    /// Engine or candidate-estimation error text when the attempt failed.
    pub error: Option<String>,
    /// Machine-readable reason emitted for an aborted attempt.
    pub telemetry_reason: Option<String>,
    /// Rows the caller should keep.
    pub messages: Vec<Message>,
}

impl std::fmt::Debug for CompactionReport {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CompactionReport")
            .field("outcome", &self.outcome)
            .field("before_tokens", &self.before_tokens)
            .field("after_tokens", &self.after_tokens)
            .field("before_rows", &self.before_rows)
            .field("after_rows", &self.after_rows)
            .field("error", &self.error)
            .field("telemetry_reason", &self.telemetry_reason)
            .finish_non_exhaustive()
    }
}

impl PartialEq for CompactionReport {
    fn eq(&self, other: &Self) -> bool {
        self.outcome == other.outcome
            && self.before_tokens == other.before_tokens
            && self.after_tokens == other.after_tokens
            && self.before_rows == other.before_rows
            && self.after_rows == other.after_rows
            && self.error == other.error
            && self.telemetry_reason == other.telemetry_reason
    }
}

impl Eq for CompactionReport {}

impl CompactionReport {
    /// Whether the pass changed the transcript with a real or fallback summary.
    #[must_use]
    pub fn changed(&self) -> bool {
        matches!(
            self.outcome,
            CompactionOutcome::Compacted | CompactionOutcome::Fallback
        )
    }
}

/// What an engine handed back: its rows, and whether it fell back or refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineResult {
    /// Rows produced by the engine.
    pub messages: Vec<Message>,
    /// Whether a static fallback replaced a failed summary.
    pub fallback_used: bool,
    /// Whether the engine refused to compact.
    pub aborted: bool,
}

/// Uniform engine surface driven by `CompactionSession::run`.
pub trait CompactionEngineAdapter {
    /// Estimate token usage for `messages`.
    #[must_use]
    fn count_tokens(&self, messages: &[Message]) -> usize;

    /// Estimate token usage for a candidate that may contain an unreadable row.
    ///
    /// Existing engines keep their infallible estimator by default. Engines
    /// backed by extensible row formats can override this to refuse malformed
    /// content instead of failing the turn that requested compaction.
    ///
    /// # Errors
    ///
    /// Returns why the candidate cannot be measured.
    fn try_count_tokens(&self, messages: &[Message]) -> Result<usize, String> {
        Ok(self.count_tokens(messages))
    }

    /// Compact `messages`, reporting fallback or refusal in the result.
    ///
    /// # Errors
    ///
    /// Returns the engine error text when the engine raised; the session keeps the original rows
    /// and records the text on the report.
    fn compact(
        &mut self,
        messages: Vec<Message>,
        current_tokens: usize,
        focus: Option<&str>,
        force: bool,
        bypass_cooldown: bool,
    ) -> Result<EngineResult, String>;
}

const ALLOW_DECISION: GuardDecision = GuardDecision {
    allow: true,
    reason: None,
    remaining_seconds: 0.0,
    probe_released: false,
    new_recovery_deadline: None,
    new_ineffective_count: None,
};

fn blocked_decision(reason: &str) -> GuardDecision {
    GuardDecision {
        allow: false,
        reason: Some(reason.to_owned()),
        remaining_seconds: 0.0,
        probe_released: false,
        new_recovery_deadline: None,
        new_ineffective_count: None,
    }
}

fn clamp_policy(policy: &CompactionPolicy, stated: usize) -> CompactionPolicy {
    if stated >= policy.context_length {
        return policy.clone();
    }
    let budget = confirmed_window_budget(policy, stated);
    CompactionPolicy {
        context_length: stated,
        input_window: budget.input_window,
        threshold: budget.threshold,
        tail_budget: compute_tail_budget(stated, budget.threshold),
        ..policy.clone()
    }
}

struct FinishInput {
    outcome: CompactionOutcome,
    kept: Vec<Message>,
    before_tokens: usize,
    after_tokens: usize,
    before_rows: usize,
    error: Option<String>,
    telemetry_reason: Option<String>,
}

/// Compaction state for one session; every trigger goes through these entry points.
#[derive(Debug, Clone)]
pub struct CompactionSession {
    initial_policy: CompactionPolicy,
    /// Active policy; a provider-stated overflow window may narrow it.
    pub policy: CompactionPolicy,
    /// Compatibility flag: compaction always rewrites this transcript in place.
    pub in_place: bool,
    /// Current automatic-compaction latch snapshot.
    pub guard_snapshot: GuardSnapshot,
    /// Last prompt size reported by a request or a compaction pass.
    pub last_prompt_tokens: usize,
    /// Number of passes that changed the transcript.
    pub compaction_count: usize,
}

impl CompactionSession {
    /// Construct a clean session for `policy`, rewriting the transcript in place.
    #[must_use]
    pub fn new(policy: CompactionPolicy) -> Self {
        Self {
            initial_policy: policy.clone(),
            policy,
            in_place: true,
            guard_snapshot: GuardSnapshot::default(),
            last_prompt_tokens: 0,
            compaction_count: 0,
        }
    }

    /// Construct a clean session, ignoring the retired child-rotation choice.
    #[must_use]
    #[deprecated(
        since = "0.1.0",
        note = "compaction always runs in place; use CompactionSession::new"
    )]
    pub fn with_in_place(policy: CompactionPolicy, in_place: bool) -> Self {
        if !in_place {
            let _ = hermes_core::warn_deprecated_in_place_once();
        }
        Self::new(policy)
    }

    /// Policy this session started with, restored by `reset`.
    #[must_use]
    pub fn initial_policy(&self) -> &CompactionPolicy {
        &self.initial_policy
    }

    /// Active policy, including any provider-stated window clamp.
    #[must_use]
    pub fn policy(&self) -> &CompactionPolicy {
        &self.policy
    }

    /// Resolve this session's active policy into one route compaction plan.
    #[must_use]
    pub fn route_plan(&self, facts: &RouteCompactionFacts) -> RouteCompactionPlan {
        resolve_route_compaction_plan(&self.policy, facts)
    }

    /// Adopt the resolved trigger only when this policy's trigger exceeds its window.
    pub fn adopt_over_window_plan_trigger(&mut self, facts: &RouteCompactionFacts) {
        let plan = self.route_plan(facts);
        self.policy = plan.adopt_over_window_policy(&self.policy);
    }

    /// Whether the host rewrites this transcript in place.
    #[must_use]
    pub const fn in_place(&self) -> bool {
        self.in_place
    }

    /// Current latch snapshot.
    #[must_use]
    pub const fn guard_snapshot(&self) -> GuardSnapshot {
        self.guard_snapshot
    }

    /// Last prompt size reported by a request or compaction pass.
    #[must_use]
    pub const fn last_prompt_tokens(&self) -> usize {
        self.last_prompt_tokens
    }

    /// Number of passes that changed the transcript.
    #[must_use]
    pub const fn compaction_count(&self) -> usize {
        self.compaction_count
    }

    /// Evaluate the latches for `trigger` without checking the policy threshold.
    ///
    /// Overflow skips the elective cooldown and rapid-refill pause, while the circuit breaker and
    /// structural backoff still apply. Probation and recovery mutations are applied to the owned
    /// snapshot before returning.
    #[must_use]
    pub fn evaluate_guard(
        &mut self,
        trigger: Trigger,
        now_monotonic: f64,
        now_wall: f64,
    ) -> GuardDecision {
        let decision = evaluate_local(
            &self.guard_snapshot,
            now_monotonic,
            now_wall,
            trigger_class(trigger.as_str()) == TriggerClass::Overflow,
        );
        if let Some(deadline) = decision.new_recovery_deadline {
            self.guard_snapshot.anti_thrash_recovery_deadline = deadline;
        }
        if let Some(count) = decision.new_ineffective_count {
            self.guard_snapshot.ineffective_count = count;
        }
        decision
    }

    /// Should this request be compacted first? Elective: every latch applies.
    #[must_use]
    pub fn before_request(
        &mut self,
        request_tokens: usize,
        now_monotonic: f64,
        now_wall: f64,
    ) -> GuardDecision {
        self.before_request_with_trigger(request_tokens, Trigger::PreApi, now_monotonic, now_wall)
    }

    /// Check the policy threshold, then evaluate the latches for `trigger`.
    ///
    /// An overflow recheck bypasses the elective cooldown, never the circuit breaker or structural
    /// backoff. Every other trigger retains the ordinary automatic-admission behavior.
    #[must_use]
    pub fn before_request_with_trigger(
        &mut self,
        request_tokens: usize,
        trigger: Trigger,
        now_monotonic: f64,
        now_wall: f64,
    ) -> GuardDecision {
        self.last_prompt_tokens = request_tokens;
        if !self.policy.enabled {
            return blocked_decision("disabled");
        }
        if !self
            .route_plan(&RouteCompactionFacts::default())
            .should_fire(request_tokens)
        {
            return blocked_decision("below_threshold");
        }
        self.evaluate_guard(trigger, now_monotonic, now_wall)
    }

    /// The provider rejected `request_tokens` as too long. Learn any window it states (never
    /// larger than the one we had), then admit recovery past the elective cooldown.
    #[must_use]
    pub fn on_overflow(
        &mut self,
        error_message: &str,
        request_tokens: usize,
        now_monotonic: f64,
        now_wall: f64,
    ) -> (CompactionPolicy, GuardDecision) {
        self.last_prompt_tokens = request_tokens;
        if let Some(stated) = stated_window(error_message) {
            self.policy = clamp_policy(&self.policy, stated);
        }
        if !self.policy.enabled {
            return (self.policy.clone(), blocked_decision("disabled"));
        }
        let decision = self.evaluate_guard(Trigger::Overflow, now_monotonic, now_wall);
        (self.policy.clone(), decision)
    }

    /// `/compress`: the explicit ask clears every automatic latch and is refused only when there
    /// is too little conversation to summarize.
    #[must_use]
    pub fn manual_check(&mut self, message_count: usize) -> GuardDecision {
        self.manual_check_with_min(message_count, MANUAL_MIN_MESSAGES)
    }

    /// `/compress` with an explicit minimum row count instead of `MANUAL_MIN_MESSAGES`.
    #[must_use]
    pub fn manual_check_with_min(
        &mut self,
        message_count: usize,
        min_messages: usize,
    ) -> GuardDecision {
        let anti_thrash_recovery_seconds = self.guard_snapshot.anti_thrash_recovery_seconds;
        self.guard_snapshot = GuardSnapshot {
            anti_thrash_recovery_seconds,
            ..GuardSnapshot::default()
        };
        if message_count < min_messages {
            blocked_decision("too_few_messages")
        } else {
            ALLOW_DECISION
        }
    }

    /// Run one admitted pass through `engine` and fold its outcome into the latches.
    ///
    /// A real summary clears every latch; a fallback or engine abort arms the summary cooldown,
    /// while an unmeasurable split candidate arms the shorter split-failure cooldown. A pass that
    /// grew the rows or reclaimed nothing counts one ineffective strike. The monotonic clock drives
    /// this pass; the wall clock is accepted for the uniform clock pair and ignored.
    #[must_use]
    pub fn run(
        &mut self,
        messages: &[Message],
        trigger: Trigger,
        engine: &mut dyn CompactionEngineAdapter,
        now_monotonic: f64,
        _now_wall: f64,
        focus: Option<&str>,
    ) -> CompactionReport {
        let rows = messages.to_vec();
        let before_rows = rows.len();
        let before_tokens = engine.count_tokens(&rows);
        let prune_rearm_tokens = self.last_prompt_tokens;
        let tclass = trigger_class(trigger.as_str());
        let mut result = match engine.compact(
            rows.clone(),
            before_tokens,
            focus,
            tclass == TriggerClass::Manual,
            tclass == TriggerClass::Overflow,
        ) {
            Ok(result) => result,
            Err(error) => {
                return self.finish(
                    FinishInput {
                        outcome: CompactionOutcome::Aborted,
                        kept: rows,
                        before_tokens,
                        after_tokens: before_tokens,
                        before_rows,
                        error: Some(error),
                        telemetry_reason: None,
                    },
                    now_monotonic,
                );
            }
        };
        if !result.aborted {
            let reanchor =
                crate::compaction::mid_turn_replay::ensure_compressed_keeps_last_assistant_reply(
                    &rows,
                    &mut result.messages,
                    before_tokens,
                    |candidate| engine.try_count_tokens(candidate),
                );
            if let Err(error) = reanchor {
                return self.refuse_unmeasurable_candidate(
                    rows,
                    before_tokens,
                    before_rows,
                    &error,
                    prune_rearm_tokens,
                    now_monotonic,
                );
            }
        }
        let measured_after_tokens = if result.aborted {
            engine.count_tokens(&result.messages)
        } else {
            match engine.try_count_tokens(&result.messages) {
                Ok(tokens) => tokens,
                Err(error) => {
                    return self.refuse_unmeasurable_candidate(
                        rows,
                        before_tokens,
                        before_rows,
                        &error,
                        prune_rearm_tokens,
                        now_monotonic,
                    );
                }
            }
        };
        let outcome = if result.aborted {
            CompactionOutcome::Aborted
        } else if measured_after_tokens > before_tokens {
            CompactionOutcome::Grew
        } else if measured_after_tokens == before_tokens {
            CompactionOutcome::Nothing
        } else if result.fallback_used {
            CompactionOutcome::Fallback
        } else {
            CompactionOutcome::Compacted
        };
        let changed = matches!(
            outcome,
            CompactionOutcome::Compacted | CompactionOutcome::Fallback
        );
        let (kept, reported_after_tokens) = if changed {
            (result.messages, measured_after_tokens)
        } else {
            (rows, before_tokens)
        };
        self.finish(
            FinishInput {
                outcome,
                kept,
                before_tokens,
                after_tokens: reported_after_tokens,
                before_rows,
                error: None,
                telemetry_reason: None,
            },
            now_monotonic,
        )
    }

    fn refuse_unmeasurable_candidate(
        &mut self,
        rows: Vec<Message>,
        before_tokens: usize,
        before_rows: usize,
        error: &str,
        prune_rearm_tokens: usize,
        now_monotonic: f64,
    ) -> CompactionReport {
        self.last_prompt_tokens = prune_rearm_tokens;
        tracing::warn!(
            attempt = "aborted",
            reason = SESSION_SPLIT_FAILED,
            "compression candidate not measurable; original transcript retained"
        );
        self.finish(
            FinishInput {
                outcome: CompactionOutcome::Aborted,
                kept: rows,
                before_tokens,
                after_tokens: before_tokens,
                before_rows,
                error: Some(format!("{SESSION_SPLIT_FAILED}: {error}")),
                telemetry_reason: Some(SESSION_SPLIT_FAILED.to_owned()),
            },
            now_monotonic,
        )
    }

    fn finish(&mut self, input: FinishInput, now_monotonic: f64) -> CompactionReport {
        let FinishInput {
            outcome,
            kept,
            before_tokens,
            after_tokens,
            before_rows,
            error,
            telemetry_reason,
        } = input;
        match outcome {
            CompactionOutcome::Compacted => {
                let anti_thrash_recovery_seconds = self.guard_snapshot.anti_thrash_recovery_seconds;
                self.guard_snapshot = GuardSnapshot {
                    anti_thrash_recovery_seconds,
                    ..GuardSnapshot::default()
                };
            }
            CompactionOutcome::Fallback => {
                let anti_thrash_recovery_seconds = self.guard_snapshot.anti_thrash_recovery_seconds;
                self.guard_snapshot = GuardSnapshot {
                    summary_failure_cooldown_until: now_monotonic
                        + SUMMARY_FAILURE_COOLDOWN_SECONDS,
                    anti_thrash_recovery_seconds,
                    ..GuardSnapshot::default()
                };
            }
            CompactionOutcome::Aborted => {
                let cooldown_seconds = if telemetry_reason.as_deref() == Some(SESSION_SPLIT_FAILED)
                {
                    SPLIT_FAILURE_COOLDOWN_SECONDS
                } else {
                    SUMMARY_FAILURE_COOLDOWN_SECONDS
                };
                self.record_compression_failure_cooldown(now_monotonic, cooldown_seconds);
            }
            CompactionOutcome::Grew | CompactionOutcome::Nothing => {
                self.guard_snapshot.ineffective_count =
                    self.guard_snapshot.ineffective_count.saturating_add(1);
            }
        }
        if matches!(
            outcome,
            CompactionOutcome::Compacted | CompactionOutcome::Fallback
        ) {
            self.compaction_count = self.compaction_count.saturating_add(1);
            self.last_prompt_tokens = after_tokens;
        }
        let after_rows = kept.len();
        CompactionReport {
            outcome,
            before_tokens,
            after_tokens,
            before_rows,
            after_rows,
            error,
            telemetry_reason,
            messages: kept,
        }
    }

    fn record_compression_failure_cooldown(&mut self, now_monotonic: f64, cooldown_seconds: f64) {
        let new_deadline = now_monotonic + cooldown_seconds;
        let existing = (self.guard_snapshot.summary_failure_cooldown_until > now_monotonic)
            .then_some(self.guard_snapshot.summary_failure_cooldown_until);
        self.guard_snapshot.summary_failure_cooldown_until =
            existing.map_or(new_deadline, |current| current.max(new_deadline));
    }

    /// Adopt a host-resolved policy as the baseline restored by `reset`.
    ///
    /// This is a no-op when `policy` is already the baseline, so an unadopted provider-stated
    /// window clamp survives. Latches and counters are never changed by a rebase.
    pub fn rebase(&mut self, policy: CompactionPolicy) {
        if policy == self.initial_policy {
            return;
        }
        self.initial_policy = policy.clone();
        self.policy = policy;
    }

    /// Forget everything this session learned: latches, counters, and any stated window.
    pub fn reset(&mut self) {
        self.policy = self.initial_policy.clone();
        self.in_place = true;
        self.guard_snapshot = GuardSnapshot::default();
        self.last_prompt_tokens = 0;
        self.compaction_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use serde_json::json;

    use super::{
        CompactionEngineAdapter, CompactionOutcome, CompactionPolicy, CompactionReport,
        CompactionSession, EngineResult, MANUAL_MIN_MESSAGES, SESSION_SPLIT_FAILED,
        SPLIT_FAILURE_COOLDOWN_SECONDS, SUMMARY_FAILURE_COOLDOWN_SECONDS,
    };
    use crate::compaction::guard::{
        GuardDecision, GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, Trigger, is_tripped,
    };
    use hermes_core::Message;

    const WINDOWS: [usize; 6] = [8_000, 64_000, 200_000, 512_000, 1_000_000, 2_000_000];
    const TIMES: [f64; 3] = [0.0, 123.5, 1_000_000.0];
    const TRIGGERS: [Trigger; 5] = [
        Trigger::PreApi,
        Trigger::Overflow,
        Trigger::Manual,
        Trigger::PostTool,
        Trigger::Idle,
    ];

    fn test_policy(window: usize, enabled: bool) -> CompactionPolicy {
        let config = json!({"compression": {"enabled": enabled}});
        CompactionPolicy::from_config(Some(&config), Some(window), None, None)
    }

    fn message_chars(messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|message| message.content.chars().count())
            .sum()
    }

    fn rows(count: usize) -> Vec<Message> {
        (0..count)
            .map(|index| {
                let content = format!("row {index} {}", "x".repeat(40));
                if index % 2 == 0 {
                    Message::user(content)
                } else {
                    Message::assistant(content, None, Vec::new())
                }
            })
            .collect()
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Mode {
        Compacted,
        Fallback,
        Aborted,
        Grew,
        Nothing,
        Raises,
    }

    const MODES: [Mode; 6] = [
        Mode::Compacted,
        Mode::Fallback,
        Mode::Aborted,
        Mode::Grew,
        Mode::Nothing,
        Mode::Raises,
    ];

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedCall {
        force: bool,
        bypass_cooldown: bool,
        focus: Option<String>,
        current_tokens: usize,
    }

    struct ScriptedEngine {
        mode: Mode,
        calls: RefCell<Vec<RecordedCall>>,
    }

    impl ScriptedEngine {
        fn new(mode: Mode) -> Self {
            Self {
                mode,
                calls: RefCell::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<RecordedCall> {
            self.calls.borrow().clone()
        }
    }

    impl CompactionEngineAdapter for ScriptedEngine {
        fn count_tokens(&self, messages: &[Message]) -> usize {
            message_chars(messages)
        }

        fn compact(
            &mut self,
            messages: Vec<Message>,
            current_tokens: usize,
            focus: Option<&str>,
            force: bool,
            bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            self.calls.borrow_mut().push(RecordedCall {
                force,
                bypass_cooldown,
                focus: focus.map(str::to_owned),
                current_tokens,
            });
            let summary = Message::user("summary");
            let last = messages.last().cloned();
            match self.mode {
                Mode::Compacted => {
                    let mut out = vec![summary];
                    out.extend(last);
                    Ok(EngineResult {
                        messages: out,
                        fallback_used: false,
                        aborted: false,
                    })
                }
                Mode::Fallback => {
                    let mut out = vec![summary];
                    out.extend(last);
                    Ok(EngineResult {
                        messages: out,
                        fallback_used: true,
                        aborted: false,
                    })
                }
                Mode::Aborted => Ok(EngineResult {
                    messages,
                    fallback_used: false,
                    aborted: true,
                }),
                Mode::Grew => {
                    let mut out = messages;
                    out.push(Message::user("y".repeat(500)));
                    Ok(EngineResult {
                        messages: out,
                        fallback_used: false,
                        aborted: false,
                    })
                }
                Mode::Nothing => Ok(EngineResult {
                    messages,
                    fallback_used: false,
                    aborted: false,
                }),
                Mode::Raises => Err("RuntimeError: engine failure".to_owned()),
            }
        }
    }

    struct TailEngineAdapter;

    impl CompactionEngineAdapter for TailEngineAdapter {
        fn count_tokens(&self, messages: &[Message]) -> usize {
            message_chars(messages)
        }

        fn compact(
            &mut self,
            messages: Vec<Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            let start = messages.len().saturating_sub(2);
            Ok(EngineResult {
                messages: messages[start..].to_vec(),
                fallback_used: false,
                aborted: false,
            })
        }
    }

    struct MutatingAbortEngine;

    impl CompactionEngineAdapter for MutatingAbortEngine {
        fn count_tokens(&self, messages: &[Message]) -> usize {
            message_chars(messages)
        }

        fn compact(
            &mut self,
            mut messages: Vec<Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            messages.push(Message::user("mutated"));
            Ok(EngineResult {
                messages,
                fallback_used: false,
                aborted: true,
            })
        }
    }

    struct UnmeasurableCandidateEngine {
        fold_reply: bool,
    }

    impl UnmeasurableCandidateEngine {
        fn candidate(&self, original: &[Message]) -> Vec<Message> {
            let mut candidate = vec![Message::user("unmeasurable candidate row")];
            if !self.fold_reply {
                candidate.extend(original.last().cloned());
            }
            candidate
        }
    }

    impl CompactionEngineAdapter for UnmeasurableCandidateEngine {
        fn count_tokens(&self, messages: &[Message]) -> usize {
            message_chars(messages)
        }

        fn try_count_tokens(&self, messages: &[Message]) -> Result<usize, String> {
            if messages
                .iter()
                .any(|message| message.content == "unmeasurable candidate row")
            {
                Err("malformed candidate content".to_owned())
            } else {
                Ok(message_chars(messages))
            }
        }

        fn compact(
            &mut self,
            messages: Vec<Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            Ok(EngineResult {
                messages: self.candidate(&messages),
                fallback_used: false,
                aborted: false,
            })
        }
    }

    struct FoldedReplyEngine {
        summary: &'static str,
    }

    impl CompactionEngineAdapter for FoldedReplyEngine {
        fn count_tokens(&self, messages: &[Message]) -> usize {
            message_chars(messages)
        }

        fn compact(
            &mut self,
            _messages: Vec<Message>,
            _current_tokens: usize,
            _focus: Option<&str>,
            _force: bool,
            _bypass_cooldown: bool,
        ) -> Result<EngineResult, String> {
            Ok(EngineResult {
                messages: vec![Message::user(self.summary)],
                fallback_used: false,
                aborted: false,
            })
        }
    }

    #[test]
    fn before_request_admits_exactly_at_or_above_threshold_on_clean_state() {
        for window in WINDOWS {
            let base = test_policy(window, true);
            let threshold = base.threshold;
            let token_cases = [
                0,
                1,
                threshold.saturating_sub(1),
                threshold,
                threshold.saturating_add(1),
                3_000_000,
            ];
            for tokens in token_cases {
                for now in TIMES {
                    let mut session = CompactionSession::new(base.clone());
                    let decision = session.before_request(tokens, now, now);
                    assert_eq!(decision.allow, tokens >= session.policy.threshold);
                    assert_eq!(decision.allow, decision.reason.is_none());
                    assert_eq!(session.last_prompt_tokens, tokens);
                }
            }
        }
    }

    #[test]
    fn disabled_policy_refuses_every_automatic_trigger() {
        for window in WINDOWS {
            for tokens in [0, 1, 32_768, 3_000_000] {
                for now in TIMES {
                    let mut session = CompactionSession::new(test_policy(window, false));
                    assert_eq!(
                        session.before_request(tokens, now, now).reason.as_deref(),
                        Some("disabled")
                    );
                    let (_, decision) = session.on_overflow(
                        "maximum context length is 32768 tokens",
                        tokens,
                        now,
                        now,
                    );
                    assert_eq!(decision.reason.as_deref(), Some("disabled"));
                    let manual = session.manual_check(10);
                    assert!(manual.allow);
                }
            }
        }
    }

    #[test]
    fn on_overflow_never_raises_the_context_length() {
        let stated_cases = [1_024, 8_000, 32_768, 200_000, 1_000_000, 10_000_000];
        for window in WINDOWS {
            for stated in stated_cases {
                for now in TIMES {
                    let mut session = CompactionSession::new(test_policy(window, true));
                    let before = session.policy.clone();
                    let message = format!(
                        "This model's maximum context length is {stated} tokens. However, you requested more."
                    );
                    let (policy, decision) = session.on_overflow(&message, stated + 1, now, now);
                    assert_eq!(policy, session.policy);
                    assert_eq!(policy.context_length, before.context_length.min(stated));
                    assert!(policy.threshold >= 1);
                    assert!(policy.threshold <= before.threshold);
                    assert!(policy.threshold < policy.context_length || policy.context_length <= 1);
                    assert!(policy.input_window <= policy.context_length);
                    assert!(decision.allow);
                    assert_eq!(session.last_prompt_tokens, stated + 1);
                }
            }
        }
    }

    #[test]
    fn overflow_bypasses_cooldown_but_pre_api_does_not() {
        for now in TIMES {
            for remaining in [1.0, 100.0, 600.0] {
                let mut session = CompactionSession::new(test_policy(200_000, true));
                session.guard_snapshot = GuardSnapshot {
                    summary_failure_cooldown_until: now + remaining,
                    ..GuardSnapshot::default()
                };
                let pre_api = session.before_request(10_000_000, now, now);
                assert!(!pre_api.allow);
                assert!(
                    pre_api
                        .reason
                        .as_deref()
                        .is_some_and(|reason| reason.starts_with("cooldown:"))
                );
                let (_, overflow) = session.on_overflow("prompt is too long", 10_000_000, now, now);
                assert!(overflow.allow);
                assert_eq!(overflow.reason, None);
            }
        }
    }

    #[test]
    fn evaluate_guard_overflow_skips_elective_latches_but_not_the_circuit_breaker() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        session.guard_snapshot = GuardSnapshot {
            summary_failure_cooldown_until: 20.0,
            refill_tripped: true,
            ..GuardSnapshot::default()
        };
        let elective = session.evaluate_guard(Trigger::PreApi, 10.0, 100.0);
        assert!(!elective.allow);
        assert_eq!(elective.reason.as_deref(), Some("cooldown:10"));

        let overflow = session.evaluate_guard(Trigger::Overflow, 10.0, 100.0);
        assert!(overflow.allow);
        assert_eq!(overflow.reason, None);

        session.guard_snapshot.ineffective_count = INEFFECTIVE_BREAKER_STRIKES;
        let blocked = session.evaluate_guard(Trigger::Overflow, 10.0, 100.0);
        assert!(!blocked.allow);
        assert_eq!(blocked.reason.as_deref(), Some("ineffective"));
        assert_eq!(blocked.new_recovery_deadline, Some(700.0));
        assert_eq!(session.guard_snapshot.anti_thrash_recovery_deadline, 700.0);
    }

    #[test]
    fn overflow_request_recheck_enforces_threshold_and_skips_elective_cooldown() {
        let policy = test_policy(200_000, true);
        let threshold = policy.threshold;
        let mut session = CompactionSession::new(policy);
        session.guard_snapshot.summary_failure_cooldown_until = 20.0;

        let below = session.before_request_with_trigger(
            threshold.saturating_sub(1),
            Trigger::Overflow,
            10.0,
            100.0,
        );
        assert!(!below.allow);
        assert_eq!(below.reason.as_deref(), Some("below_threshold"));
        assert_eq!(session.last_prompt_tokens, threshold.saturating_sub(1));

        let elective = session.before_request_with_trigger(threshold, Trigger::PreApi, 10.0, 100.0);
        assert!(!elective.allow);
        assert_eq!(elective.reason.as_deref(), Some("cooldown:10"));

        let overflow =
            session.before_request_with_trigger(threshold, Trigger::Overflow, 10.0, 100.0);
        assert!(overflow.allow);
        assert_eq!(overflow.reason, None);
        assert_eq!(session.last_prompt_tokens, threshold);

        let mut disabled = CompactionSession::new(test_policy(200_000, false));
        let decision =
            disabled.before_request_with_trigger(usize::MAX, Trigger::Overflow, 10.0, 100.0);
        assert!(!decision.allow);
        assert_eq!(decision.reason.as_deref(), Some("disabled"));
    }

    #[test]
    fn rebase_preserves_unadopted_clamps_and_latches() {
        let initial = test_policy(200_000, true);
        let mut session = CompactionSession::new(initial.clone());
        session.guard_snapshot = GuardSnapshot {
            summary_failure_cooldown_until: 20.0,
            structural_no_op_backoff_until: 30.0,
            ineffective_count: 1,
            refill_tripped: true,
            ..GuardSnapshot::default()
        };
        session.compaction_count = 3;
        let (clamped, _) = session.on_overflow(
            "maximum context length is 100000 tokens",
            1_000_000,
            10.0,
            100.0,
        );
        assert_eq!(clamped.context_length, 100_000);
        let latched = session.guard_snapshot;

        session.rebase(initial.clone());
        assert_eq!(session.initial_policy(), &initial);
        assert_eq!(session.policy(), &clamped);
        assert_eq!(session.guard_snapshot, latched);
        assert_eq!(session.last_prompt_tokens, 1_000_000);
        assert_eq!(session.compaction_count, 3);

        let updated = test_policy(400_000, true);
        session.rebase(updated.clone());
        assert_eq!(session.initial_policy(), &updated);
        assert_eq!(session.policy(), &updated);
        assert_eq!(session.guard_snapshot, latched);
        assert_eq!(session.last_prompt_tokens, 1_000_000);
        assert_eq!(session.compaction_count, 3);

        session.reset();
        assert_eq!(session.policy(), &updated);
        assert_eq!(session.guard_snapshot, GuardSnapshot::default());
        assert_eq!(session.last_prompt_tokens, 0);
        assert_eq!(session.compaction_count, 0);
    }

    #[test]
    fn manual_clears_latches_and_refuses_only_on_too_few_messages() {
        for count in 0..=10 {
            for min_messages in 0..=8 {
                for strikes in 0..=3 {
                    for cooldown in [0.0, 50.0, 1_000_000.0] {
                        let mut session = CompactionSession::new(test_policy(200_000, true));
                        session.guard_snapshot = GuardSnapshot {
                            summary_failure_cooldown_until: cooldown,
                            structural_no_op_backoff_until: cooldown,
                            ineffective_count: strikes,
                            anti_thrash_recovery_deadline: cooldown,
                            refill_tripped: true,
                            ..GuardSnapshot::default()
                        };
                        let decision = session.manual_check_with_min(count, min_messages);
                        assert_eq!(decision.allow, count >= min_messages);
                        assert_eq!(decision.allow, decision.reason.is_none());
                        assert_eq!(session.guard_snapshot, GuardSnapshot::default());
                        assert_eq!(
                            session.manual_check(count).allow,
                            count >= MANUAL_MIN_MESSAGES
                        );
                        assert_eq!(session.guard_snapshot, GuardSnapshot::default());
                    }
                }
            }
        }
    }

    #[test]
    fn run_report_is_consistent() {
        for mode in MODES {
            for trigger in TRIGGERS {
                for count in [1, 2, 3, 8, 12] {
                    for now in [0.0, 123.5] {
                        let mut session = CompactionSession::new(test_policy(200_000, true));
                        let input = rows(count);
                        let mut engine = ScriptedEngine::new(mode);
                        let report =
                            session.run(&input, trigger, &mut engine, now, now, Some("db"));
                        let expected = match (mode, count) {
                            (Mode::Compacted | Mode::Fallback, 1) | (Mode::Grew, _) => {
                                CompactionOutcome::Grew
                            }
                            (Mode::Compacted, _) => CompactionOutcome::Compacted,
                            (Mode::Fallback, _) => CompactionOutcome::Fallback,
                            (Mode::Aborted | Mode::Raises, _) => CompactionOutcome::Aborted,
                            (Mode::Nothing, _) => CompactionOutcome::Nothing,
                        };
                        assert_eq!(report.outcome, expected, "{mode:?} {trigger:?} {count}");
                        assert_eq!(report.before_rows, count);
                        assert_eq!(report.before_tokens, message_chars(&input));
                        assert_eq!(report.after_rows, report.messages.len());
                        if report.changed() {
                            assert!(report.after_tokens < report.before_tokens);
                            assert_eq!(session.compaction_count, 1);
                            assert_eq!(session.last_prompt_tokens, report.after_tokens);
                        } else {
                            assert_eq!(report.messages, input);
                            assert_eq!(report.after_tokens, report.before_tokens);
                            assert_eq!(session.compaction_count, 0);
                        }
                        assert_eq!(report.error.is_some(), mode == Mode::Raises);
                        let calls = engine.calls();
                        assert_eq!(calls.len(), 1);
                        if let Some(call) = calls.first() {
                            assert_eq!(call.force, trigger == Trigger::Manual);
                            assert_eq!(call.bypass_cooldown, trigger == Trigger::Overflow);
                            assert_eq!(call.focus.as_deref(), Some("db"));
                            assert_eq!(call.current_tokens, message_chars(&input));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn run_outcomes_map_to_guard_updates() {
        let cases = [
            (Mode::Compacted, CompactionOutcome::Compacted),
            (Mode::Fallback, CompactionOutcome::Fallback),
            (Mode::Aborted, CompactionOutcome::Aborted),
            (Mode::Raises, CompactionOutcome::Aborted),
            (Mode::Grew, CompactionOutcome::Grew),
            (Mode::Nothing, CompactionOutcome::Nothing),
        ];
        for (mode, outcome) in cases {
            let mut session = CompactionSession::new(test_policy(200_000, true));
            session.guard_snapshot = GuardSnapshot {
                ineffective_count: 1,
                structural_no_op_backoff_until: 50.0,
                ..GuardSnapshot::default()
            };
            let input = rows(8);
            let mut engine = ScriptedEngine::new(mode);
            let report = session.run(&input, Trigger::PreApi, &mut engine, 10.0, 10.0, None);
            assert_eq!(report.outcome, outcome, "{mode:?}");
            let snapshot = session.guard_snapshot;
            match outcome {
                CompactionOutcome::Compacted => {
                    assert_eq!(snapshot, GuardSnapshot::default());
                    assert_eq!(report.error, None);
                }
                CompactionOutcome::Fallback => {
                    assert_eq!(
                        snapshot,
                        GuardSnapshot {
                            summary_failure_cooldown_until: 10.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS,
                            ..GuardSnapshot::default()
                        }
                    );
                    assert_eq!(report.error, None);
                }
                CompactionOutcome::Aborted => {
                    assert_eq!(
                        snapshot,
                        GuardSnapshot {
                            summary_failure_cooldown_until: 10.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS,
                            structural_no_op_backoff_until: 50.0,
                            ineffective_count: 1,
                            ..GuardSnapshot::default()
                        }
                    );
                    if mode == Mode::Raises {
                        assert_eq!(
                            report.error.as_deref(),
                            Some("RuntimeError: engine failure")
                        );
                    } else {
                        assert_eq!(report.error, None);
                    }
                }
                CompactionOutcome::Grew | CompactionOutcome::Nothing => {
                    assert_eq!(
                        snapshot,
                        GuardSnapshot {
                            structural_no_op_backoff_until: 50.0,
                            ineffective_count: 2,
                            ..GuardSnapshot::default()
                        }
                    );
                    assert!(is_tripped(snapshot.ineffective_count));
                    assert_eq!(report.error, None);
                }
            }
            let calls = engine.calls();
            assert_eq!(calls.len(), 1);
            if let Some(call) = calls.first() {
                assert_eq!(call.focus, None);
            }
        }
    }

    #[test]
    fn plugin_context_engine_runs_through_the_same_adapter() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let input = rows(6);
        let mut engine = TailEngineAdapter;
        let report = session.run(&input, Trigger::PreApi, &mut engine, 1.0, 1.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Compacted);
        assert_eq!(report.after_rows, 2);
        assert_eq!(session.compaction_count, 1);
        assert_eq!(session.last_prompt_tokens, report.after_tokens);
        assert_eq!(report.messages, input[4..].to_vec());
    }

    #[test]
    fn default_style_noop_engine_keeps_rows_and_counts_one_strike() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let input = rows(3);
        let mut engine = ScriptedEngine::new(Mode::Nothing);
        let report = session.run(&input, Trigger::Manual, &mut engine, 1.0, 1.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Nothing);
        assert_eq!(report.messages, input);
        assert_eq!(report.after_rows, 3);
        assert_eq!(report.after_tokens, report.before_tokens);
        assert_eq!(session.guard_snapshot.ineffective_count, 1);
        let calls = engine.calls();
        assert_eq!(calls.len(), 1);
        if let Some(call) = calls.first() {
            assert!(call.force);
        }
    }

    #[test]
    fn aborted_engine_mutations_never_replace_the_original_rows() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let input = rows(4);
        let mut engine = MutatingAbortEngine;
        let report = session.run(&input, Trigger::PreApi, &mut engine, 1.0, 1.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Aborted);
        assert_eq!(report.messages, input);
        assert_eq!(report.after_rows, 4);
        assert_eq!(report.after_tokens, report.before_tokens);
        assert_eq!(report.error, None);
        assert_eq!(
            session.guard_snapshot.summary_failure_cooldown_until,
            1.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS
        );
    }

    #[test]
    fn compaction_commits_a_folded_reply_that_fits() {
        let original = vec![
            Message::user("1234567"),
            Message::assistant("done", None, Vec::new()),
        ];
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let mut engine = FoldedReplyEngine { summary: "short" };

        let report = session.run(&original, Trigger::PreApi, &mut engine, 10.0, 100.0, None);

        assert_eq!(report.outcome, CompactionOutcome::Compacted);
        assert!(report.after_tokens < report.before_tokens);
        assert_eq!(report.messages.len(), 2);
        assert_eq!(report.messages[1].content, "done");
        assert_eq!(session.compaction_count, 1);
    }

    #[test]
    fn compaction_commits_without_an_oversized_folded_reply_or_growth() {
        let original = vec![
            Message::user("12345"),
            Message::assistant("123456", None, Vec::new()),
        ];
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let mut engine = FoldedReplyEngine {
            summary: "123456789",
        };

        let report = session.run(&original, Trigger::PreApi, &mut engine, 10.0, 100.0, None);

        assert_eq!(report.outcome, CompactionOutcome::Compacted);
        assert_ne!(report.outcome, CompactionOutcome::Grew);
        assert!(report.after_tokens < report.before_tokens);
        assert_eq!(report.messages.len(), 1);
        assert_eq!(report.messages[0].content, "123456789");
        assert_eq!(session.compaction_count, 1);
        assert_eq!(session.guard_snapshot.ineffective_count, 0);
    }

    fn assert_unmeasurable_candidate_is_refused(
        original: &[Message],
        mut engine: UnmeasurableCandidateEngine,
    ) {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        session.last_prompt_tokens = 777;
        session.compaction_count = 2;
        session.guard_snapshot = GuardSnapshot {
            structural_no_op_backoff_until: 50.0,
            ineffective_count: 2,
            ..GuardSnapshot::default()
        };

        let report = session.run(original, Trigger::PreApi, &mut engine, 10.0, 100.0, None);

        assert_eq!(report.outcome, CompactionOutcome::Aborted);
        assert_eq!(report.messages, original);
        assert_eq!(report.after_rows, original.len());
        assert_eq!(report.after_tokens, report.before_tokens);
        assert_eq!(
            report.telemetry_reason.as_deref(),
            Some(SESSION_SPLIT_FAILED)
        );
        assert_eq!(
            report.error.as_deref(),
            Some("session_split_failed: malformed candidate content")
        );
        assert_eq!(
            session.guard_snapshot.summary_failure_cooldown_until,
            10.0 + SPLIT_FAILURE_COOLDOWN_SECONDS
        );
        assert_eq!(session.guard_snapshot.structural_no_op_backoff_until, 50.0);
        assert_eq!(session.guard_snapshot.ineffective_count, 2);
        assert_eq!(session.last_prompt_tokens, 777);
        assert_eq!(session.compaction_count, 2);
    }

    #[test]
    fn unmeasurable_candidate_with_delivered_reply_is_refused_by_the_growth_guard() {
        let original = vec![
            Message::user("zqask turn 0"),
            Message::assistant("zqreply turn 1", None, Vec::new()),
        ];
        let engine = UnmeasurableCandidateEngine { fold_reply: false };
        assert_eq!(engine.candidate(&original).last(), original.last());
        assert_unmeasurable_candidate_is_refused(&original, engine);
    }

    #[test]
    fn unmeasurable_candidate_without_delivered_reply_is_refused_at_the_reanchor() {
        let original = vec![
            Message::user("zqask turn 0"),
            Message::assistant("zqreply turn 1", None, Vec::new()),
        ];
        let engine = UnmeasurableCandidateEngine { fold_reply: true };
        let mut candidate = engine.candidate(&original);
        let expected = candidate.clone();
        let reanchor =
            crate::compaction::mid_turn_replay::ensure_compressed_keeps_last_assistant_reply(
                &original,
                &mut candidate,
                engine.count_tokens(&original),
                |rows| engine.try_count_tokens(rows),
            );
        assert_eq!(reanchor, Err("malformed candidate content".to_owned()));
        assert_eq!(candidate, expected);
        assert_unmeasurable_candidate_is_refused(&original, engine);
    }

    #[test]
    fn split_failure_does_not_shorten_a_live_summary_failure_cooldown() {
        let original = vec![
            Message::user("zqask turn 0"),
            Message::assistant("zqreply turn 1", None, Vec::new()),
        ];
        let mut engine = UnmeasurableCandidateEngine { fold_reply: false };
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let live_deadline = 10.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS;
        session.guard_snapshot.summary_failure_cooldown_until = live_deadline;

        let report = session.run(&original, Trigger::PreApi, &mut engine, 10.0, 100.0, None);

        assert_eq!(report.outcome, CompactionOutcome::Aborted);
        assert!(live_deadline > 10.0 + SPLIT_FAILURE_COOLDOWN_SECONDS);
        assert_eq!(
            session.guard_snapshot.summary_failure_cooldown_until,
            live_deadline
        );
    }

    #[test]
    fn outcomes_expose_stable_names_and_serde_values() {
        let cases = [
            (CompactionOutcome::Compacted, "compacted", true),
            (CompactionOutcome::Fallback, "fallback", true),
            (CompactionOutcome::Aborted, "aborted", false),
            (CompactionOutcome::Grew, "grew", false),
            (CompactionOutcome::Nothing, "nothing", false),
        ];
        for (outcome, name, changed) in cases {
            assert_eq!(outcome.as_str(), name);
            assert_eq!(format!("{outcome}"), name);
            let report = CompactionReport {
                outcome,
                before_tokens: 10,
                after_tokens: 5,
                before_rows: 2,
                after_rows: 1,
                error: None,
                telemetry_reason: None,
                messages: Vec::new(),
            };
            assert_eq!(report.changed(), changed);
            assert_eq!(serde_json::to_value(outcome).ok(), Some(json!(name)));
            let decoded: Option<CompactionOutcome> = serde_json::from_value(json!(name)).ok();
            assert_eq!(decoded, Some(outcome));
        }
    }

    #[test]
    #[allow(deprecated)]
    fn reset_restores_the_initial_policy_and_clears_session_state() {
        let initial = test_policy(400_000, true);
        let mut session = CompactionSession::with_in_place(initial.clone(), false);
        assert!(session.in_place());
        assert_eq!(session.initial_policy(), &initial);
        assert_eq!(session.policy(), &initial);
        assert_eq!(session.guard_snapshot(), GuardSnapshot::default());
        assert_eq!(session.last_prompt_tokens(), 0);
        assert_eq!(session.compaction_count(), 0);

        let (policy, _) = session.on_overflow(
            "maximum context length is 100000 tokens",
            1_100_000,
            5.0,
            5.0,
        );
        assert_eq!(policy.context_length, 100_000);
        let input = rows(8);
        let mut engine = ScriptedEngine::new(Mode::Fallback);
        let report = session.run(&input, Trigger::PreApi, &mut engine, 10.0, 10.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Fallback);
        assert_eq!(session.compaction_count(), 1);

        session.reset();
        assert_eq!(session.policy, initial);
        assert_eq!(session.guard_snapshot, GuardSnapshot::default());
        assert_eq!(session.last_prompt_tokens, 0);
        assert_eq!(session.compaction_count, 0);
        assert!(session.in_place());
        assert!(session.in_place);
    }

    #[test]
    fn manual_and_summary_outcomes_preserve_the_recovery_window() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        session.guard_snapshot = GuardSnapshot {
            anti_thrash_recovery_seconds: 42.0,
            ineffective_count: 3,
            refill_tripped: true,
            ..GuardSnapshot::default()
        };
        let decision = session.manual_check(2);
        assert!(!decision.allow);
        assert_eq!(decision.reason.as_deref(), Some("too_few_messages"));
        assert_eq!(
            session.guard_snapshot,
            GuardSnapshot {
                anti_thrash_recovery_seconds: 42.0,
                ..GuardSnapshot::default()
            }
        );

        session.guard_snapshot = GuardSnapshot {
            anti_thrash_recovery_seconds: 42.0,
            ineffective_count: 2,
            ..GuardSnapshot::default()
        };
        let input = rows(8);
        let mut engine = ScriptedEngine::new(Mode::Compacted);
        let report = session.run(&input, Trigger::PreApi, &mut engine, 10.0, 10.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Compacted);
        assert_eq!(
            session.guard_snapshot,
            GuardSnapshot {
                anti_thrash_recovery_seconds: 42.0,
                ..GuardSnapshot::default()
            }
        );

        session.guard_snapshot = GuardSnapshot {
            anti_thrash_recovery_seconds: 42.0,
            ineffective_count: 2,
            ..GuardSnapshot::default()
        };
        let mut engine = ScriptedEngine::new(Mode::Fallback);
        let report = session.run(&input, Trigger::PreApi, &mut engine, 20.0, 20.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Fallback);
        assert_eq!(
            session.guard_snapshot,
            GuardSnapshot {
                summary_failure_cooldown_until: 20.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS,
                anti_thrash_recovery_seconds: 42.0,
                ..GuardSnapshot::default()
            }
        );
    }

    #[test]
    fn latch_lifecycle_trips_recovers_and_clears() {
        let mut session = CompactionSession::new(test_policy(200_000, true));
        let input = rows(8);
        let mut nothing = ScriptedEngine::new(Mode::Nothing);
        let first = session.run(&input, Trigger::PreApi, &mut nothing, 10.0, 10.0, None);
        assert_eq!(first.outcome, CompactionOutcome::Nothing);
        assert_eq!(session.guard_snapshot.ineffective_count, 1);
        let second = session.run(&input, Trigger::PreApi, &mut nothing, 11.0, 11.0, None);
        assert_eq!(second.outcome, CompactionOutcome::Nothing);
        assert_eq!(session.guard_snapshot.ineffective_count, 2);
        assert!(is_tripped(session.guard_snapshot.ineffective_count));

        let blocked = session.before_request(1_000_000, 12.0, 12.0);
        assert!(!blocked.allow);
        assert_eq!(blocked.reason.as_deref(), Some("ineffective"));
        assert_eq!(
            session.guard_snapshot.anti_thrash_recovery_deadline,
            12.0 + 600.0
        );

        let released = session.before_request(1_000_000, 12.0, 12.0 + 600.0);
        assert!(released.allow);
        assert!(released.probe_released);
        assert_eq!(session.guard_snapshot.ineffective_count, 1);
        assert_eq!(session.guard_snapshot.anti_thrash_recovery_deadline, 0.0);

        let mut fallback = ScriptedEngine::new(Mode::Fallback);
        let report = session.run(&input, Trigger::PreApi, &mut fallback, 20.0, 700.0, None);
        assert_eq!(report.outcome, CompactionOutcome::Fallback);
        assert_eq!(
            session.guard_snapshot.summary_failure_cooldown_until,
            20.0 + SUMMARY_FAILURE_COOLDOWN_SECONDS
        );
        assert_eq!(session.guard_snapshot.ineffective_count, 0);

        let cooldown = session.before_request(1_000_000, 21.0, 701.0);
        assert!(!cooldown.allow);
        assert!(
            cooldown
                .reason
                .as_deref()
                .is_some_and(|reason| reason.starts_with("cooldown:"))
        );
        let (_, overflow) = session.on_overflow("prompt is too long", 1_000_000, 21.0, 701.0);
        assert!(overflow.allow);

        let manual = session.manual_check(MANUAL_MIN_MESSAGES);
        assert!(manual.allow);
        assert_eq!(session.guard_snapshot, GuardSnapshot::default());
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum LastKind {
        None,
        PreApi,
        Overflow,
        Manual,
    }

    struct SessionMachine {
        initial: CompactionPolicy,
        session: CompactionSession,
        mono: f64,
        wall: f64,
        last: Option<GuardDecision>,
        last_kind: LastKind,
        expected_count: usize,
        rows: Vec<Message>,
    }

    impl SessionMachine {
        fn new() -> Self {
            let initial = test_policy(400_000, true);
            Self {
                session: CompactionSession::new(initial.clone()),
                initial,
                mono: 100.0,
                wall: 1_000.0,
                last: None,
                last_kind: LastKind::None,
                expected_count: 0,
                rows: rows(10),
            }
        }

        fn check_invariants(&self) {
            assert_eq!(self.session.compaction_count, self.expected_count);
            assert!(self.session.policy.context_length <= self.initial.context_length);
            if let Some(decision) = &self.last {
                assert_eq!(decision.allow, decision.reason.is_none());
                if self.last_kind == LastKind::Overflow {
                    assert!(
                        decision
                            .reason
                            .as_deref()
                            .is_none_or(|reason| !reason.starts_with("cooldown:"))
                    );
                }
                if decision.allow && self.last_kind != LastKind::Manual {
                    assert!(!is_tripped(self.session.guard_snapshot.ineffective_count));
                    assert_eq!(
                        self.session.guard_snapshot.anti_thrash_recovery_deadline,
                        0.0
                    );
                }
                if decision.reason.as_deref() == Some("ineffective") {
                    assert!(self.session.guard_snapshot.anti_thrash_recovery_deadline > 0.0);
                }
            }
        }

        fn tick(&mut self, delta: f64) {
            self.mono += delta;
            self.wall += delta;
            self.last = None;
        }

        fn before_request(&mut self, tokens: usize) {
            let decision = self.session.before_request(tokens, self.mono, self.wall);
            if tokens < self.session.policy.threshold {
                assert_eq!(decision.reason.as_deref(), Some("below_threshold"));
            }
            self.last = Some(decision);
            self.last_kind = LastKind::PreApi;
        }

        fn on_overflow(&mut self, stated: Option<usize>) {
            let before = self.session.policy.context_length;
            let message = match stated {
                Some(stated) => format!("maximum context length is {stated} tokens"),
                None => "prompt is too long".to_owned(),
            };
            let (policy, decision) = self
                .session
                .on_overflow(&message, 10_000_000, self.mono, self.wall);
            self.last = Some(decision);
            self.last_kind = LastKind::Overflow;
            assert!(policy.context_length <= before);
            if let Some(stated) = stated {
                assert_eq!(policy.context_length, before.min(stated));
            }
        }

        fn manual(&mut self, count: usize) {
            let decision = self.session.manual_check(count);
            assert_eq!(self.session.guard_snapshot, GuardSnapshot::default());
            assert_eq!(decision.allow, count >= MANUAL_MIN_MESSAGES);
            self.last = Some(decision);
            self.last_kind = LastKind::Manual;
        }

        fn run_pass(&mut self, mode: Mode, trigger: Trigger) {
            let strikes = self.session.guard_snapshot.ineffective_count;
            let mut engine = ScriptedEngine::new(mode);
            let report =
                self.session
                    .run(&self.rows, trigger, &mut engine, self.mono, self.wall, None);
            self.last = None;
            let snapshot = self.session.guard_snapshot;
            if report.changed() {
                self.expected_count += 1;
                assert_eq!(snapshot.ineffective_count, 0);
                assert_eq!(snapshot.structural_no_op_backoff_until, 0.0);
            }
            match report.outcome {
                CompactionOutcome::Compacted => {
                    assert_eq!(snapshot, GuardSnapshot::default());
                }
                CompactionOutcome::Fallback | CompactionOutcome::Aborted => {
                    assert_eq!(
                        snapshot.summary_failure_cooldown_until,
                        self.mono + SUMMARY_FAILURE_COOLDOWN_SECONDS
                    );
                    let pre_api = self
                        .session
                        .before_request(10_000_000, self.mono, self.wall);
                    assert!(!pre_api.allow);
                }
                CompactionOutcome::Grew | CompactionOutcome::Nothing => {
                    assert_eq!(snapshot.ineffective_count, strikes + 1);
                }
            }
        }

        fn reset(&mut self) {
            self.session.reset();
            self.expected_count = 0;
            self.last = None;
            assert_eq!(self.session.guard_snapshot, GuardSnapshot::default());
            assert_eq!(self.session.compaction_count, 0);
            assert_eq!(self.session.last_prompt_tokens, 0);
            assert_eq!(self.session.policy, self.initial);
        }

        fn is_dirty(&self) -> bool {
            self.session.compaction_count > 0
                || self.session.guard_snapshot != GuardSnapshot::default()
        }
    }

    struct Lcg {
        seed: u64,
    }

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self { seed }
        }

        fn next_bounded(&mut self, bound: usize) -> usize {
            self.seed = self
                .seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let modulus = u64::try_from(bound.max(1)).unwrap_or(1);
            usize::try_from(self.seed % modulus).unwrap_or(0)
        }

        fn next_bool(&mut self) -> bool {
            self.next_bounded(2) == 0
        }

        fn next_delta(&mut self) -> f64 {
            let whole = u32::try_from(self.next_bounded(901)).unwrap_or(0);
            f64::from(whole)
        }
    }

    fn run_state_machine_trace(seed: u64, steps: usize) {
        let mut machine = SessionMachine::new();
        let mut rng = Lcg::new(seed);
        for _ in 0..steps {
            match rng.next_bounded(6) {
                0 => {
                    let delta = rng.next_delta();
                    machine.tick(delta);
                }
                1 => {
                    let tokens = rng.next_bounded(2_000_001);
                    machine.before_request(tokens);
                }
                2 => {
                    let stated = if rng.next_bool() {
                        Some(1_024 + rng.next_bounded(1_998_977))
                    } else {
                        None
                    };
                    machine.on_overflow(stated);
                }
                3 => {
                    let count = rng.next_bounded(13);
                    machine.manual(count);
                }
                4 => {
                    let mode = MODES
                        .get(rng.next_bounded(MODES.len()))
                        .copied()
                        .unwrap_or(Mode::Nothing);
                    let trigger = TRIGGERS
                        .get(rng.next_bounded(TRIGGERS.len()))
                        .copied()
                        .unwrap_or(Trigger::PreApi);
                    machine.run_pass(mode, trigger);
                }
                _ => {
                    if machine.is_dirty() {
                        machine.reset();
                    } else {
                        let delta = rng.next_delta();
                        machine.tick(delta);
                    }
                }
            }
            machine.check_invariants();
        }
    }

    #[test]
    fn stateful_entry_point_sequences_preserve_session_invariants() {
        for seed in [1_u64, 7, 42, 2_024, 99_991] {
            run_state_machine_trace(seed, 400);
        }
    }

    #[test]
    fn report_debug_and_equality_exclude_messages() {
        let secret_marker = "private transcript body never logged";
        let first = CompactionReport {
            outcome: CompactionOutcome::Compacted,
            before_tokens: 1_000,
            after_tokens: 200,
            before_rows: 10,
            after_rows: 2,
            error: None,
            telemetry_reason: None,
            messages: vec![Message::user(secret_marker)],
        };
        let second = CompactionReport {
            outcome: CompactionOutcome::Compacted,
            before_tokens: 1_000,
            after_tokens: 200,
            before_rows: 10,
            after_rows: 2,
            error: None,
            telemetry_reason: None,
            messages: vec![Message::user("different rows")],
        };
        assert_eq!(first, second);
        let debug_text = format!("{first:?}");
        assert!(!debug_text.contains(secret_marker));
        assert!(!debug_text.contains("messages"));
    }
}
