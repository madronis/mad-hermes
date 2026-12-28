//! Typed trigger vocabulary and single-owner automatic-compaction admission.

#![forbid(unsafe_code)]

use std::fmt;

use serde::{Deserialize, Serialize};

/// Provider-confirmed ineffective strikes that trip the breaker.
pub const INEFFECTIVE_BREAKER_STRIKES: u32 = 2;
/// Stable rapid-refill block label.
pub const RAPID_REFILL_REASON: &str = "rapid_refill";

/// Closed vocabulary of compaction triggers across all entry points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Trigger {
    /// Explicit user request.
    Manual,
    /// Threshold crossed at turn start.
    TurnStartThreshold,
    /// Preflight threshold crossed.
    PreApi,
    /// Pressure crossed after a result.
    PostTool,
    /// Idle-time pass.
    Idle,
    /// Engine preflight pass.
    EnginePreflight,
    /// Provider-reported overflow.
    Overflow,
    /// Gateway hygiene pass.
    GatewayHygiene,
    /// Cache expiry pass.
    CacheExpiry,
    /// Pass between turns.
    BetweenTurns,
    /// Proactive result pruning.
    ProactivePrune,
    /// Provider-owned compaction.
    Provider,
    /// Unspecified origin.
    Unknown,
}

impl Trigger {
    /// Every trigger in the closed vocabulary.
    pub const ALL: [Self; 13] = [
        Self::Manual,
        Self::TurnStartThreshold,
        Self::PreApi,
        Self::PostTool,
        Self::Idle,
        Self::EnginePreflight,
        Self::Overflow,
        Self::GatewayHygiene,
        Self::CacheExpiry,
        Self::BetweenTurns,
        Self::ProactivePrune,
        Self::Provider,
        Self::Unknown,
    ];

    /// Stable telemetry value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::TurnStartThreshold => "turn_start_threshold",
            Self::PreApi => "pre_api",
            Self::PostTool => "post_tool",
            Self::Idle => "idle",
            Self::EnginePreflight => "engine_preflight",
            Self::Overflow => "overflow",
            Self::GatewayHygiene => "gateway_hygiene",
            Self::CacheExpiry => "cache_expiry",
            Self::BetweenTurns => "between_turns",
            Self::ProactivePrune => "proactive_prune",
            Self::Provider => "provider",
            Self::Unknown => "unknown",
        }
    }

    /// Parse exactly one telemetry value without case folding.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|trigger| trigger.as_str() == name)
    }
}

impl fmt::Display for Trigger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Coarse admission and telemetry class for a trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerClass {
    /// Automatic pass.
    Auto,
    /// Explicit user pass.
    Manual,
    /// Overflow recovery.
    Overflow,
    /// Provider-owned pass.
    Provider,
    /// Unknown origin.
    Unknown,
}

impl TriggerClass {
    /// Stable telemetry value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Manual => "manual",
            Self::Overflow => "overflow",
            Self::Provider => "provider",
            Self::Unknown => "unknown",
        }
    }
}

/// Classify a known trigger or an already classified class name.
///
/// Unlisted values return `Unknown`.
#[must_use]
pub fn trigger_class(trigger: &str) -> TriggerClass {
    match trigger {
        "auto" => TriggerClass::Auto,
        "manual" => TriggerClass::Manual,
        "overflow" => TriggerClass::Overflow,
        "provider" => TriggerClass::Provider,
        "unknown" | "other" => TriggerClass::Unknown,
        known if Trigger::from_name(known).is_some() => TriggerClass::Auto,
        _ => TriggerClass::Unknown,
    }
}

/// Immutable snapshot of automatic-compaction guard latches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GuardSnapshot {
    /// Monotonic summary-failure cooldown deadline.
    pub summary_failure_cooldown_until: f64,
    /// Monotonic structural no-op backoff deadline.
    pub structural_no_op_backoff_until: f64,
    /// Consecutive provider-confirmed ineffective verdicts.
    pub ineffective_count: u32,
    /// Wall-clock deadline for one recovery probe; zero is disarmed.
    pub anti_thrash_recovery_deadline: f64,
    /// Duration of the bounded recovery window.
    pub anti_thrash_recovery_seconds: f64,
    /// Whether rapid refill currently blocks elective passes.
    pub refill_tripped: bool,
}

impl Default for GuardSnapshot {
    fn default() -> Self {
        Self {
            summary_failure_cooldown_until: 0.0,
            structural_no_op_backoff_until: 0.0,
            ineffective_count: 0,
            anti_thrash_recovery_deadline: 0.0,
            anti_thrash_recovery_seconds: 600.0,
            refill_tripped: false,
        }
    }
}

/// Pure outcome of evaluating one guard snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardDecision {
    /// Whether this pass is admitted.
    pub allow: bool,
    /// Stable active block reason, including remaining seconds for backoffs.
    pub reason: Option<String>,
    /// Exact remaining recovery or backoff seconds.
    pub remaining_seconds: f64,
    /// Whether this evaluation released the one permitted recovery probe.
    pub probe_released: bool,
    /// Durable recovery-deadline mutation requested by this evaluation.
    pub new_recovery_deadline: Option<f64>,
    /// Durable ineffective-count mutation requested by this evaluation.
    pub new_ineffective_count: Option<u32>,
}

impl GuardDecision {
    fn allow() -> Self {
        Self {
            allow: true,
            reason: None,
            remaining_seconds: 0.0,
            probe_released: false,
            new_recovery_deadline: None,
            new_ineffective_count: None,
        }
    }

    fn block(reason: String, remaining_seconds: f64) -> Self {
        Self {
            allow: false,
            reason: Some(reason),
            remaining_seconds,
            probe_released: false,
            new_recovery_deadline: None,
            new_ineffective_count: None,
        }
    }
}

/// Single owner that evaluates and applies automatic-compaction latch mutations.
#[derive(Debug, Clone, Default)]
pub struct Guard {
    snapshot: GuardSnapshot,
}

impl Guard {
    /// Construct an owner from durable latch state.
    #[must_use]
    pub const fn new(snapshot: GuardSnapshot) -> Self {
        Self { snapshot }
    }

    /// Read the current latch state.
    #[must_use]
    pub const fn snapshot(&self) -> GuardSnapshot {
        self.snapshot
    }

    /// Evaluate at explicit clocks and apply only mutations returned by the pure decision.
    pub fn evaluate_local(
        &mut self,
        now_monotonic: f64,
        now_wall: f64,
        ignore_cooldown: bool,
    ) -> GuardDecision {
        let decision = evaluate_local(&self.snapshot, now_monotonic, now_wall, ignore_cooldown);
        if let Some(deadline) = decision.new_recovery_deadline {
            self.snapshot.anti_thrash_recovery_deadline = deadline;
        }
        if let Some(count) = decision.new_ineffective_count {
            self.snapshot.ineffective_count = count;
        }
        decision
    }

    /// Replace durable state after the caller reloads it.
    pub fn refresh(&mut self, snapshot: GuardSnapshot) {
        self.snapshot = snapshot;
    }
}

/// Only provider-confirmed ineffective compactions trip the breaker.
#[must_use]
pub const fn is_tripped(ineffective_count: u32) -> bool {
    ineffective_count >= INEFFECTIVE_BREAKER_STRIKES
}

/// Highest-priority active block reason, or `None` when no latch blocks.
#[must_use]
pub fn block_reason(
    snapshot: &GuardSnapshot,
    now_monotonic: f64,
    ignore_cooldown: bool,
) -> Option<String> {
    if !ignore_cooldown
        && let Some((reason, _)) = timed_block(
            "cooldown",
            snapshot.summary_failure_cooldown_until,
            now_monotonic,
        )
    {
        return Some(reason);
    }
    if let Some((reason, _)) = timed_block(
        "structural_backoff",
        snapshot.structural_no_op_backoff_until,
        now_monotonic,
    ) {
        return Some(reason);
    }
    if is_tripped(snapshot.ineffective_count) {
        return Some("ineffective".to_owned());
    }
    (snapshot.refill_tripped && !ignore_cooldown).then(|| RAPID_REFILL_REASON.to_owned())
}

/// Evaluate all guard latches with explicit monotonic and wall clocks.
///
/// The elapsed recovery deadline releases and admits exactly one probation
/// probe, independently of rapid refill, so a probe is never consumed while
/// its pass is reported blocked.
#[must_use]
pub fn evaluate_local(
    snapshot: &GuardSnapshot,
    now_monotonic: f64,
    now_wall: f64,
    ignore_cooldown: bool,
) -> GuardDecision {
    if !ignore_cooldown
        && let Some((reason, remaining)) = timed_block(
            "cooldown",
            snapshot.summary_failure_cooldown_until,
            now_monotonic,
        )
    {
        return GuardDecision::block(reason, remaining);
    }
    if let Some((reason, remaining)) = timed_block(
        "structural_backoff",
        snapshot.structural_no_op_backoff_until,
        now_monotonic,
    ) {
        return GuardDecision::block(reason, remaining);
    }

    if is_tripped(snapshot.ineffective_count) {
        let deadline = snapshot.anti_thrash_recovery_deadline;
        let window = snapshot.anti_thrash_recovery_seconds;
        if deadline <= 0.0 || deadline - now_wall > window {
            let armed = now_wall + window;
            let mut decision =
                GuardDecision::block("ineffective".to_owned(), (armed - now_wall).max(0.0));
            decision.new_recovery_deadline = Some(armed);
            return decision;
        }
        if now_wall >= deadline {
            return GuardDecision {
                allow: true,
                reason: None,
                remaining_seconds: 0.0,
                probe_released: true,
                new_recovery_deadline: Some(0.0),
                new_ineffective_count: Some(1),
            };
        }
        return GuardDecision::block("ineffective".to_owned(), (deadline - now_wall).max(0.0));
    }

    let disarm = (snapshot.anti_thrash_recovery_deadline != 0.0).then_some(0.0);
    if snapshot.refill_tripped && !ignore_cooldown {
        let mut decision = GuardDecision::block(RAPID_REFILL_REASON.to_owned(), 0.0);
        decision.new_recovery_deadline = disarm;
        return decision;
    }
    let mut decision = GuardDecision::allow();
    decision.new_recovery_deadline = disarm;
    decision
}

fn timed_block(label: &str, until: f64, now_monotonic: f64) -> Option<(String, f64)> {
    let remaining = until - now_monotonic;
    (remaining > 0.0).then(|| (format!("{label}:{remaining:.0}"), remaining))
}

#[cfg(test)]
mod tests {
    use super::{
        Guard, GuardSnapshot, INEFFECTIVE_BREAKER_STRIKES, RAPID_REFILL_REASON, Trigger,
        TriggerClass, block_reason, evaluate_local, is_tripped, trigger_class,
    };

    fn snapshot() -> GuardSnapshot {
        GuardSnapshot::default()
    }

    #[test]
    fn trigger_vocabulary_is_closed_and_matches_event_classes() {
        assert_eq!(Trigger::ALL.len(), 13);
        for trigger in Trigger::ALL {
            assert_eq!(Trigger::from_name(trigger.as_str()), Some(trigger));
            let expected = match trigger {
                Trigger::Manual => TriggerClass::Manual,
                Trigger::Overflow => TriggerClass::Overflow,
                Trigger::Provider => TriggerClass::Provider,
                Trigger::Unknown => TriggerClass::Unknown,
                _ => TriggerClass::Auto,
            };
            assert_eq!(trigger_class(trigger.as_str()), expected);
        }
        for unknown in ["", "other", "Manual", " future ", "post-tool", "unknown\0"] {
            assert_eq!(trigger_class(unknown), TriggerClass::Unknown);
        }
        for (text, expected) in [
            ("auto", "auto"),
            ("manual", "manual"),
            ("overflow", "overflow"),
            ("provider", "provider"),
            ("unknown", "unknown"),
        ] {
            assert_eq!(trigger_class(text).as_str(), expected);
        }
    }

    #[test]
    fn decision_agreement_and_priority_hold_exhaustively() {
        for ignore_cooldown in [false, true] {
            for cooldown in [0.0, 11.0] {
                for structural in [0.0, 12.0] {
                    for ineffective_count in [1, 2] {
                        for refill_tripped in [false, true] {
                            for deadline in [0.0, 20.0, 100.0] {
                                let snap = GuardSnapshot {
                                    summary_failure_cooldown_until: cooldown,
                                    structural_no_op_backoff_until: structural,
                                    ineffective_count,
                                    anti_thrash_recovery_deadline: deadline,
                                    anti_thrash_recovery_seconds: 50.0,
                                    refill_tripped,
                                };
                                let decision = evaluate_local(&snap, 10.0, 20.0, ignore_cooldown);
                                let reason = block_reason(&snap, 10.0, ignore_cooldown);
                                assert_eq!(decision.allow, decision.reason.is_none());
                                if ignore_cooldown {
                                    assert!(
                                        !decision
                                            .reason
                                            .as_deref()
                                            .is_some_and(|value| value.starts_with("cooldown:"))
                                    );
                                    assert_ne!(
                                        decision.reason.as_deref(),
                                        Some(RAPID_REFILL_REASON)
                                    );
                                }
                                if !ignore_cooldown && cooldown > 10.0 {
                                    assert!(
                                        decision
                                            .reason
                                            .as_deref()
                                            .is_some_and(|value| value.starts_with("cooldown:"))
                                    );
                                    assert!(
                                        reason
                                            .as_deref()
                                            .is_some_and(|value| value.starts_with("cooldown:"))
                                    );
                                } else if structural > 10.0 {
                                    assert!(decision.reason.as_deref().is_some_and(|value| {
                                        value.starts_with("structural_backoff:")
                                    }));
                                    assert!(reason.as_deref().is_some_and(|value| {
                                        value.starts_with("structural_backoff:")
                                    }));
                                } else if is_tripped(ineffective_count) {
                                    assert_eq!(reason.as_deref(), Some("ineffective"));
                                    if decision.probe_released {
                                        assert!(decision.allow);
                                        assert_eq!(decision.new_recovery_deadline, Some(0.0));
                                        assert_eq!(decision.new_ineffective_count, Some(1));
                                    } else {
                                        assert_eq!(decision.reason.as_deref(), Some("ineffective"));
                                        let effective =
                                            decision.new_recovery_deadline.unwrap_or(deadline);
                                        assert!(effective > 0.0);
                                        assert!(effective - 20.0 <= 50.0 + 1e-6);
                                    }
                                } else {
                                    if deadline != 0.0 {
                                        assert_eq!(decision.new_recovery_deadline, Some(0.0));
                                    }
                                    if refill_tripped && !ignore_cooldown {
                                        assert_eq!(
                                            decision.reason.as_deref(),
                                            Some(RAPID_REFILL_REASON)
                                        );
                                    } else {
                                        assert!(decision.allow);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn backward_wall_clock_jumps_are_clamped_to_one_window() {
        for window in [1.0, 600.0, 86_400.0] {
            for jump_back in [1.0, 900.0, 1_000_000.0] {
                for refill_tripped in [false, true] {
                    let snap = GuardSnapshot {
                        ineffective_count: INEFFECTIVE_BREAKER_STRIKES,
                        anti_thrash_recovery_deadline: 1_000.0 + jump_back + window,
                        anti_thrash_recovery_seconds: window,
                        refill_tripped,
                        ..snapshot()
                    };
                    let decision = evaluate_local(&snap, 100.0, 1_000.0, false);
                    assert!(!decision.allow);
                    assert_eq!(decision.reason.as_deref(), Some("ineffective"));
                    assert!(
                        decision
                            .new_recovery_deadline
                            .is_some_and(|deadline| deadline - 1_000.0 <= window + 1e-6)
                    );
                }
            }
        }
    }

    #[test]
    fn elapsed_probe_admits_once_even_when_refill_is_tripped() {
        for strikes in 2..=5 {
            for refill_tripped in [false, true] {
                for ignore_cooldown in [false, true] {
                    let mut guard = Guard::new(GuardSnapshot {
                        ineffective_count: strikes,
                        anti_thrash_recovery_deadline: 1_600.0,
                        anti_thrash_recovery_seconds: 600.0,
                        refill_tripped,
                        ..snapshot()
                    });
                    let released = guard.evaluate_local(100.0, 1_600.0, ignore_cooldown);
                    assert!(released.allow && released.probe_released);
                    assert_eq!(released.reason, None);
                    assert_eq!(guard.snapshot().anti_thrash_recovery_deadline, 0.0);
                    assert_eq!(guard.snapshot().ineffective_count, 1);
                    let next = guard.evaluate_local(100.0, 1_600.0, ignore_cooldown);
                    assert!(!next.probe_released);
                    assert_eq!(next.new_ineffective_count, None);
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Action {
        Tick,
        JumpBack,
        Cooldown,
        Structural,
        Ineffective,
        Completed,
        Refill,
        Evaluate,
    }

    #[test]
    fn exhaustive_stateful_traces_preserve_recovery_and_admission_invariants() {
        const ACTIONS: [Action; 8] = [
            Action::Tick,
            Action::JumpBack,
            Action::Cooldown,
            Action::Structural,
            Action::Ineffective,
            Action::Completed,
            Action::Refill,
            Action::Evaluate,
        ];
        for encoded in 0..8_usize.pow(5) {
            let mut state = Guard::default();
            let mut mono = 100.0;
            let mut wall: f64 = 1_000.0;
            let mut cursor = encoded;
            for step in 0..5 {
                let action = ACTIONS[cursor % ACTIONS.len()];
                cursor /= ACTIONS.len();
                match action {
                    Action::Tick => {
                        mono += 137.0;
                        wall += 137.0;
                    }
                    Action::JumpBack => wall = (wall - 97.0).max(0.0),
                    Action::Cooldown => {
                        state.snapshot.summary_failure_cooldown_until = mono + 600.0;
                    }
                    Action::Structural => {
                        state.snapshot.structural_no_op_backoff_until = mono + 600.0;
                    }
                    Action::Ineffective => {
                        state.snapshot.ineffective_count =
                            (state.snapshot.ineffective_count + 1).min(5);
                    }
                    Action::Completed => state.snapshot.structural_no_op_backoff_until = 0.0,
                    Action::Refill => {
                        state.snapshot.refill_tripped = !state.snapshot.refill_tripped;
                    }
                    Action::Evaluate => {
                        let ignore = step % 2 == 0;
                        let decision = state.evaluate_local(mono, wall, ignore);
                        let snap = state.snapshot();
                        assert_eq!(decision.allow, decision.reason.is_none());
                        if ignore {
                            assert!(
                                !decision
                                    .reason
                                    .as_deref()
                                    .is_some_and(|reason| reason.starts_with("cooldown:"))
                            );
                            assert_ne!(decision.reason.as_deref(), Some(RAPID_REFILL_REASON));
                        }
                        if decision.reason.as_deref() == Some("ineffective") {
                            assert!(snap.anti_thrash_recovery_deadline > 0.0);
                            assert!(
                                snap.anti_thrash_recovery_deadline - wall
                                    <= snap.anti_thrash_recovery_seconds + 1e-6
                            );
                        }
                        if decision.allow {
                            assert_eq!(snap.anti_thrash_recovery_deadline, 0.0);
                            assert!(!is_tripped(snap.ineffective_count));
                        }
                    }
                }
            }
        }
    }
}
