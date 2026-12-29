//! The sole live owner of automatic-compaction admission decisions.
//!
//! [`CompactionSession`] applies one decision order to preflight, elective turn
//! requests, and provider-overflow recovery: enabled state, trigger threshold,
//! host holds, then one lazy latch reading. Overflow recovery uses the explicit
//! full-request token count, learns only smaller declared context windows, and
//! bypasses elective holds without bypassing structural backoffs.
//!
//! Route plans preserve a declared zero trigger and cap a positive trigger at
//! the declared window. Turn bookkeeping is stamped by session id and reset
//! epoch, so switching sessions cannot leak deferrals, cooldown resends, or
//! latch state into another conversation.

#![forbid(unsafe_code)]

/// Consecutive storage-blocked overflow turns admitted before the cap is hit.
pub const OVERFLOW_DEFERRAL_CAP: u64 = 2;

/// Smallest provider-stated window that may be persisted for later sessions.
pub const MINIMUM_USABLE_CONTEXT_WINDOW: u64 = 64_000;

const INEFFECTIVE_BREAKER_STRIKES: u64 = 2;
const DEFAULT_RECOVERY_SECONDS: u64 = 600;

/// The request class whose admission is being decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionTrigger {
    /// The gate immediately before an API request.
    PreApi,
    /// Admission at the start of a turn.
    TurnStart,
    /// Admission after a tool result changed the request.
    PostTool,
    /// Re-admission after the provider proved an overflow.
    Overflow,
}

impl CompactionTrigger {
    /// Whether this is provider-proven overflow recovery.
    #[must_use]
    pub fn is_overflow(self) -> bool {
        matches!(self, Self::Overflow)
    }
}

/// A latch or host-observed reason that can hold a compaction pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockReason {
    /// A summary-failure cooldown with the remaining seconds.
    Cooldown(u64),
    /// A structural no-op backoff with the remaining seconds.
    StructuralBackoff(u64),
    /// Provider-confirmed ineffective compactions tripped the breaker.
    Ineffective,
    /// The transcript refilled too quickly after a previous pass.
    RapidRefill,
    /// Durable transcript rows cannot currently be read.
    UnreadRows,
    /// Another compaction pass holds the lock.
    Lock,
    /// A plugin supplied a block reason outside the built-in vocabulary.
    Other(String),
}

impl BlockReason {
    /// Whether this block lapses on its own clock.
    #[must_use]
    pub fn is_self_clearing(&self) -> bool {
        matches!(
            self,
            Self::Cooldown(_) | Self::StructuralBackoff(_) | Self::RapidRefill
        )
    }

    /// Whether this block is transient rather than proof that compaction fails.
    #[must_use]
    pub fn is_transient(&self) -> bool {
        self.is_self_clearing() || matches!(self, Self::UnreadRows)
    }

    fn remaining_seconds(&self) -> u64 {
        match self {
            Self::Cooldown(seconds) | Self::StructuralBackoff(seconds) => *seconds,
            Self::Ineffective
            | Self::RapidRefill
            | Self::UnreadRows
            | Self::Lock
            | Self::Other(_) => 0,
        }
    }
}

/// Why a request was or was not admitted for compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecisionReason {
    /// Automatic compaction is disabled.
    Disabled,
    /// The request has not reached the applicable trigger threshold.
    BelowThreshold,
    /// The turn has no compaction attempts remaining.
    AttemptsExhausted,
    /// A review fork has not sent its first request.
    ReviewForkPending,
    /// A checkpoint must reach the provider before stale usage is trusted.
    AwaitingRealUsage,
    /// A previous pass this turn made insufficient progress.
    InsufficientProgress,
    /// A noisy estimate must be confirmed by real provider usage.
    DeferToRealUsage,
    /// The route owns compaction itself.
    HostOwnsCompaction,
    /// The turn convergence guard paused automatic compaction.
    TurnGuardPaused,
    /// A compaction latch supplied this block.
    Latch(BlockReason),
}

/// One admission verdict, including any probation probe it released.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct GuardDecision {
    /// Whether the compaction pass may run.
    pub allow: bool,
    /// Why admission was refused, or `None` when it was allowed.
    pub reason: Option<DecisionReason>,
    /// Seconds remaining on a timed block, when known.
    pub remaining_seconds: u64,
    /// Whether this decision released the ineffective breaker's one probe.
    pub probe_released: bool,
}

impl GuardDecision {
    fn allowed() -> Self {
        Self {
            allow: true,
            reason: None,
            remaining_seconds: 0,
            probe_released: false,
        }
    }

    fn probe_allowed() -> Self {
        Self {
            probe_released: true,
            ..Self::allowed()
        }
    }

    fn refused(reason: DecisionReason) -> Self {
        Self {
            allow: false,
            remaining_seconds: 0,
            reason: Some(reason),
            probe_released: false,
        }
    }

    fn refused_latch(reason: BlockReason) -> Self {
        Self {
            allow: false,
            remaining_seconds: reason.remaining_seconds(),
            reason: Some(DecisionReason::Latch(reason)),
            probe_released: false,
        }
    }
}

/// Whether a refusal names an armed latch rather than a host hold or threshold.
#[must_use]
pub fn is_latch_block(decision: &GuardDecision) -> bool {
    !decision.allow
        && matches!(
            decision.reason,
            Some(DecisionReason::Latch(ref reason)) if !matches!(reason, BlockReason::Lock)
        )
}

/// The engine's single admission reading for one request.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct Admission {
    /// Whether the engine admits the pass.
    pub allow: bool,
    /// The latch that refused the pass, if one was reported.
    pub reason: Option<BlockReason>,
}

impl Admission {
    /// Construct an admission reading.
    pub fn new(allow: bool, reason: Option<BlockReason>) -> Self {
        Self { allow, reason }
    }

    /// Construct an allowed reading.
    pub fn allowed() -> Self {
        Self::new(true, None)
    }

    /// Construct a refused reading.
    pub fn refused(reason: BlockReason) -> Self {
        Self::new(false, Some(reason))
    }
}

/// Host facts gathered once for one request, before any latch is read.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestFacts {
    /// Attempts left in this turn, or `None` when the host has no budget.
    pub attempts_remaining: Option<i64>,
    /// A host-observed summary cooldown and its remaining seconds.
    pub summary_cooldown: Option<u64>,
    /// A review fork has not sent its first request.
    pub review_fork_pending: bool,
    /// A previous pass this turn made insufficient progress.
    pub preflight_blocked: bool,
    /// The token estimate is too noisy to trigger an elective pass.
    pub defer_to_real_usage: bool,
    /// A checkpoint must reach the provider before usage is trusted.
    pub awaiting_real_usage: bool,
    /// The route performs its own compaction.
    pub host_owns_compaction: bool,
    /// The turn convergence guard paused automatic compaction.
    pub turn_guard_paused: bool,
}

impl RequestFacts {
    fn host_hold(&self, overflow: bool) -> Option<DecisionReason> {
        let exhausted = self.attempts_remaining.is_some_and(|left| left <= 0);
        if overflow {
            if let Some(seconds) = self.summary_cooldown {
                return Some(DecisionReason::Latch(BlockReason::Cooldown(seconds)));
            }
            return exhausted.then_some(DecisionReason::AttemptsExhausted);
        }
        if exhausted {
            return Some(DecisionReason::AttemptsExhausted);
        }
        if self.review_fork_pending {
            return Some(DecisionReason::ReviewForkPending);
        }
        if self.awaiting_real_usage {
            return Some(DecisionReason::AwaitingRealUsage);
        }
        if self.preflight_blocked {
            return Some(DecisionReason::InsufficientProgress);
        }
        if self.defer_to_real_usage {
            return Some(DecisionReason::DeferToRealUsage);
        }
        if let Some(seconds) = self.summary_cooldown {
            return Some(DecisionReason::Latch(BlockReason::Cooldown(seconds)));
        }
        if self.host_owns_compaction {
            return Some(DecisionReason::HostOwnsCompaction);
        }
        if self.turn_guard_paused {
            return Some(DecisionReason::TurnGuardPaused);
        }
        None
    }
}

/// The session's current automatic-compaction latches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuardSnapshot {
    /// Monotonic deadline for the summary-failure cooldown.
    pub summary_failure_cooldown_until: u64,
    /// Monotonic deadline for the structural no-op backoff.
    pub structural_no_op_backoff_until: u64,
    /// Provider-confirmed ineffective compaction strikes.
    pub ineffective_count: u64,
    /// Wall-clock deadline for an elective probation probe.
    pub anti_thrash_recovery_deadline: u64,
    /// Length of the probation recovery window.
    pub anti_thrash_recovery_seconds: u64,
    /// Whether the rapid-refill latch is armed.
    pub refill_tripped: bool,
}

impl GuardSnapshot {
    /// Construct an unlatched snapshot with the default recovery window.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl Default for GuardSnapshot {
    fn default() -> Self {
        Self {
            summary_failure_cooldown_until: 0,
            structural_no_op_backoff_until: 0,
            ineffective_count: 0,
            anti_thrash_recovery_deadline: 0,
            anti_thrash_recovery_seconds: DEFAULT_RECOVERY_SECONDS,
            refill_tripped: false,
        }
    }
}

/// The frozen budgets used by the sole decision owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactionPolicy {
    /// Whether automatic compaction is enabled.
    pub enabled: bool,
    /// Total declared context window in tokens.
    pub context_window: u64,
    /// Trigger threshold in request tokens.
    pub threshold_tokens: u64,
    /// Window remaining after any output reservation.
    pub input_window: u64,
}

impl CompactionPolicy {
    /// Construct an enabled policy with no separate output reservation.
    #[must_use]
    pub fn new(context_window: u64, threshold_tokens: u64) -> Self {
        Self {
            enabled: true,
            context_window,
            threshold_tokens,
            input_window: context_window,
        }
    }

    /// Construct the same policy with a different enabled flag.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    fn clamp_confirmed(&mut self, confirmed: u64) {
        if confirmed >= self.context_window {
            return;
        }
        let reserve = self.context_window.saturating_sub(self.input_window);
        let after_reserve = confirmed.saturating_sub(reserve);
        let effective = if after_reserve > 0 {
            after_reserve
        } else {
            confirmed
        };
        let threshold = proportional_threshold(
            effective,
            self.threshold_tokens,
            self.input_window,
            self.threshold_tokens,
        );
        self.context_window = confirmed;
        self.input_window = effective;
        self.threshold_tokens = threshold.min(confirmed);
    }
}

fn proportional_part(value: u64, numerator: u64, denominator: u64) -> u64 {
    if denominator == 0 {
        return 0;
    }
    let scaled = u128::from(value).saturating_mul(u128::from(numerator)) / u128::from(denominator);
    u64::try_from(scaled).unwrap_or(u64::MAX)
}

fn computed_threshold(effective: u64, numerator: u64, denominator: u64) -> u64 {
    if effective <= 1 {
        return effective;
    }
    let percentage = if denominator == 0 {
        effective / 2
    } else {
        proportional_part(effective, numerator, denominator)
    };
    let mut floored = percentage.max(64_000);
    let cap = proportional_part(effective, 85, 100);
    if floored > percentage && floored > cap {
        floored = percentage.max(cap);
    }
    if floored >= effective {
        cap.min(effective - 1).max(1)
    } else {
        floored
    }
}

fn proportional_threshold(
    effective: u64,
    old_threshold: u64,
    old_input_window: u64,
    threshold_ceiling: u64,
) -> u64 {
    old_threshold
        .min(computed_threshold(
            effective,
            old_threshold,
            old_input_window,
        ))
        .min(threshold_ceiling)
}

/// The route's declared context window and effective trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteCompactionPlan {
    /// Declared context window in tokens.
    pub context_window: u64,
    /// Trigger used by every admission consumer.
    pub threshold_tokens: u64,
}

impl RouteCompactionPlan {
    /// Resolve a declared window and trigger without recomputing the trigger.
    /// Zero remains always-due; a positive trigger is capped at a nonzero window.
    #[must_use]
    pub fn from_declared(context_window: u64, declared_trigger: u64) -> Self {
        let threshold_tokens = if context_window == 0 {
            declared_trigger
        } else {
            declared_trigger.min(context_window)
        };
        Self {
            context_window,
            threshold_tokens,
        }
    }
}

/// Identity of one session-state generation, including reset epochs.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SessionStamp {
    id: String,
    epoch: u64,
}

impl SessionStamp {
    /// Construct a stamp from a session id and its reset epoch.
    #[must_use]
    pub fn new(id: impl Into<String>, epoch: u64) -> Self {
        Self {
            id: id.into(),
            epoch,
        }
    }

    /// Session id portion of the stamp.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Reset epoch portion of the stamp.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

/// A provider-rejected request resent during a summary cooldown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CooldownResend {
    /// Session generation that recorded the resend.
    pub stamp: SessionStamp,
    /// Context window used for the local fit estimate.
    pub window: u64,
    /// Monotonic deadline after which the record no longer holds.
    pub cooldown_until: u64,
}

impl CooldownResend {
    /// Whether this record still applies to `stamp` at `now_monotonic`.
    #[must_use]
    pub fn holds(&self, stamp: &SessionStamp, now_monotonic: u64) -> bool {
        self.stamp == *stamp && now_monotonic < self.cooldown_until
    }
}

/// Typed turn bookkeeping owned by one compaction session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CompactionTurnState {
    compression_attempts: u64,
    overflow_deferral_streak: u64,
    overflow_deferral_session: Option<SessionStamp>,
    overflow_cooldown_resend: Option<CooldownResend>,
}

impl CompactionTurnState {
    /// Construct empty turn bookkeeping.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one compaction attempt and return the new total.
    pub fn count_attempt(&mut self) -> u64 {
        self.compression_attempts = self.compression_attempts.saturating_add(1);
        self.compression_attempts
    }

    /// Refund an attempt that proved nothing, never going below zero.
    pub fn refund_attempt(&mut self) -> u64 {
        self.compression_attempts = self.compression_attempts.saturating_sub(1);
        self.compression_attempts
    }

    /// Attempts remaining under `maximum`, saturating at zero.
    #[must_use]
    pub fn attempts_remaining(&self, maximum: u64) -> u64 {
        maximum.saturating_sub(self.compression_attempts)
    }

    /// Number of attempts already counted.
    #[must_use]
    pub fn attempts(&self) -> u64 {
        self.compression_attempts
    }

    /// Consecutive storage deferrals under `stamp`; other generations see zero.
    #[must_use]
    pub fn deferral_streak(&self, stamp: &SessionStamp) -> u64 {
        if self.overflow_deferral_session.as_ref() == Some(stamp) {
            self.overflow_deferral_streak
        } else {
            0
        }
    }

    /// Record a storage deferral, or reset the streak for another deferral kind.
    pub fn note_overflow_deferral(&mut self, stamp: &SessionStamp, storage_block: bool) -> u64 {
        self.overflow_deferral_streak = if storage_block {
            self.deferral_streak(stamp).saturating_add(1)
        } else {
            0
        };
        self.overflow_deferral_session = Some(stamp.clone());
        self.overflow_deferral_streak
    }

    /// Forget deferrals and cooldown resends after conversation progress.
    pub fn note_overflow_progress(&mut self) {
        self.overflow_deferral_streak = 0;
        self.overflow_cooldown_resend = None;
    }

    /// Record one cooldown resend for this session generation.
    pub fn record_cooldown_resend(
        &mut self,
        stamp: &SessionStamp,
        window: u64,
        cooldown_until: u64,
    ) {
        self.overflow_cooldown_resend = Some(CooldownResend {
            stamp: stamp.clone(),
            window,
            cooldown_until,
        });
    }

    /// Consume a resend record, returning it only while it applies and holds.
    pub fn take_cooldown_resend(
        &mut self,
        stamp: &SessionStamp,
        now_monotonic: u64,
    ) -> Option<CooldownResend> {
        let record = self.overflow_cooldown_resend.take();
        record.filter(|record| record.holds(stamp, now_monotonic))
    }

    /// Clear all turn bookkeeping.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Benign reason a no-op overflow pass may defer rather than exhaust the turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowDeferral {
    /// A transient block, reported as `transient_block` to the turn loop.
    TransientBlock,
    /// A held compaction lock.
    Lock,
}

/// Result of adopting a provider-reported context limit.
#[derive(Debug, Clone, PartialEq, Eq)]
#[must_use]
pub struct ProviderWindowAdoption {
    /// Policy after any accepted clamp.
    pub policy: CompactionPolicy,
    /// Recovery verdict, absent when a sub-minimum window is rejected early.
    pub decision: Option<GuardDecision>,
    /// The newly adopted smaller window, if one was accepted.
    pub adopted_window: Option<u64>,
    /// Whether this window is safe to persist for later sessions.
    pub persist_window: bool,
}

/// One session's policy, latches, prompt measurement, and turn bookkeeping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionSession {
    initial_policy: CompactionPolicy,
    policy: CompactionPolicy,
    guard_snapshot: GuardSnapshot,
    turn_state: CompactionTurnState,
    last_prompt_tokens: u64,
}

impl CompactionSession {
    /// Construct a fresh session over `policy`.
    #[must_use]
    pub fn new(policy: CompactionPolicy) -> Self {
        Self {
            initial_policy: policy,
            policy,
            guard_snapshot: GuardSnapshot::new(),
            turn_state: CompactionTurnState::new(),
            last_prompt_tokens: 0,
        }
    }

    /// Construct a session directly from the route plan's trigger.
    #[must_use]
    pub fn from_route_plan(plan: RouteCompactionPlan, enabled: bool) -> Self {
        Self::new(
            CompactionPolicy::new(plan.context_window, plan.threshold_tokens).with_enabled(enabled),
        )
    }

    /// Construct a session from an engine's declared window and raw trigger.
    #[must_use]
    pub fn from_declared_window(context_window: u64, declared_trigger: u64, enabled: bool) -> Self {
        Self::from_route_plan(
            RouteCompactionPlan::from_declared(context_window, declared_trigger),
            enabled,
        )
    }

    /// Current policy.
    #[must_use]
    pub fn policy(&self) -> &CompactionPolicy {
        &self.policy
    }

    /// Current latch snapshot.
    #[must_use]
    pub fn guard_snapshot(&self) -> &GuardSnapshot {
        &self.guard_snapshot
    }

    /// Replace the current latch snapshot with a host's durable reading.
    pub fn set_guard_snapshot(&mut self, snapshot: GuardSnapshot) {
        self.guard_snapshot = snapshot;
    }

    /// Last request size presented to the decision owner.
    #[must_use]
    pub fn last_prompt_tokens(&self) -> u64 {
        self.last_prompt_tokens
    }

    /// Read-only turn bookkeeping.
    #[must_use]
    pub fn turn_state(&self) -> &CompactionTurnState {
        &self.turn_state
    }

    /// Mutable turn bookkeeping for attempt and progress recording.
    #[must_use]
    pub fn turn_state_mut(&mut self) -> &mut CompactionTurnState {
        &mut self.turn_state
    }

    /// Rebase an owned session to a new policy without touching its latches.
    pub fn rebase(&mut self, policy: CompactionPolicy) {
        self.initial_policy = policy;
        self.policy = policy;
    }

    /// Sync an owned session to the route plan while preserving session state.
    pub fn sync_route_plan(&mut self, plan: RouteCompactionPlan, enabled: bool) {
        self.rebase(
            CompactionPolicy::new(plan.context_window, plan.threshold_tokens).with_enabled(enabled),
        );
    }

    /// Reset this session to its initial policy and clear all session state.
    pub fn reset(&mut self) {
        self.policy = self.initial_policy;
        self.guard_snapshot = GuardSnapshot::new();
        self.turn_state.reset();
        self.last_prompt_tokens = 0;
    }

    /// Decide whether this request should be compacted first.
    ///
    /// The admission callback is evaluated at most once and only after enabled,
    /// threshold, and host-hold checks have all admitted reaching the latches.
    pub fn before_request(
        &mut self,
        request_tokens: u64,
        trigger: CompactionTrigger,
        facts: &RequestFacts,
        now_monotonic: u64,
        now_wall: u64,
        admission: Option<&mut dyn FnMut() -> Admission>,
    ) -> GuardDecision {
        self.verdict(
            request_tokens,
            trigger,
            facts,
            now_monotonic,
            now_wall,
            trigger.is_overflow(),
            admission,
        )
    }

    /// Learn a provider-stated window and decide overflow recovery in one call.
    /// `request_tokens` is the explicit full-request estimate, including system
    /// prompt and tool schemas. Neither source of a stated window can grow it.
    pub fn on_overflow(
        &mut self,
        error_message: &str,
        request_tokens: u64,
        now_monotonic: u64,
        now_wall: u64,
        stated_window: Option<u64>,
        admission: Option<&mut dyn FnMut() -> Admission>,
    ) -> (CompactionPolicy, GuardDecision) {
        if let Some(window) = parse_stated_window(error_message) {
            self.policy.clamp_confirmed(window);
        }
        if let Some(window) = stated_window.filter(|window| *window > 0) {
            self.policy.clamp_confirmed(window);
        }
        let decision = self.verdict(
            request_tokens,
            CompactionTrigger::Overflow,
            &RequestFacts::default(),
            now_monotonic,
            now_wall,
            false,
            admission,
        );
        (self.policy, decision)
    }

    /// Whether a rebuilt overflow request still needs a forced pass.
    /// This reads only the threshold and works even while disabled.
    #[must_use]
    pub fn overflow_needs_pass(&self, request_tokens: u64) -> bool {
        request_tokens >= self.policy.threshold_tokens
    }

    /// Adopt a usable provider window and retain the same recovery verdict.
    /// A sub-minimum report is rejected before any latch can spend a probe.
    pub fn adopt_provider_context_limit(
        &mut self,
        error_message: &str,
        request_tokens: u64,
        now_monotonic: u64,
        now_wall: u64,
        admission: Option<&mut dyn FnMut() -> Admission>,
    ) -> ProviderWindowAdoption {
        let old_window = self.policy.context_window;
        let stated = parse_stated_window(error_message);
        if stated.is_some_and(|window| {
            window < MINIMUM_USABLE_CONTEXT_WINDOW && old_window >= MINIMUM_USABLE_CONTEXT_WINDOW
        }) {
            return ProviderWindowAdoption {
                policy: self.policy,
                decision: None,
                adopted_window: None,
                persist_window: false,
            };
        }
        let (policy, decision) = self.on_overflow(
            error_message,
            request_tokens,
            now_monotonic,
            now_wall,
            None,
            admission,
        );
        let adopted_window = (policy.context_window < old_window).then_some(policy.context_window);
        ProviderWindowAdoption {
            policy,
            decision: Some(decision),
            adopted_window,
            persist_window: adopted_window
                .is_some_and(|window| window >= MINIMUM_USABLE_CONTEXT_WINDOW),
        }
    }

    /// Decide how a no-op overflow pass defers and update only this session's
    /// deferral streak. Storage deferrals past the cap stop being benign.
    pub fn overflow_noop_deferral(
        &mut self,
        stamp: &SessionStamp,
        request_tokens: u64,
        reason: &BlockReason,
    ) -> Option<OverflowDeferral> {
        if !self.overflow_needs_pass(request_tokens) {
            return None;
        }
        if matches!(reason, BlockReason::Lock) {
            self.turn_state.note_overflow_deferral(stamp, false);
            return Some(OverflowDeferral::Lock);
        }
        if reason.is_self_clearing() {
            self.turn_state.note_overflow_deferral(stamp, false);
            return Some(OverflowDeferral::TransientBlock);
        }
        if matches!(reason, BlockReason::UnreadRows) {
            let previous = self.turn_state.deferral_streak(stamp);
            self.turn_state.note_overflow_deferral(stamp, true);
            return (previous < OVERFLOW_DEFERRAL_CAP).then_some(OverflowDeferral::TransientBlock);
        }
        self.turn_state.note_overflow_deferral(stamp, false);
        None
    }

    /// Record conversation progress in this session's turn state.
    pub fn note_overflow_progress(&mut self) {
        self.turn_state.note_overflow_progress();
    }

    fn verdict(
        &mut self,
        request_tokens: u64,
        trigger: CompactionTrigger,
        facts: &RequestFacts,
        now_monotonic: u64,
        now_wall: u64,
        post_truncation: bool,
        admission: Option<&mut dyn FnMut() -> Admission>,
    ) -> GuardDecision {
        self.last_prompt_tokens = request_tokens;
        if !self.policy.enabled {
            return GuardDecision::refused(DecisionReason::Disabled);
        }
        let overflow = trigger.is_overflow();
        let threshold_decides = if overflow {
            post_truncation
        } else {
            admission.is_none()
        };
        if threshold_decides && request_tokens < self.policy.threshold_tokens {
            return GuardDecision::refused(DecisionReason::BelowThreshold);
        }
        if let Some(reason) = facts.host_hold(overflow) {
            return match reason {
                DecisionReason::Latch(block) => GuardDecision::refused_latch(block),
                host => GuardDecision::refused(host),
            };
        }
        let Some(read_admission) = admission else {
            return self.evaluate_guard(overflow, now_monotonic, now_wall);
        };
        let reading = read_admission();
        if reading.allow {
            return GuardDecision::allowed();
        }
        reading.reason.map_or_else(
            || GuardDecision::refused(DecisionReason::BelowThreshold),
            GuardDecision::refused_latch,
        )
    }

    fn evaluate_guard(
        &mut self,
        overflow: bool,
        now_monotonic: u64,
        now_wall: u64,
    ) -> GuardDecision {
        if !overflow && self.guard_snapshot.summary_failure_cooldown_until > now_monotonic {
            let remaining = self
                .guard_snapshot
                .summary_failure_cooldown_until
                .saturating_sub(now_monotonic);
            return GuardDecision::refused_latch(BlockReason::Cooldown(remaining));
        }
        if self.guard_snapshot.structural_no_op_backoff_until > now_monotonic {
            let remaining = self
                .guard_snapshot
                .structural_no_op_backoff_until
                .saturating_sub(now_monotonic);
            return GuardDecision::refused_latch(BlockReason::StructuralBackoff(remaining));
        }
        if self.guard_snapshot.ineffective_count >= INEFFECTIVE_BREAKER_STRIKES {
            if overflow {
                self.guard_snapshot.ineffective_count = INEFFECTIVE_BREAKER_STRIKES - 1;
                self.guard_snapshot.anti_thrash_recovery_deadline = 0;
                return GuardDecision::probe_allowed();
            }
            let deadline = self.guard_snapshot.anti_thrash_recovery_deadline;
            let recovery_window = self.guard_snapshot.anti_thrash_recovery_seconds;
            if deadline == 0 || deadline.saturating_sub(now_wall) > recovery_window {
                let armed = now_wall.saturating_add(recovery_window);
                self.guard_snapshot.anti_thrash_recovery_deadline = armed;
                return GuardDecision::refused_latch(BlockReason::Ineffective);
            }
            if now_wall >= deadline {
                self.guard_snapshot.ineffective_count = 1;
                self.guard_snapshot.anti_thrash_recovery_deadline = 0;
                return GuardDecision::probe_allowed();
            }
            return GuardDecision {
                allow: false,
                remaining_seconds: deadline.saturating_sub(now_wall),
                reason: Some(DecisionReason::Latch(BlockReason::Ineffective)),
                probe_released: false,
            };
        }
        self.guard_snapshot.anti_thrash_recovery_deadline = 0;
        if self.guard_snapshot.refill_tripped && !overflow {
            return GuardDecision::refused_latch(BlockReason::RapidRefill);
        }
        GuardDecision::allowed()
    }
}

/// What the provider-overflow handler must do with a session verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowRecoveryAction {
    /// Run exactly one admitted overflow pass.
    RunPass,
    /// End with a typed compaction-disabled result and no pass.
    CompactionDisabled,
    /// Defer without running a pass or exhausting the session.
    Defer,
    /// End recovery as exhausted without running a pass.
    Exhausted,
}

/// Translate the sole session verdict into the overflow handler's action.
#[must_use]
pub fn overflow_recovery_action(decision: &GuardDecision) -> OverflowRecoveryAction {
    if decision.allow {
        return OverflowRecoveryAction::RunPass;
    }
    match &decision.reason {
        Some(DecisionReason::Disabled) => OverflowRecoveryAction::CompactionDisabled,
        Some(DecisionReason::Latch(reason))
            if reason.is_transient() || matches!(reason, BlockReason::Lock) =>
        {
            OverflowRecoveryAction::Defer
        }
        Some(
            DecisionReason::BelowThreshold
            | DecisionReason::AttemptsExhausted
            | DecisionReason::ReviewForkPending
            | DecisionReason::AwaitingRealUsage
            | DecisionReason::InsufficientProgress
            | DecisionReason::DeferToRealUsage
            | DecisionReason::HostOwnsCompaction
            | DecisionReason::TurnGuardPaused
            | DecisionReason::Latch(_),
        )
        | None => OverflowRecoveryAction::Exhausted,
    }
}

/// Optional engine capabilities used for one admission reading.
pub trait EngineAdmission {
    /// Ask the single `should_compress` capability, optionally past cooldowns.
    fn should_compress(&mut self, request_tokens: u64, ignore_cooldown: bool) -> bool;

    /// Ask the independent reasoned-admission capability when it exists.
    fn reasoned_admission(
        &mut self,
        _request_tokens: u64,
        _ignore_cooldown: bool,
    ) -> Option<Admission> {
        None
    }
}

/// Read each declared engine capability at most once, preserving block reasons.
pub fn read_engine_admission<E: EngineAdmission>(
    engine: &mut E,
    request_tokens: u64,
    overflow: bool,
) -> Admission {
    if overflow {
        if let Some(reading) = engine.reasoned_admission(request_tokens, true) {
            return reading;
        }
        return Admission::new(engine.should_compress(request_tokens, true), None);
    }
    if engine.should_compress(request_tokens, false) {
        return Admission::allowed();
    }
    let reason = engine
        .reasoned_admission(request_tokens, false)
        .and_then(|reading| reading.reason);
    Admission::new(false, reason)
}

/// Pick a timeout prompt using only the cached-prompt capability.
/// The rebuild is lazy; failure or absence of a rebuilt prompt uses the raw one.
#[must_use]
pub fn timeout_fallback_prompt(
    cached_prompt: Option<&str>,
    raw_system_prompt: &str,
    rebuild: impl FnOnce() -> Option<String>,
) -> String {
    if let Some(cached) = cached_prompt.filter(|cached| !cached.is_empty()) {
        return cached.to_owned();
    }
    rebuild().unwrap_or_else(|| raw_system_prompt.to_owned())
}

/// Minimal message identity needed to mirror persisted markers safely.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeMessage {
    /// Stable scoped message identity.
    pub uid: String,
    /// Message content used to disambiguate repeated rows.
    pub content: String,
    /// Whether the durable store has already persisted this row.
    pub persisted: bool,
}

impl RuntimeMessage {
    /// Construct an unpersisted runtime message.
    #[must_use]
    pub fn new(uid: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            uid: uid.into(),
            content: content.into(),
            persisted: false,
        }
    }
}

fn sync_persisted_markers(published: &[RuntimeMessage], target: &mut [RuntimeMessage]) {
    for source in published {
        if !source.persisted {
            continue;
        }
        for row in target.iter_mut() {
            if row.uid == source.uid && row.content == source.content {
                row.persisted = true;
            }
        }
    }
}

/// Mirror persisted marks onto both live lists without requiring gateway roles.
pub fn mirror_persisted_markers(
    published: &[RuntimeMessage],
    live: &mut [RuntimeMessage],
    separate_session: &mut [RuntimeMessage],
) {
    sync_persisted_markers(published, live);
    sync_persisted_markers(published, separate_session);
}

/// Attempt telemetry published by an engine after compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionTelemetry<'a> {
    /// Attempt id correlated by the host.
    pub attempt_id: Option<&'a str>,
    /// Stable failure class reported by the engine.
    pub failure_class: Option<&'a str>,
}

/// Independent summary-abort capabilities published by any engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SummaryFailureCapabilities<'a> {
    /// The last compression pass aborted.
    pub compress_aborted: bool,
    /// The abort came from the summary server.
    pub summary_server_failure: bool,
    /// Optional correlated attempt telemetry.
    pub telemetry: Option<CompressionTelemetry<'a>>,
}

/// Whether this pass aborted on a summary-server failure.
/// Each flag is checked once; correlated mode requires matching telemetry.
#[must_use]
pub fn summary_server_failure_aborted(
    capabilities: SummaryFailureCapabilities<'_>,
    current_attempt_id: Option<&str>,
    correlated_only: bool,
) -> bool {
    if !capabilities.compress_aborted || !capabilities.summary_server_failure {
        return false;
    }
    if let (Some(current), Some(telemetry)) = (current_attempt_id, capabilities.telemetry) {
        return telemetry.attempt_id == Some(current)
            && telemetry.failure_class == Some("summary_server_failure");
    }
    !correlated_only
}

/// Parse a token window explicitly anchored by provider overflow wording.
/// Unrelated request sizes, character caps, byte caps, and message-count limits
/// are ignored. Only the parser's supported sanity band is returned.
#[must_use]
pub fn parse_stated_window(error_message: &str) -> Option<u64> {
    const ANCHORS: [&str; 11] = [
        "n_ctx",
        "max_model_len",
        "maximum model length",
        "maximum context length",
        "max context length",
        "context limit",
        "context window",
        "supports up to",
        "maximum input length",
        "max_seq_len",
        "context length",
    ];
    let lower = error_message.to_lowercase();
    if lower.contains("'messages': array too long")
        || lower.contains("'input': array too long")
        || lower.contains("plus max_tokens")
    {
        return None;
    }
    for anchor in ANCHORS {
        let mut remainder = lower.as_str();
        while let Some(index) = remainder.find(anchor) {
            let tail = &remainder[index + anchor.len()..];
            if let Some(window) = window_number_after_anchor(tail) {
                return Some(window);
            }
            remainder = tail;
        }
    }
    None
}

fn window_number_after_anchor(tail: &str) -> Option<u64> {
    let start = tail.find(|character: char| character.is_ascii_digit())?;
    if start > 40 {
        return None;
    }
    let digits: String = tail[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    if digits.len() < 4 {
        return None;
    }
    let suffix = tail[start + digits.len()..].trim_start();
    if suffix.starts_with("char") || suffix.starts_with("byte") {
        return None;
    }
    let window = digits.parse::<u64>().ok()?;
    (1_024..=10_000_000).contains(&window).then_some(window)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const NOW_MONOTONIC: u64 = 1_000_000;
    const NOW_WALL: u64 = 1_700_000_000;

    fn session(window: u64, threshold: u64, enabled: bool) -> CompactionSession {
        CompactionSession::new(CompactionPolicy::new(window, threshold).with_enabled(enabled))
    }

    fn allowed_reading(calls: &mut usize) -> impl FnMut() -> Admission + '_ {
        move || {
            *calls += 1;
            Admission::allowed()
        }
    }

    #[test]
    fn before_request_stops_before_latches_for_disabled_threshold_and_host_holds() {
        let mut disabled = session(100_000, 50_000, false);
        let mut calls = 0;
        let decision = disabled.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert_eq!(decision.reason, Some(DecisionReason::Disabled));
        assert!(!decision.allow);
        assert_eq!(calls, 0);

        let mut below = session(100_000, 50_000, true);
        let decision = below.before_request(
            49_999,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(decision.reason, Some(DecisionReason::BelowThreshold));
        assert_eq!(calls, 0);

        let mut overflow_below = session(100_000, 50_000, true);
        let decision = overflow_below.before_request(
            49_999,
            CompactionTrigger::Overflow,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert_eq!(decision.reason, Some(DecisionReason::BelowThreshold));
        assert_eq!(calls, 0);

        let holds = [
            (
                RequestFacts {
                    attempts_remaining: Some(0),
                    ..RequestFacts::default()
                },
                DecisionReason::AttemptsExhausted,
            ),
            (
                RequestFacts {
                    attempts_remaining: Some(-2),
                    ..RequestFacts::default()
                },
                DecisionReason::AttemptsExhausted,
            ),
            (
                RequestFacts {
                    review_fork_pending: true,
                    ..RequestFacts::default()
                },
                DecisionReason::ReviewForkPending,
            ),
            (
                RequestFacts {
                    awaiting_real_usage: true,
                    ..RequestFacts::default()
                },
                DecisionReason::AwaitingRealUsage,
            ),
            (
                RequestFacts {
                    preflight_blocked: true,
                    ..RequestFacts::default()
                },
                DecisionReason::InsufficientProgress,
            ),
            (
                RequestFacts {
                    defer_to_real_usage: true,
                    ..RequestFacts::default()
                },
                DecisionReason::DeferToRealUsage,
            ),
            (
                RequestFacts {
                    host_owns_compaction: true,
                    ..RequestFacts::default()
                },
                DecisionReason::HostOwnsCompaction,
            ),
            (
                RequestFacts {
                    turn_guard_paused: true,
                    ..RequestFacts::default()
                },
                DecisionReason::TurnGuardPaused,
            ),
        ];
        for (facts, expected) in holds {
            let mut held = session(100_000, 50_000, true);
            let decision = held.before_request(
                60_000,
                CompactionTrigger::PreApi,
                &facts,
                NOW_MONOTONIC,
                NOW_WALL,
                Some(&mut allowed_reading(&mut calls)),
            );
            assert_eq!(decision.reason, Some(expected));
            assert!(!is_latch_block(&decision));
            assert_eq!(calls, 0);
        }
    }

    #[test]
    fn host_cooldown_is_a_latch_and_precedes_attempt_budget_only_on_overflow() {
        let facts = RequestFacts {
            attempts_remaining: Some(0),
            summary_cooldown: Some(120),
            ..RequestFacts::default()
        };
        let mut elective = session(100_000, 50_000, true);
        let decision = elective.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &facts,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(decision.reason, Some(DecisionReason::AttemptsExhausted));
        assert!(!is_latch_block(&decision));

        let mut overflow = session(100_000, 50_000, true);
        let decision = overflow.before_request(
            60_000,
            CompactionTrigger::Overflow,
            &facts,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(
            decision.reason,
            Some(DecisionReason::Latch(BlockReason::Cooldown(120)))
        );
        assert_eq!(decision.remaining_seconds, 120);
        assert!(is_latch_block(&decision));
    }

    #[test]
    fn external_admission_is_read_exactly_once_and_replaces_local_latches() {
        let mut allowed = session(100_000, 50_000, true);
        allowed.set_guard_snapshot(GuardSnapshot {
            structural_no_op_backoff_until: NOW_MONOTONIC + 300,
            ..GuardSnapshot::default()
        });
        let mut calls = 0;
        let decision = allowed.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert!(decision.allow);
        assert_eq!(calls, 1);

        let mut denied = session(100_000, 50_000, true);
        let mut read = || Admission::new(false, None);
        let decision = denied.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut read),
        );
        assert_eq!(decision.reason, Some(DecisionReason::BelowThreshold));
        assert!(!is_latch_block(&decision));

        let mut reasoned = session(100_000, 50_000, true);
        let mut read = || Admission::refused(BlockReason::StructuralBackoff(60));
        let decision = reasoned.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut read),
        );
        assert_eq!(
            decision.reason,
            Some(DecisionReason::Latch(BlockReason::StructuralBackoff(60)))
        );
        assert!(is_latch_block(&decision));

        let mut plugin_threshold = session(100_000, 50_000, true);
        let mut calls = 0;
        let decision = plugin_threshold.before_request(
            10,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert!(decision.allow);
        assert_eq!(calls, 1);
    }

    #[test]
    fn overflow_recheck_ignores_every_elective_hold() {
        let facts = RequestFacts {
            attempts_remaining: Some(2),
            summary_cooldown: None,
            review_fork_pending: true,
            preflight_blocked: true,
            defer_to_real_usage: true,
            awaiting_real_usage: true,
            host_owns_compaction: true,
            turn_guard_paused: true,
        };
        let bare = RequestFacts {
            attempts_remaining: Some(2),
            ..RequestFacts::default()
        };
        let mut held = session(100_000, 50_000, true);
        let mut bare_session = session(100_000, 50_000, true);
        let held_decision = held.before_request(
            50_000,
            CompactionTrigger::Overflow,
            &facts,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        let bare_decision = bare_session.before_request(
            50_000,
            CompactionTrigger::Overflow,
            &bare,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(held_decision, bare_decision);
        assert!(held_decision.allow);
    }

    #[test]
    fn local_latches_follow_trigger_class_and_mutate_only_at_decision_time() {
        for (cooldown, backoff, refill) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            for trigger in [CompactionTrigger::PreApi, CompactionTrigger::Overflow] {
                let mut session = session(100_000, 50_000, true);
                session.set_guard_snapshot(GuardSnapshot {
                    summary_failure_cooldown_until: if cooldown { NOW_MONOTONIC + 300 } else { 0 },
                    structural_no_op_backoff_until: if backoff { NOW_MONOTONIC + 300 } else { 0 },
                    refill_tripped: refill,
                    ..GuardSnapshot::default()
                });
                let decision = session.before_request(
                    60_000,
                    trigger,
                    &RequestFacts::default(),
                    NOW_MONOTONIC,
                    NOW_WALL,
                    None,
                );
                let blocked = backoff || ((cooldown || refill) && !trigger.is_overflow());
                assert_eq!(decision.allow, !blocked);
                assert_eq!(is_latch_block(&decision), blocked);
            }
        }

        let mut below = session(100_000, 50_000, true);
        let latched = GuardSnapshot {
            ineffective_count: 2,
            anti_thrash_recovery_deadline: NOW_WALL + 600,
            ..GuardSnapshot::default()
        };
        below.set_guard_snapshot(latched);
        let decision = below.before_request(
            1,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(decision.reason, Some(DecisionReason::BelowThreshold));
        assert_eq!(*below.guard_snapshot(), latched);
    }

    #[test]
    fn ineffective_breaker_arms_recovers_and_spends_one_overflow_probe() {
        let mut elective = session(100_000, 50_000, true);
        elective.set_guard_snapshot(GuardSnapshot {
            ineffective_count: 2,
            ..GuardSnapshot::default()
        });
        let first = elective.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(
            first.reason,
            Some(DecisionReason::Latch(BlockReason::Ineffective))
        );
        assert_eq!(
            elective.guard_snapshot().anti_thrash_recovery_deadline,
            NOW_WALL + DEFAULT_RECOVERY_SECONDS
        );
        let recovered = elective.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL + DEFAULT_RECOVERY_SECONDS,
            None,
        );
        assert!(recovered.allow);
        assert!(recovered.probe_released);
        assert_eq!(elective.guard_snapshot().ineffective_count, 1);

        let mut overflow = session(100_000, 50_000, true);
        overflow.set_guard_snapshot(GuardSnapshot {
            ineffective_count: 2,
            anti_thrash_recovery_deadline: NOW_WALL + 600,
            ..GuardSnapshot::default()
        });
        let probe = overflow.before_request(
            60_000,
            CompactionTrigger::Overflow,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert!(probe.allow);
        assert!(probe.probe_released);
        assert_eq!(overflow.guard_snapshot().ineffective_count, 1);
        assert_eq!(overflow.guard_snapshot().anti_thrash_recovery_deadline, 0);
    }

    #[test]
    fn overflow_clamps_to_smallest_window_and_uses_explicit_request_tokens() {
        let cases = [
            (1_000_000, Some(800_000), Some(200_000), 200_000),
            (1_000_000, None, Some(200_000), 200_000),
            (1_000_000, Some(200_000), Some(800_000), 200_000),
            (100_000, Some(900_000), Some(2_000_000), 100_000),
            (100_000, None, None, 100_000),
        ];
        for (window, in_error, stated, expected) in cases {
            let mut session = session(window, window / 2, true);
            let error = in_error.map_or_else(
                || "context exceeded".to_owned(),
                |limit| format!("This model's maximum context length is {limit} tokens."),
            );
            let (policy, decision) =
                session.on_overflow(&error, window + 1, NOW_MONOTONIC, NOW_WALL, stated, None);
            assert_eq!(policy.context_window, expected);
            assert!(policy.context_window <= window);
            assert!(policy.threshold_tokens <= policy.context_window);
            assert!(decision.allow);
            assert_eq!(session.last_prompt_tokens(), window + 1);
        }
    }

    #[test]
    fn tiny_confirmed_windows_neither_underflow_nor_grow_the_threshold() {
        for confirmed in [1, 2, 15, 100, 1_023, 1_024, 8_192] {
            let policy = CompactionPolicy {
                input_window: 100,
                ..CompactionPolicy::new(128, 90)
            };
            let mut session = CompactionSession::new(policy);
            let (clamped, decision) = session.on_overflow(
                "context exceeded",
                300_000,
                NOW_MONOTONIC,
                NOW_WALL,
                Some(confirmed),
                None,
            );
            assert_eq!(clamped.context_window, 128.min(confirmed));
            assert!(clamped.threshold_tokens <= clamped.context_window);
            assert!(clamped.input_window <= clamped.context_window);
            assert!(decision.allow);
        }
    }

    #[test]
    fn disabled_overflow_is_lazy_and_never_spends_the_breaker_probe() {
        let mut session = session(100_000, 50_000, false);
        session.set_guard_snapshot(GuardSnapshot {
            ineffective_count: 2,
            anti_thrash_recovery_deadline: NOW_WALL + 600,
            ..GuardSnapshot::default()
        });
        let before = *session.guard_snapshot();
        let mut calls = 0;
        let (policy, decision) = session.on_overflow(
            "context exceeded",
            1_000_000,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert_eq!(policy.context_window, 100_000);
        assert_eq!(decision.reason, Some(DecisionReason::Disabled));
        assert_eq!(calls, 0);
        assert_eq!(*session.guard_snapshot(), before);
    }

    #[test]
    fn overflow_needs_pass_is_threshold_only_and_does_not_touch_latches() {
        for (tokens, expected) in [(0, false), (49_999, false), (50_000, true), (600_000, true)] {
            for enabled in [false, true] {
                let mut session = session(100_000, 50_000, enabled);
                let latched = GuardSnapshot {
                    ineffective_count: 3,
                    structural_no_op_backoff_until: NOW_MONOTONIC + 60,
                    ..GuardSnapshot::default()
                };
                session.set_guard_snapshot(latched);
                assert_eq!(session.overflow_needs_pass(tokens), expected);
                assert_eq!(*session.guard_snapshot(), latched);
            }
        }
    }

    #[test]
    fn route_plan_trigger_is_used_directly_for_declared_windows() {
        for (declared, expected) in [(0, 0), (4_096, 4_096), (8_192, 8_192), (24_000, 8_192)] {
            let plan = RouteCompactionPlan::from_declared(8_192, declared);
            assert_eq!(plan.context_window, 8_192);
            assert_eq!(plan.threshold_tokens, expected);
            let session = CompactionSession::from_route_plan(plan, true);
            assert_eq!(session.policy().context_window, 8_192);
            assert_eq!(session.policy().threshold_tokens, expected);
            for tokens in [0, 6_500, 8_191, 8_192, 9_000, 1_000_000] {
                assert_eq!(session.overflow_needs_pass(tokens), tokens >= expected);
            }
        }
        let direct = CompactionSession::from_declared_window(400_000, 900_000, true);
        assert_eq!(direct.policy().context_window, 400_000);
        assert_eq!(direct.policy().threshold_tokens, 400_000);
    }

    #[test]
    fn owned_session_rebase_preserves_latches_but_sessions_are_isolated() {
        let plan = RouteCompactionPlan::from_declared(100_000, 60_000);
        let mut first = CompactionSession::from_route_plan(plan, true);
        let mut second = CompactionSession::from_route_plan(plan, true);
        first.set_guard_snapshot(GuardSnapshot {
            structural_no_op_backoff_until: NOW_MONOTONIC + 300,
            ..GuardSnapshot::default()
        });
        let stamp = SessionStamp::new("chat", 1);
        assert_eq!(
            first.overflow_noop_deferral(&stamp, 60_000, &BlockReason::UnreadRows),
            Some(OverflowDeferral::TransientBlock)
        );
        assert_eq!(first.turn_state().deferral_streak(&stamp), 1);
        assert_eq!(second.turn_state().deferral_streak(&stamp), 0);

        let decision = second.before_request(
            60_000,
            CompactionTrigger::PreApi,
            &RequestFacts::default(),
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert!(decision.allow);
        second.sync_route_plan(RouteCompactionPlan::from_declared(90_000, 90_000), false);
        assert_eq!(second.policy().threshold_tokens, 90_000);
        assert!(!second.policy().enabled);
        assert_eq!(first.policy().threshold_tokens, 60_000);
        assert_eq!(
            first.guard_snapshot().structural_no_op_backoff_until,
            NOW_MONOTONIC + 300
        );
    }

    #[test]
    fn overflow_handler_acts_on_verdict_without_running_refused_passes() {
        for state in ["admitted", "disabled", "backoff", "breaker_probe"] {
            let mut session = session(64_000, 32_000, state != "disabled");
            session.set_guard_snapshot(GuardSnapshot {
                structural_no_op_backoff_until: if state == "backoff" {
                    NOW_MONOTONIC + 3_600
                } else {
                    0
                },
                ineffective_count: if state == "breaker_probe" { 2 } else { 0 },
                anti_thrash_recovery_deadline: if state == "breaker_probe" {
                    NOW_WALL + 3_600
                } else {
                    0
                },
                ..GuardSnapshot::default()
            });
            let (_, decision) = session.on_overflow(
                "Request rejected: context length exceeded.",
                64_001,
                NOW_MONOTONIC,
                NOW_WALL,
                None,
                None,
            );
            let action = overflow_recovery_action(&decision);
            let mut passes = 0;
            if action == OverflowRecoveryAction::RunPass {
                passes += 1;
            }
            match state {
                "admitted" | "breaker_probe" => {
                    assert_eq!(action, OverflowRecoveryAction::RunPass);
                    assert_eq!(passes, 1);
                }
                "disabled" => {
                    assert_eq!(action, OverflowRecoveryAction::CompactionDisabled);
                    assert_eq!(passes, 0);
                }
                "backoff" => {
                    assert_eq!(action, OverflowRecoveryAction::Defer);
                    assert_eq!(passes, 0);
                }
                _ => unreachable!(),
            }
        }

        let mut fatal = session(64_000, 32_000, true);
        let mut read = || Admission::refused(BlockReason::Other("fatal".to_owned()));
        let (_, decision) = fatal.on_overflow(
            "context exceeded",
            64_001,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
            Some(&mut read),
        );
        assert_eq!(
            overflow_recovery_action(&decision),
            OverflowRecoveryAction::Exhausted
        );
    }

    #[test]
    fn long_context_tier_is_clamped_through_the_session_never_grown() {
        for window in [32_000, 200_000, 1_000_000] {
            let mut session = session(window, window / 2, true);
            let (policy, decision) = session.on_overflow(
                "Extra usage is required for long context requests",
                window + 1,
                NOW_MONOTONIC,
                NOW_WALL,
                Some(200_000),
                None,
            );
            assert_eq!(policy.context_window, window.min(200_000));
            assert!(decision.allow);
        }
    }

    #[derive(Default)]
    struct FakeEngine {
        should_calls: usize,
        info_calls: usize,
        should_allow: bool,
        info: Option<Admission>,
        last_ignore_cooldown: Option<bool>,
    }

    impl EngineAdmission for FakeEngine {
        fn should_compress(&mut self, _request_tokens: u64, ignore_cooldown: bool) -> bool {
            self.should_calls += 1;
            self.last_ignore_cooldown = Some(ignore_cooldown);
            self.should_allow
        }

        fn reasoned_admission(
            &mut self,
            _request_tokens: u64,
            ignore_cooldown: bool,
        ) -> Option<Admission> {
            self.info_calls += 1;
            self.last_ignore_cooldown = Some(ignore_cooldown);
            self.info.clone()
        }
    }

    #[test]
    fn optional_engine_capabilities_are_checked_one_by_one() {
        let mut narrow = FakeEngine {
            should_allow: true,
            info: Some(Admission::allowed()),
            ..FakeEngine::default()
        };
        let reading = read_engine_admission(&mut narrow, 60_000, true);
        assert_eq!(reading, Admission::allowed());
        assert_eq!(narrow.should_calls, 0);
        assert_eq!(narrow.info_calls, 1);
        assert_eq!(narrow.last_ignore_cooldown, Some(true));

        let mut reasoned = FakeEngine {
            info: Some(Admission::refused(BlockReason::StructuralBackoff(60))),
            ..FakeEngine::default()
        };
        let reading = read_engine_admission(&mut reasoned, 60_000, false);
        assert_eq!(reading.reason, Some(BlockReason::StructuralBackoff(60)));
        assert_eq!(reasoned.should_calls, 1);
        assert_eq!(reasoned.info_calls, 1);
        assert_eq!(reasoned.last_ignore_cooldown, Some(false));

        let mut should_only = FakeEngine {
            should_allow: true,
            ..FakeEngine::default()
        };
        assert!(read_engine_admission(&mut should_only, 60_000, true).allow);
        assert_eq!(should_only.should_calls, 1);
        assert_eq!(should_only.info_calls, 1);
        assert_eq!(should_only.last_ignore_cooldown, Some(true));
    }

    #[test]
    fn disabled_engine_verdict_does_not_invoke_any_engine_capability() {
        let mut session = session(100_000, 50_000, false);
        let mut engine = FakeEngine {
            info: Some(Admission::refused(BlockReason::Ineffective)),
            ..FakeEngine::default()
        };
        let mut read = || read_engine_admission(&mut engine, 1_000_000, true);
        let (_, decision) = session.on_overflow(
            "context exceeded",
            1_000_000,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
            Some(&mut read),
        );
        assert_eq!(decision.reason, Some(DecisionReason::Disabled));
        assert_eq!(engine.should_calls, 0);
        assert_eq!(engine.info_calls, 0);
    }

    #[test]
    fn summary_failure_capabilities_require_correlated_telemetry_when_asked() {
        let capabilities = SummaryFailureCapabilities {
            compress_aborted: true,
            summary_server_failure: true,
            telemetry: Some(CompressionTelemetry {
                attempt_id: Some("a1"),
                failure_class: Some("summary_server_failure"),
            }),
        };
        assert!(summary_server_failure_aborted(
            capabilities,
            Some("a1"),
            true
        ));
        assert!(!summary_server_failure_aborted(
            capabilities,
            Some("a2"),
            true
        ));
        assert!(!summary_server_failure_aborted(capabilities, None, true));
        assert!(summary_server_failure_aborted(capabilities, None, false));

        let not_aborted = SummaryFailureCapabilities {
            compress_aborted: false,
            summary_server_failure: true,
            telemetry: capabilities.telemetry,
        };
        assert!(!summary_server_failure_aborted(
            not_aborted,
            Some("a1"),
            false
        ));
    }

    #[test]
    fn skipped_pass_keeps_cached_prompt_and_rebuild_is_lazy() {
        let builds = Cell::new(0);
        let prompt = timeout_fallback_prompt(Some("FROZEN PROMPT"), "raw system", || {
            builds.set(builds.get() + 1);
            Some("rebuilt".to_owned())
        });
        assert_eq!(prompt, "FROZEN PROMPT");
        assert_eq!(builds.get(), 0);

        let prompt = timeout_fallback_prompt(None, "raw system", || {
            builds.set(builds.get() + 1);
            Some("rebuilt".to_owned())
        });
        assert_eq!(prompt, "rebuilt");
        assert_eq!(builds.get(), 1);

        let prompt = timeout_fallback_prompt(Some(""), "raw system", || None);
        assert_eq!(prompt, "raw system");
    }

    #[test]
    fn persisted_marks_reach_adopted_and_separate_session_lists() {
        let published = vec![RuntimeMessage {
            uid: "uid-1".to_owned(),
            content: "keep once".to_owned(),
            persisted: true,
        }];
        let mut adopted = vec![
            RuntimeMessage::new("uid-1", "keep once"),
            RuntimeMessage::new("uid-2", "other"),
        ];
        let mut separate = vec![RuntimeMessage::new("uid-1", "keep once")];
        mirror_persisted_markers(&published, &mut adopted, &mut separate);
        assert!(adopted[0].persisted);
        assert!(!adopted[1].persisted);
        assert!(separate[0].persisted);
    }

    #[test]
    fn consecutive_storage_deferrals_stop_after_the_cap() {
        let mut session = session(100_000, 50_000, true);
        let stamp = SessionStamp::new("storage-streak", 1);
        for expected in 1..=OVERFLOW_DEFERRAL_CAP {
            assert_eq!(
                session.overflow_noop_deferral(&stamp, 50_001, &BlockReason::UnreadRows),
                Some(OverflowDeferral::TransientBlock)
            );
            assert_eq!(session.turn_state().deferral_streak(&stamp), expected);
        }
        assert_eq!(
            session.overflow_noop_deferral(&stamp, 50_001, &BlockReason::UnreadRows),
            None
        );
        assert_eq!(
            session.turn_state().deferral_streak(&stamp),
            OVERFLOW_DEFERRAL_CAP + 1
        );
        assert_eq!(
            session.overflow_noop_deferral(&stamp, 1, &BlockReason::UnreadRows),
            None
        );
    }

    #[test]
    fn turn_state_tracks_progress_locks_and_session_reset_epochs() {
        let mut session = session(100_000, 50_000, true);
        let original = SessionStamp::new("same-chat", 1);
        let resumed = SessionStamp::new("same-chat", 2);
        assert_eq!(original.id(), "same-chat");
        assert_eq!(resumed.epoch(), 2);
        assert_eq!(
            session.overflow_noop_deferral(&original, 50_001, &BlockReason::UnreadRows),
            Some(OverflowDeferral::TransientBlock)
        );
        assert_eq!(session.turn_state().deferral_streak(&resumed), 0);
        assert_eq!(
            session.overflow_noop_deferral(&original, 50_001, &BlockReason::Lock),
            Some(OverflowDeferral::Lock)
        );
        assert_eq!(session.turn_state().deferral_streak(&original), 0);
        session.overflow_noop_deferral(&original, 50_001, &BlockReason::UnreadRows);
        session.note_overflow_progress();
        assert_eq!(session.turn_state().deferral_streak(&original), 0);
        assert_eq!(
            session.overflow_noop_deferral(&resumed, 50_001, &BlockReason::UnreadRows),
            Some(OverflowDeferral::TransientBlock)
        );
        assert_eq!(session.turn_state().deferral_streak(&original), 0);
        assert_eq!(session.turn_state().deferral_streak(&resumed), 1);
    }

    #[test]
    fn attempt_budget_and_cooldown_resend_are_consumed_safely() {
        let mut state = CompactionTurnState::new();
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.count_attempt(), 1);
        assert_eq!(state.count_attempt(), 2);
        assert_eq!(state.attempts(), 2);
        assert_eq!(state.attempts_remaining(3), 1);
        assert_eq!(state.refund_attempt(), 1);
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.refund_attempt(), 0);
        assert_eq!(state.attempts_remaining(0), 0);

        let stamp = SessionStamp::new("chat", 4);
        let other = SessionStamp::new("chat", 5);
        state.record_cooldown_resend(&stamp, 100_000, NOW_MONOTONIC + 30);
        assert!(state.take_cooldown_resend(&other, NOW_MONOTONIC).is_none());
        assert!(state.take_cooldown_resend(&stamp, NOW_MONOTONIC).is_none());

        state.record_cooldown_resend(&stamp, 100_000, NOW_MONOTONIC + 30);
        let taken = state.take_cooldown_resend(&stamp, NOW_MONOTONIC + 29);
        assert_eq!(taken.as_ref().map(|record| record.window), Some(100_000));
        assert!(state.take_cooldown_resend(&stamp, NOW_MONOTONIC).is_none());

        state.record_cooldown_resend(&stamp, 100_000, NOW_MONOTONIC + 30);
        assert!(
            state
                .take_cooldown_resend(&stamp, NOW_MONOTONIC + 30)
                .is_none()
        );
    }

    #[test]
    fn provider_window_adoption_honours_minimum_and_pinned_small_windows() {
        let error = "The number of tokens to keep is greater than the context length \
                     (n_keep: 999999 >= n_ctx: 8192)";
        let mut normal = session(262_144, 131_072, true);
        let mut calls = 0;
        let adoption = normal.adopt_provider_context_limit(
            error,
            300_000,
            NOW_MONOTONIC,
            NOW_WALL,
            Some(&mut allowed_reading(&mut calls)),
        );
        assert_eq!(adoption.adopted_window, None);
        assert!(adoption.decision.is_none());
        assert!(!adoption.persist_window);
        assert_eq!(adoption.policy.context_window, 262_144);
        assert_eq!(calls, 0);

        let mut pinned = session(32_768, 16_384, true);
        let pinned_error = "context (n_ctx: 16384)";
        let adoption = pinned.adopt_provider_context_limit(
            pinned_error,
            300_000,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(adoption.adopted_window, Some(16_384));
        assert!(!adoption.persist_window);
        assert!(adoption.decision.is_some_and(|decision| decision.allow));
        assert_eq!(pinned.last_prompt_tokens(), 300_000);

        let mut usable = session(262_144, 131_072, true);
        let adoption = usable.adopt_provider_context_limit(
            "context (n_ctx: 64000)",
            300_000,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
        );
        assert_eq!(adoption.adopted_window, Some(64_000));
        assert!(adoption.persist_window);
    }

    #[test]
    fn stated_window_parser_rejects_unrelated_sizes_and_non_token_caps() {
        assert_eq!(
            parse_stated_window("This model's maximum context length is 65536 tokens."),
            Some(65_536)
        );
        assert_eq!(parse_stated_window("context (n_ctx: 8192)"), Some(8_192));
        assert_eq!(
            parse_stated_window(
                "Your context length (90000 tokens) plus max_tokens (60000) exceeds capacity"
            ),
            None
        );
        assert_eq!(
            parse_stated_window("The input exceeds maximum input length 100000 characters"),
            None
        );
        assert_eq!(
            parse_stated_window(
                "This request exceeds the limit of 100000 bytes; the context window is unaffected"
            ),
            None
        );
        assert_eq!(
            parse_stated_window("'messages': array too long. Maximum length 2048"),
            None
        );
    }

    #[test]
    fn reset_clears_only_the_session_being_reset() {
        let mut first = session(100_000, 50_000, true);
        let second = session(100_000, 50_000, true);
        let stamp = SessionStamp::new("reset", 1);
        first.overflow_noop_deferral(&stamp, 60_000, &BlockReason::UnreadRows);
        first.set_guard_snapshot(GuardSnapshot {
            refill_tripped: true,
            ..GuardSnapshot::default()
        });
        first.rebase(CompactionPolicy::new(90_000, 45_000));
        let _ = first.on_overflow(
            "maximum context length is 64000",
            90_000,
            NOW_MONOTONIC,
            NOW_WALL,
            None,
            None,
        );
        assert_eq!(first.policy().context_window, 64_000);
        first.reset();
        assert_eq!(first.policy().context_window, 90_000);
        assert_eq!(*first.guard_snapshot(), GuardSnapshot::default());
        assert_eq!(first.turn_state().deferral_streak(&stamp), 0);
        assert_eq!(first.last_prompt_tokens(), 0);
        assert_eq!(second.policy().context_window, 100_000);
        assert_eq!(*second.guard_snapshot(), GuardSnapshot::default());
    }
}
