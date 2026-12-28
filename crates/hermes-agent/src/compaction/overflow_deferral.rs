//! Sole admission and overflow deferral: one owner for every automatic-compaction verdict.
//!
//! Upstream's pre-API gate, overflow recovery and usage ledger each re-derived "compact now,
//! defer, or skip" until the admission change made one verdict owner decide and one owner hold
//! the deferral run. This module ports both owners as pure state machines:
//!
//! - [`evaluate_compaction_decision`] is the single verdict every site reads. No verdict starts
//!   paid work in order to wait for it: [`CompactionAction::PrepareBg`] (send now while a
//!   background pass finishes) needs a pass already pending for the transcript, so a request
//!   that jumped over the threshold after tool results compacts inline
//!   ([`defer_for_running_prepared`] only joins a pass that is already running).
//! - [`OverflowDeferralState`] owns the `unread_rows` deferral run and the summary-cooldown
//!   resend record across the preflight gate, overflow recovery and the accepted-response ledger.
//!   The run belongs to the session *and* the session-state reset that counted it, so `/new`,
//!   `/resume` and `/branch` start a fresh run; only a committed compaction or an answered request
//!   ends it, and a pass that committed nothing leaves it standing.
//! - [`RepeatedReadGuard`] restarts the tool-loop repeated-read count only when the compacted
//!   text actually left the context ([`should_reset_repeated_reads`]).
//!
//! Pure: no I/O, no clocks. Every clock is an explicit argument.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use hermes_core::SessionId;

/// Consecutive overflow turns a block that does not lapse on its own may defer before it counts.
pub const OVERFLOW_DEFERRAL_CAP: u32 = 2;

/// Block reason of a pass that could not read the session's rows; re-armed every turn while it
/// holds.
pub const UNREAD_ROWS_REASON: &str = "unread_rows";

/// Signal of a pass that no-oped while another path held the compaction lock.
pub const LOCK_SIGNAL: &str = "lock";

/// What the caller does now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactionAction {
    /// Nothing to do.
    None,
    /// Splice a prepared summary into the request.
    SplicePrepared,
    /// Send now while an already pending background pass finishes.
    PrepareBg,
    /// Compact synchronously before the send.
    CompactSync,
    /// Hand the transcript to provider-owned compaction.
    NativeCompact,
    /// Another path holds the compaction lock; the turn is sent or retried without compaction.
    DeferLock,
    /// A latch holds the pass; the turn proceeds un-compacted.
    SkipGuard,
    /// An elective latch (summary cooldown, rapid refill) holds the pass.
    SkipCooldown,
}

impl CompactionAction {
    /// Stable telemetry value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::SplicePrepared => "splice_prepared",
            Self::PrepareBg => "prepare_bg",
            Self::CompactSync => "compact_sync",
            Self::NativeCompact => "native_compact",
            Self::DeferLock => "defer_lock",
            Self::SkipGuard => "skip_guard",
            Self::SkipCooldown => "skip_cooldown",
        }
    }
}

/// Compaction strategy the request is evaluated under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactionStrategy {
    /// Synchronous model compaction.
    Sync,
    /// Prepared background summaries.
    Prepared,
    /// Provider-owned compaction.
    Native,
}

/// Whether a block reason lapses on its own clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    /// A latch that lapses on its own, or a block re-armed every turn while its cause holds.
    Transient,
    /// A provider-confirmed breaker, or a reason no consumer can classify.
    Fatal,
}

/// Classify one block reason by its prefix; anything unrecognised is fatal.
///
/// The verdict owner treats a fatal block as proof the request cannot shrink, so a latch that
/// merely lapsed between two reads must never reach it as an invented label.
#[must_use]
pub fn block_kind(reason: &str) -> BlockKind {
    match reason_head(reason) {
        "cooldown" | "structural_backoff" | "rapid_refill" | "unread_rows" => BlockKind::Transient,
        _ => BlockKind::Fatal,
    }
}

/// Whether a block reason lapses on its own clock, and so may defer an overflow without limit.
#[must_use]
pub fn self_clearing(reason: &str) -> bool {
    matches!(
        reason_head(reason),
        "cooldown" | "structural_backoff" | "rapid_refill"
    )
}

/// Whether a block reason is an elective latch that an overflow bypasses.
fn elective_only(reason: &str) -> bool {
    matches!(reason_head(reason), "cooldown" | "rapid_refill")
}

fn reason_head(reason: &str) -> &str {
    reason.split_once(':').map_or(reason, |(head, _)| head)
}

/// Resolve a block reason read *after* the verdict.
///
/// The reason is read after the verdict; a latch that lapsed in between (a backoff expiring
/// between "is it blocked?" and "why?") names no reason and blocks nothing any more. It is read
/// as admitted instead of being reported as an unrecognised block, which the verdict owner must
/// treat as fatal and which would exhaust an overflow turn.
#[must_use]
pub fn settled_block_reason(reason: Option<&str>) -> Option<&str> {
    match reason {
        None => None,
        Some(reason) if !reason.is_empty() => Some(reason),
        Some(_) => Some("unknown"),
    }
}

/// The `cooldown:<s>` block reason for an active summary-failure cooldown, or `None` without one.
///
/// Only a cooldown that is actually reported yields a reason: a caller that knows of no cooldown
/// gets `None` and must not invent one, so an overflow left unshrunk with no signal and no
/// cooldown ends the turn exhausted instead of deferring on a reason nobody raised. A reported
/// remaining time that is negative or non-finite reads as `cooldown:0`, matching upstream's
/// coercion of anything that is not a usable number.
#[must_use]
pub fn cooldown_block_reason(remaining_seconds: Option<f64>) -> Option<String> {
    let seconds = remaining_seconds?;
    let seconds = if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    };
    Some(format!("cooldown:{seconds:.0}"))
}

/// The facts one automatic-compaction decision is made from; gathered by the caller, never
/// re-read.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompactionSnapshot {
    /// Request size in tokens.
    pub prompt_tokens: u64,
    /// Compaction threshold in tokens.
    pub threshold_tokens: u64,
    /// Model context window in tokens.
    pub context_window: u64,
    /// Strategy the request is evaluated under.
    pub strategy: CompactionStrategy,
    /// Whether prepared compaction is enabled.
    pub prepared_enabled: bool,
    /// Whether another path holds the compaction lock.
    pub lock_held: bool,
    /// Whether the request plus its output reserve fits the model window.
    pub turn_fits_window: bool,
    /// Whether a prepared summary (ready or running) matches this transcript.
    pub has_pending_prepared: bool,
    /// Whether the provider already rejected this request as too long.
    pub is_overflow: bool,
    /// Messages that arrived since the last completed pass.
    pub new_messages_since_last_compaction: u32,
    /// The rebuilt request's size after overflow recovery, when known.
    pub post_truncation_tokens: Option<u64>,
    /// Consecutive overflow turns already deferred on a block that does not lapse.
    pub overflow_deferrals: u32,
}

/// The latch owner's view for one decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CompactionGuard<'a> {
    /// Highest-priority active latch, or `None` when nothing blocks.
    pub block_reason: Option<&'a str>,
    /// Minimum new messages before an automatic pass; `0` disables the rule.
    pub min_new_messages: u32,
    /// Whether compression is enabled.
    pub enabled: bool,
}

impl Default for CompactionGuard<'_> {
    fn default() -> Self {
        Self {
            block_reason: None,
            min_new_messages: 0,
            enabled: true,
        }
    }
}

/// What the caller does now, and how the client must show it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionDecision {
    /// The action to take.
    pub action: CompactionAction,
    /// Stable reason for telemetry.
    pub reason: String,
    /// A temporary hold the turn survives; clients must not show it as a dropped reply.
    pub is_benign_deferral: bool,
    /// Size the request must get under: the threshold, or the window on overflow.
    pub budget_tokens: u64,
    /// Whether the no-op proves the request cannot shrink and may end the turn as exhausted.
    pub counts_as_exhaustion: bool,
}

/// The single automatic-compaction verdict for `snapshot` under `guard` (pure and
/// deterministic).
///
/// Invariants that hold by construction: a held lock is never proof the transcript cannot
/// compress (always [`CompactionAction::DeferLock`], never exhaustion); only the
/// provider-confirmed `ineffective` breaker or an unrecognised block is fatal; only a block
/// that does not lapse on its own (`unread_rows`) is bounded by [`OVERFLOW_DEFERRAL_CAP`]; and
/// `prepare_bg` is granted only for a pass already pending for this transcript.
#[must_use]
pub fn evaluate_compaction_decision(
    snapshot: &CompactionSnapshot,
    guard: &CompactionGuard<'_>,
) -> CompactionDecision {
    let overflow = snapshot.is_overflow;
    let budget = if overflow && snapshot.context_window > 0 {
        snapshot.context_window
    } else {
        snapshot.threshold_tokens
    };
    let verdict =
        |action: CompactionAction, reason: &str, benign: bool, exhausts: bool| CompactionDecision {
            action,
            reason: reason.to_owned(),
            is_benign_deferral: benign,
            budget_tokens: budget,
            counts_as_exhaustion: exhausts,
        };

    if !guard.enabled {
        return verdict(CompactionAction::None, "disabled", false, false);
    }
    if overflow {
        if let Some(post) = snapshot.post_truncation_tokens
            && post < snapshot.threshold_tokens
        {
            return verdict(
                CompactionAction::None,
                "fits_after_truncation",
                false,
                false,
            );
        }
    } else if snapshot.prompt_tokens < snapshot.threshold_tokens {
        return verdict(CompactionAction::None, "below_threshold", false, false);
    }
    if snapshot.lock_held {
        return verdict(
            CompactionAction::DeferLock,
            if snapshot.turn_fits_window {
                "lock_held"
            } else {
                "lock_held_over_window"
            },
            true,
            false,
        );
    }
    if let Some(reason) = guard.block_reason {
        if block_kind(reason) == BlockKind::Fatal {
            return verdict(
                CompactionAction::SkipGuard,
                reason,
                false,
                overflow && !snapshot.turn_fits_window,
            );
        }
        if overflow
            && !self_clearing(reason)
            && snapshot.overflow_deferrals >= OVERFLOW_DEFERRAL_CAP
        {
            return verdict(
                CompactionAction::SkipGuard,
                format!("{reason}:deferral_cap").as_str(),
                false,
                !snapshot.turn_fits_window,
            );
        }
        let action = if elective_only(reason) {
            CompactionAction::SkipCooldown
        } else {
            CompactionAction::SkipGuard
        };
        return verdict(action, reason, true, false);
    }
    if !overflow
        && guard.min_new_messages > 0
        && snapshot.new_messages_since_last_compaction < guard.min_new_messages
    {
        return verdict(
            CompactionAction::SkipCooldown,
            "too_few_new_messages",
            true,
            false,
        );
    }
    if snapshot.prepared_enabled && snapshot.has_pending_prepared {
        if snapshot.turn_fits_window && !overflow {
            return verdict(
                CompactionAction::PrepareBg,
                "prepared_pass_pending",
                true,
                false,
            );
        }
        return verdict(
            CompactionAction::SplicePrepared,
            if overflow { "overflow" } else { "over_window" },
            false,
            false,
        );
    }
    let reason = if overflow {
        "overflow"
    } else {
        "over_threshold"
    };
    if snapshot.strategy == CompactionStrategy::Native {
        return verdict(CompactionAction::NativeCompact, reason, false, false);
    }
    verdict(CompactionAction::CompactSync, reason, false, false)
}

/// Facts of one preflight (or post-tool) deferral check against a running prepared pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreparedPassFacts {
    /// Request size in tokens; `None` when unknown.
    pub request_tokens: Option<u64>,
    /// Output cap the next request will carry; `None` when unknown.
    pub output_reserve: Option<u64>,
    /// Model context window in tokens.
    pub context_window: u64,
    /// Compaction threshold in tokens.
    pub threshold_tokens: u64,
    /// Whether a non-empty session id binds this request.
    pub session_bound: bool,
    /// Whether a prepared pass for this transcript is already running.
    pub has_running_pass: bool,
    /// Whether the provider already rejected this request as too long.
    pub provider_overflow: bool,
}

/// A deferral to a running prepared pass: send now, let the pass finish.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreparedPassWait {
    /// Size the deferred request must stay under.
    pub budget_tokens: u64,
}

/// Defer synchronous compression while a matching prepared pass is *already* running and the
/// request fits the model window with its output reserve.
///
/// Only joins a pass that is already running: it never starts one. The facts go to the shared
/// verdict owner, which grants the wait (`prepare_bg`) only for a pass already pending, so a
/// request that jumped over the threshold after tool results with no pass running compacts now.
#[must_use]
pub fn defer_for_running_prepared(facts: &PreparedPassFacts) -> Option<PreparedPassWait> {
    if facts.provider_overflow || !facts.has_running_pass || !facts.session_bound {
        return None;
    }
    let (Some(request_tokens), Some(output_reserve)) = (facts.request_tokens, facts.output_reserve)
    else {
        return None;
    };
    let fits = facts.context_window > 0
        && request_tokens.saturating_add(output_reserve) < facts.context_window;
    let snapshot = CompactionSnapshot {
        prompt_tokens: request_tokens,
        threshold_tokens: facts.threshold_tokens,
        context_window: facts.context_window,
        strategy: CompactionStrategy::Prepared,
        prepared_enabled: true,
        lock_held: false,
        turn_fits_window: fits,
        // A running pass exists (checked above); it counts as pending only for a fitting request.
        has_pending_prepared: fits,
        is_overflow: false,
        new_messages_since_last_compaction: 0,
        post_truncation_tokens: None,
        overflow_deferrals: 0,
    };
    let decision = evaluate_compaction_decision(&snapshot, &CompactionGuard::default());
    (decision.action == CompactionAction::PrepareBg).then_some(PreparedPassWait {
        budget_tokens: decision.budget_tokens,
    })
}

/// The soft deferral a provider-proven overflow may end with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverflowDeferral {
    /// Another path held the compaction lock.
    Lock,
    /// A transient block held the pass: a latch, a cooldown, or a bounded run of `unread_rows`.
    TransientBlock,
}

impl OverflowDeferral {
    /// Stable reason string carried by the deferred turn result.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lock => LOCK_SIGNAL,
            Self::TransientBlock => "transient_block",
        }
    }
}

/// The pre-API gate's verdict for a provider-proven overflow turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverflowPreflight {
    /// Send the rebuilt request: it fits the window with its output reserve.
    Send,
    /// Defer the turn on a benign block; the turn's rows survive the deferral.
    Defer(OverflowDeferral),
    /// Nothing benign holds the pass and the request still does not fit: the turn ends
    /// exhausted.
    Exhaust,
}

/// Policy fields the overflow verdict needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OverflowPolicy {
    /// Compaction threshold in tokens.
    pub threshold_tokens: u64,
    /// Model context window in tokens.
    pub context_window: u64,
}

/// One provider-proven overflow turn's pre-API facts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverflowRequest<'a> {
    /// Request size in tokens.
    pub request_tokens: u64,
    /// Policy the verdict is evaluated under.
    pub policy: OverflowPolicy,
    /// Whether the rebuilt request fits the window with its output reserve.
    pub fits_window: bool,
    /// Why the pass left the rows unshrunk: the lock, or a block reason.
    pub signal: Option<&'a str>,
    /// Remaining summary-failure cooldown in seconds, when one holds.
    pub cooldown_remaining_seconds: Option<f64>,
    /// Monotonic clock, read once for this turn.
    pub now_monotonic: f64,
}

/// The session *and* the session-state reset that overflow bookkeeping was recorded in.
///
/// The id alone is not enough: switching to another chat and back (`/resume`) returns to the
/// same id, but every switch goes through a session-state reset, which advances the epoch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionStamp {
    /// Session the bookkeeping was recorded for.
    pub session_id: SessionId,
    /// Number of session-state resets since the agent was created.
    pub reset_epoch: u64,
}

/// Whether recovery should proceed after a request was rejected again.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CooldownResendVerdict {
    /// The provider rejected again a request resent through a summary cooldown: wait out the
    /// cooldown instead of buying summaries through it or exhausting the turn.
    Defer,
    /// Recovery should proceed.
    Proceed,
}

#[derive(Debug, Clone, PartialEq)]
struct CooldownResend {
    stamp: SessionStamp,
    window: u64,
    cooldown_until: f64,
}

/// Single owner of the overflow deferral run and the cooldown resend record.
///
/// Shared by the pre-API gate, overflow recovery and the accepted-response ledger, so every
/// path clears and counts the same state.
#[derive(Debug, Clone, PartialEq)]
pub struct OverflowDeferralState {
    stamp: SessionStamp,
    /// Stamp the `unread_rows` run was counted under; `None` until the first deferral.
    run_stamp: Option<SessionStamp>,
    unread_rows_deferrals: u32,
    cooldown_resend: Option<CooldownResend>,
}

impl OverflowDeferralState {
    /// Start bookkeeping for `session_id` before any session-state reset.
    #[must_use]
    pub fn new(session_id: SessionId) -> Self {
        Self {
            stamp: SessionStamp {
                session_id,
                reset_epoch: 0,
            },
            run_stamp: None,
            unread_rows_deferrals: 0,
            cooldown_resend: None,
        }
    }

    /// The session and reset this state is recorded in.
    #[must_use]
    pub const fn stamp(&self) -> &SessionStamp {
        &self.stamp
    }

    /// What `/new`, `/resume` and `/branch` do: switch the id and advance the reset epoch.
    ///
    /// A later return to the previous id starts a fresh run, and a cooldown resend recorded
    /// before the switch is forgotten.
    pub fn reset_session_state(&mut self, session_id: SessionId) {
        self.stamp = SessionStamp {
            session_id,
            reset_epoch: self.stamp.reset_epoch.saturating_add(1),
        };
        self.cooldown_resend = None;
    }

    /// Consecutive `unread_rows` overflow deferrals counted since the last session-state reset.
    ///
    /// A run counted before a session switch is not this session's run.
    #[must_use]
    pub fn unread_rows_deferrals(&self) -> u32 {
        match &self.run_stamp {
            Some(run_stamp) if *run_stamp == self.stamp => self.unread_rows_deferrals,
            _ => 0,
        }
    }

    /// The conversation moved forward: a compaction committed or the provider answered a request.
    ///
    /// Ends any run of `unread_rows` overflow deferrals and forgets a request resent through a
    /// summary cooldown.
    pub fn note_overflow_progress(&mut self) {
        self.unread_rows_deferrals = 0;
        self.cooldown_resend = None;
    }

    /// A compaction committed (on any path: turn start, pre-API, overflow recovery, post-tool,
    /// idle, manual). Ends the deferral run.
    pub fn note_committed_compaction(&mut self) {
        self.note_overflow_progress();
    }

    /// The provider accepted a request, with usage or without. Ends the deferral run.
    pub fn note_answered_request(&mut self) {
        self.note_overflow_progress();
    }

    /// Whether a request resent through a summary cooldown is still on record.
    #[must_use]
    pub const fn cooldown_resend_pending(&self) -> bool {
        self.cooldown_resend.is_some()
    }

    /// The pre-API gate for a provider-proven overflow turn.
    ///
    /// Fit is checked first: a rebuilt request the model can read is sent even while a summary
    /// cooldown holds. A request that still does not fit defers on the signal, a held lock, or
    /// the cooldown itself (which lapses on its own, so running the pass through it would only
    /// buy another summary call on a route that just failed), and only exhausts when nothing
    /// benign holds the pass. A request sent under an active cooldown is recorded as a cooldown
    /// resend, so a second rejection defers instead of compressing through the cooldown.
    pub fn overflow_preflight(&mut self, request: &OverflowRequest<'_>) -> OverflowPreflight {
        let cooldown_reason = cooldown_block_reason(request.cooldown_remaining_seconds);
        let signal = request.signal.or(cooldown_reason.as_deref());
        if !request.fits_window {
            let policy = request.policy;
            return match self.overflow_noop_deferral(request.request_tokens, policy, signal) {
                Some(deferral) => OverflowPreflight::Defer(deferral),
                None => OverflowPreflight::Exhaust,
            };
        }
        if let Some(remaining) = request.cooldown_remaining_seconds {
            self.note_cooldown_resend(
                request.policy.context_window,
                remaining,
                request.now_monotonic,
            );
        }
        OverflowPreflight::Send
    }

    /// The deferral a provider-proven overflow that `signal` left unshrunk may end with, or
    /// `None` when the turn may exhaust.
    ///
    /// A held lock or a latch that lapses on its own clock is never proof the request cannot
    /// shrink, so it must not end the turn as exhausted. Only a block re-armed every turn
    /// (`unread_rows`) spends the bounded run of [`OVERFLOW_DEFERRAL_CAP`] consecutive overflow
    /// turns; a lock wait or a self-clearing pause resets the run to zero.
    pub fn overflow_noop_deferral(
        &mut self,
        request_tokens: u64,
        policy: OverflowPolicy,
        signal: Option<&str>,
    ) -> Option<OverflowDeferral> {
        let signal = signal?;
        let lock = signal == LOCK_SIGNAL;
        let storage_block = !lock && !self_clearing(signal);
        let streak = if storage_block {
            self.unread_rows_deferrals()
        } else {
            0
        };
        let snapshot = CompactionSnapshot {
            prompt_tokens: request_tokens,
            threshold_tokens: policy.threshold_tokens,
            context_window: policy.context_window,
            strategy: CompactionStrategy::Sync,
            prepared_enabled: false,
            lock_held: lock,
            turn_fits_window: false,
            has_pending_prepared: false,
            is_overflow: true,
            new_messages_since_last_compaction: 0,
            post_truncation_tokens: None,
            overflow_deferrals: streak,
        };
        let guard = CompactionGuard {
            block_reason: (!lock).then_some(signal),
            ..CompactionGuard::default()
        };
        let decision = evaluate_compaction_decision(&snapshot, &guard);
        if !decision.is_benign_deferral {
            return None;
        }
        self.unread_rows_deferrals = if storage_block {
            streak.saturating_add(1)
        } else {
            0
        };
        self.run_stamp = Some(self.stamp.clone());
        Some(if decision.action == CompactionAction::DeferLock {
            OverflowDeferral::Lock
        } else {
            OverflowDeferral::TransientBlock
        })
    }

    /// A provider-rejected request is resent during a summary cooldown because the local estimate
    /// says it now fits: remember the window it was judged against and when the cooldown lapses.
    ///
    /// `window` is the context window the resend was judged against.
    pub fn note_cooldown_resend(
        &mut self,
        window: u64,
        remaining_seconds: f64,
        now_monotonic: f64,
    ) {
        let remaining = if remaining_seconds.is_finite() {
            remaining_seconds.max(0.0)
        } else {
            0.0
        };
        self.cooldown_resend = Some(CooldownResend {
            stamp: self.stamp.clone(),
            window,
            cooldown_until: now_monotonic + remaining,
        });
    }

    /// The provider rejected again a request that was resent during a summary cooldown.
    ///
    /// While the cooldown holds and the provider stated no smaller window than the one the
    /// resend was judged against, compressing now would buy the summary calls the cooldown
    /// exists to prevent: the turn defers. A stated smaller window, an elapsed cooldown, a
    /// session switch, or no record on file lets recovery proceed. The record is consumed either
    /// way.
    pub fn cooldown_resend_deferral(
        &mut self,
        current_window: u64,
        now_monotonic: f64,
    ) -> CooldownResendVerdict {
        let Some(record) = self.cooldown_resend.take() else {
            return CooldownResendVerdict::Proceed;
        };
        if record.stamp != self.stamp || now_monotonic >= record.cooldown_until {
            return CooldownResendVerdict::Proceed;
        }
        if current_window < record.window {
            // The provider stated a smaller window: compressing to it is real progress.
            return CooldownResendVerdict::Proceed;
        }
        CooldownResendVerdict::Defer
    }
}

/// What a context-reduction boundary did to the rows the model reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ContextReduction {
    /// Earlier rows left the context: a committed compaction on any path, a committed prune, a
    /// provider compaction, or a chat adopted after another process compacted it.
    RowsLeft,
    /// The pass ran and committed nothing.
    NoOp,
    /// A checkpoint that keeps the tail rows in the context.
    RetainedTailCheckpoint,
    /// The pass was rolled back.
    RolledBack,
}

/// Whether the tool-loop repeated-read count restarts after a context reduction.
///
/// The read refusal says the result is "already above", which may no longer be true once the
/// compacted text left the context. A pass that committed nothing, a checkpoint that retains the
/// tail, and a rolled-back pass change nothing the model can see, so the count stands.
#[must_use]
pub const fn should_reset_repeated_reads(reduction: ContextReduction) -> bool {
    matches!(reduction, ContextReduction::RowsLeft)
}

/// The tool-loop guard's repeated-read counter for one turn.
///
/// After `block_after` identical reads the guard refuses the next one. Failure counts, per-turn
/// caps and the advisory streak are kept elsewhere; this owner holds only the repeat counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepeatedReadGuard {
    block_after: u32,
    /// `(signature) -> (result hash, repeats)` for idempotent reads.
    repeats: BTreeMap<String, (u64, u32)>,
}

impl RepeatedReadGuard {
    /// Build a guard that refuses a read after `block_after` identical results.
    #[must_use]
    pub const fn new(block_after: u32) -> Self {
        Self {
            block_after,
            repeats: BTreeMap::new(),
        }
    }

    /// Record a successful idempotent read and return its repeat count (`1` for a new result).
    pub fn note_result(&mut self, signature: &str, result_hash: u64) -> u32 {
        let entry = self
            .repeats
            .entry(signature.to_owned())
            .or_insert((result_hash, 0));
        if entry.0 == result_hash {
            entry.1 = entry.1.saturating_add(1);
        } else {
            *entry = (result_hash, 1);
        }
        entry.1
    }

    /// Whether the next identical read is refused as "already above".
    #[must_use]
    pub fn refuses(&self, signature: &str) -> bool {
        self.repeats
            .get(signature)
            .is_some_and(|&(_, repeats)| repeats >= self.block_after)
    }

    /// After a context reduction: restart the repeat counts only when the compacted text
    /// actually left the context.
    pub fn release_dropped_result(&mut self, reduction: ContextReduction) {
        if should_reset_repeated_reads(reduction) {
            self.repeats.clear();
        }
    }

    /// Number of signatures whose repeat count is tracked.
    #[must_use]
    pub fn tracked(&self) -> usize {
        self.repeats.len()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use hermes_core::SessionId;

    use super::{
        BlockKind, CompactionAction, CompactionGuard, CompactionSnapshot, CompactionStrategy,
        ContextReduction, CooldownResendVerdict, LOCK_SIGNAL, OVERFLOW_DEFERRAL_CAP,
        OverflowDeferral, OverflowDeferralState, OverflowPolicy, OverflowPreflight,
        OverflowRequest, PreparedPassFacts, PreparedPassWait, RepeatedReadGuard,
        UNREAD_ROWS_REASON, block_kind, cooldown_block_reason, defer_for_running_prepared,
        evaluate_compaction_decision, self_clearing, settled_block_reason,
        should_reset_repeated_reads,
    };

    const WINDOW: u64 = 64_000;
    const NOW: f64 = 1_000.0;

    fn session(name: &str) -> SessionId {
        SessionId(name.to_owned())
    }

    fn policy(window: u64) -> OverflowPolicy {
        OverflowPolicy {
            threshold_tokens: window / 2,
            context_window: window,
        }
    }

    fn snapshot() -> CompactionSnapshot {
        CompactionSnapshot {
            prompt_tokens: 1_000,
            threshold_tokens: 800,
            context_window: WINDOW,
            strategy: CompactionStrategy::Sync,
            prepared_enabled: true,
            lock_held: false,
            turn_fits_window: true,
            has_pending_prepared: false,
            is_overflow: false,
            new_messages_since_last_compaction: 0,
            post_truncation_tokens: None,
            overflow_deferrals: 0,
        }
    }

    fn overflow_turn(state: &mut OverflowDeferralState, signal: Option<&str>) -> OverflowPreflight {
        let request = OverflowRequest {
            request_tokens: WINDOW + 1,
            policy: policy(WINDOW),
            fits_window: false,
            signal,
            cooldown_remaining_seconds: None,
            now_monotonic: NOW,
        };
        state.overflow_preflight(&request)
    }

    fn unread_rows_turn(state: &mut OverflowDeferralState) -> OverflowPreflight {
        overflow_turn(state, Some(UNREAD_ROWS_REASON))
    }

    /// Every combination of the boolean facts, crossed with one block reason.
    fn snapshot_matrix() -> Vec<(CompactionSnapshot, Option<&'static str>)> {
        let mut rows = Vec::new();
        for prepared_enabled in [false, true] {
            for lock_held in [false, true] {
                for turn_fits_window in [false, true] {
                    for has_pending_prepared in [false, true] {
                        for is_overflow in [false, true] {
                            let snap = CompactionSnapshot {
                                prepared_enabled,
                                lock_held,
                                turn_fits_window,
                                has_pending_prepared,
                                is_overflow,
                                ..snapshot()
                            };
                            for reason in [
                                None,
                                Some("cooldown:5"),
                                Some(UNREAD_ROWS_REASON),
                                Some("ineffective"),
                            ] {
                                rows.push((snap, reason));
                            }
                        }
                    }
                }
            }
        }
        rows
    }

    #[test]
    fn waiting_on_a_background_pass_needs_one_already_pending() {
        for (snap, block_reason) in snapshot_matrix() {
            let guard = CompactionGuard {
                block_reason,
                ..CompactionGuard::default()
            };
            let decision = evaluate_compaction_decision(&snap, &guard);
            if decision.action == CompactionAction::PrepareBg {
                assert!(snap.has_pending_prepared && snap.prepared_enabled);
                assert!(snap.turn_fits_window && !snap.is_overflow);
                assert!(decision.is_benign_deferral);
                assert!(!decision.counts_as_exhaustion);
            }
            if !snap.has_pending_prepared {
                assert!(!matches!(
                    decision.action,
                    CompactionAction::PrepareBg | CompactionAction::SplicePrepared
                ));
            }
        }
    }

    #[test]
    fn a_post_tool_jump_with_no_running_pass_compacts_inline_and_starts_no_pass() {
        // A tool result pushed the request over the threshold on a warm cache. Sending the whole
        // history while a fresh background pass runs costs more than compacting now on every warm
        // cache, and nothing bounds that spend: the turn compacts inline and no pass is started
        // for it to wait behind.
        for pressure in [8_001u64, 12_000, 63_000] {
            let facts = PreparedPassFacts {
                request_tokens: Some(pressure),
                output_reserve: Some(1_024),
                context_window: WINDOW,
                threshold_tokens: 8_000,
                session_bound: true,
                has_running_pass: false,
                provider_overflow: false,
            };
            // The deferral only joins a pass that is already running: it never launches one.
            assert_eq!(defer_for_running_prepared(&facts), None);
            // With nothing pending, an over-threshold request compacts now.
            let snap = CompactionSnapshot {
                prompt_tokens: pressure,
                threshold_tokens: 8_000,
                strategy: CompactionStrategy::Prepared,
                ..snapshot()
            };
            let decision = evaluate_compaction_decision(&snap, &CompactionGuard::default());
            assert_eq!(decision.action, CompactionAction::CompactSync);
            assert_eq!(decision.reason, "over_threshold");
            assert!(!decision.is_benign_deferral);
        }
    }

    #[test]
    fn preflight_defer_without_a_running_pass_starts_nothing() {
        for over in [1u64, 500, 5_000] {
            let facts = PreparedPassFacts {
                request_tokens: Some(8_000 + over),
                output_reserve: Some(1_024),
                context_window: WINDOW,
                threshold_tokens: 8_000,
                session_bound: true,
                has_running_pass: false,
                provider_overflow: false,
            };
            assert_eq!(defer_for_running_prepared(&facts), None);
        }
    }

    #[test]
    fn a_running_pass_is_joined_only_by_a_request_that_fits() {
        let base = PreparedPassFacts {
            request_tokens: Some(8_000),
            output_reserve: Some(1_024),
            context_window: WINDOW,
            threshold_tokens: 8_000,
            session_bound: true,
            has_running_pass: true,
            provider_overflow: false,
        };
        assert_eq!(
            defer_for_running_prepared(&base),
            Some(PreparedPassWait {
                budget_tokens: 8_000
            })
        );

        let mut over = base;
        over.request_tokens = Some(63_500);
        assert_eq!(defer_for_running_prepared(&over), None);

        let mut unknown_reserve = base;
        unknown_reserve.output_reserve = None;
        assert_eq!(defer_for_running_prepared(&unknown_reserve), None);

        let mut overflow = base;
        overflow.provider_overflow = true;
        assert_eq!(defer_for_running_prepared(&overflow), None);

        let mut unbound = base;
        unbound.session_bound = false;
        assert_eq!(defer_for_running_prepared(&unbound), None);

        let mut zero_window = base;
        zero_window.context_window = 0;
        assert_eq!(defer_for_running_prepared(&zero_window), None);
    }

    #[test]
    fn overflow_that_fits_the_window_is_sent_through_the_summary_cooldown() {
        // The provider rejected an earlier send; the rebuilt request is over the threshold but
        // fits the window with its output reserve. A summary cooldown must not turn that
        // answerable request into a deferred turn.
        for window in [64_000u64, 128_000, 400_000] {
            for extra_tenths in [0u64, 1, 2] {
                let mut state = OverflowDeferralState::new(session("s1"));
                let request = OverflowRequest {
                    request_tokens: window / 2 + (window / 10) * extra_tenths,
                    policy: policy(window),
                    fits_window: true,
                    signal: None,
                    cooldown_remaining_seconds: Some(600.0),
                    now_monotonic: NOW,
                };
                assert_eq!(state.overflow_preflight(&request), OverflowPreflight::Send);
                // Sent on a local estimate: the resend is on record for a second rejection.
                assert!(state.cooldown_resend_pending());
            }
        }
    }

    #[test]
    fn overflow_over_the_window_in_cooldown_defers_without_a_summary_call() {
        // Still over the window, the cooldown defers (benign, never exhausted) and buys nothing.
        for window in [32_000u64, 64_000, 400_000] {
            for over in [1u64, 250_000] {
                let mut state = OverflowDeferralState::new(session("s1"));
                let request = OverflowRequest {
                    request_tokens: window + over,
                    policy: policy(window),
                    fits_window: false,
                    signal: None,
                    cooldown_remaining_seconds: Some(600.0),
                    now_monotonic: NOW,
                };
                assert_eq!(
                    state.overflow_preflight(&request),
                    OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
                );
                // The cooldown lapses on its own: it never spends the bounded run.
                assert_eq!(state.unread_rows_deferrals(), 0);
                // Nothing was sent, so nothing is on record for a resend.
                assert!(!state.cooldown_resend_pending());
            }
        }
    }

    #[test]
    fn cooldown_reason_is_only_raised_for_a_reported_cooldown() {
        // No cooldown on record: no reason. A caller that invented `cooldown:0` here would make
        // an overflow with nothing holding the pass defer for ever instead of ending exhausted.
        assert_eq!(cooldown_block_reason(None), None);
        assert_eq!(
            cooldown_block_reason(Some(59.6)),
            Some("cooldown:60".to_owned())
        );
        assert_eq!(
            cooldown_block_reason(Some(-5.0)),
            Some("cooldown:0".to_owned())
        );
        assert_eq!(
            cooldown_block_reason(Some(f64::NAN)),
            Some("cooldown:0".to_owned())
        );
        assert_eq!(
            cooldown_block_reason(Some(f64::INFINITY)),
            Some("cooldown:0".to_owned())
        );

        let mut state = OverflowDeferralState::new(session("s1"));
        // No signal and no cooldown: nothing benign holds the pass, so the turn ends exhausted
        // and spends none of the bounded run.
        assert_eq!(overflow_turn(&mut state, None), OverflowPreflight::Exhaust);
        assert_eq!(state.unread_rows_deferrals(), 0);
        // A cooldown that is reported to hold, even for no remaining time, is a reason to defer.
        let cooling = OverflowRequest {
            request_tokens: WINDOW + 1,
            policy: policy(WINDOW),
            fits_window: false,
            signal: None,
            cooldown_remaining_seconds: Some(0.0),
            now_monotonic: NOW,
        };
        assert_eq!(
            state.overflow_preflight(&cooling),
            OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
        );
        // A reported cooldown outranks nothing: a signal that does not lapse still spends the run.
        assert_eq!(
            overflow_turn(&mut state, Some(UNREAD_ROWS_REASON)),
            OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
        );
        assert_eq!(state.unread_rows_deferrals(), 1);
    }

    #[test]
    fn unread_rows_deferrals_count_one_unbroken_run_in_one_session() {
        // Reference model of the overflow deferral cap on the pre-API gate: only consecutive
        // `unread_rows` overflow turns spend it; a lock wait, a self-clearing pause or a session
        // boundary starts a new run, and a pass that committed nothing does not.
        let scripts: [&[&str]; 3] = [
            &[
                UNREAD_ROWS_REASON,
                UNREAD_ROWS_REASON,
                "abort",
                UNREAD_ROWS_REASON,
            ],
            &[
                UNREAD_ROWS_REASON,
                UNREAD_ROWS_REASON,
                "switch",
                UNREAD_ROWS_REASON,
                UNREAD_ROWS_REASON,
                UNREAD_ROWS_REASON,
            ],
            &[
                UNREAD_ROWS_REASON,
                LOCK_SIGNAL,
                "cooldown:60",
                "structural_backoff:30",
                "abort",
                UNREAD_ROWS_REASON,
                UNREAD_ROWS_REASON,
            ],
        ];
        for steps in scripts {
            let mut state = OverflowDeferralState::new(session("s1"));
            let mut run: u32 = 0;
            for (index, step) in steps.iter().enumerate() {
                if *step == "switch" {
                    state.reset_session_state(session(&format!("s{}", index + 2)));
                    run = 0;
                    continue;
                }
                if *step == "abort" {
                    // A pass that committed nothing: the run stands.
                    assert_eq!(state.unread_rows_deferrals(), run);
                    continue;
                }
                let verdict = overflow_turn(&mut state, Some(*step));
                if *step == UNREAD_ROWS_REASON {
                    run += 1;
                    if run > OVERFLOW_DEFERRAL_CAP {
                        assert_eq!(verdict, OverflowPreflight::Exhaust);
                        break;
                    }
                    assert_eq!(
                        verdict,
                        OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
                    );
                } else {
                    run = 0;
                    let expected = if *step == LOCK_SIGNAL {
                        OverflowDeferral::Lock
                    } else {
                        OverflowDeferral::TransientBlock
                    };
                    assert_eq!(verdict, OverflowPreflight::Defer(expected));
                }
            }
        }
    }

    #[test]
    fn a_session_boundary_restarts_the_overflow_deferral_run() {
        // Deferrals spent before a session switch never count after it, including on returning to
        // the chat that spent them: A -> B -> A starts A on a fresh run, whether or not anything
        // was deferred in B. The cap itself still holds within one stretch.
        for before in 1..=OVERFLOW_DEFERRAL_CAP {
            for elsewhere in 0..=OVERFLOW_DEFERRAL_CAP {
                for round_trip in [false, true] {
                    let first = session("chat-a");
                    let mut state = OverflowDeferralState::new(first.clone());
                    for _ in 0..before {
                        assert_eq!(
                            unread_rows_turn(&mut state),
                            OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
                        );
                    }
                    state.reset_session_state(session("chat-b"));
                    for _ in 0..elsewhere {
                        unread_rows_turn(&mut state);
                    }
                    let next = if round_trip { first } else { session("chat-c") };
                    state.reset_session_state(next);
                    for _ in 0..OVERFLOW_DEFERRAL_CAP {
                        assert_eq!(
                            unread_rows_turn(&mut state),
                            OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
                        );
                    }
                    assert_eq!(unread_rows_turn(&mut state), OverflowPreflight::Exhaust);
                }
            }
        }
    }

    const PROGRESS_STEPS: [&str; 6] = [
        "unread",
        "commit",
        "noop",
        "answer_usage",
        "answer_bare",
        "refused_bare",
    ];

    /// Reference model: the run restarts at every committed compaction and every accepted
    /// reply (with usage or without); a no-op pass and a refused reply leave it standing.
    fn run_progress_script(script: &[&str]) {
        let mut state = OverflowDeferralState::new(session("progress"));
        let mut run: u32 = 0;
        for step in script {
            match *step {
                "unread" => {
                    run += 1;
                    let verdict = unread_rows_turn(&mut state);
                    if run > OVERFLOW_DEFERRAL_CAP {
                        assert_eq!(verdict, OverflowPreflight::Exhaust);
                        return;
                    }
                    assert_eq!(
                        verdict,
                        OverflowPreflight::Defer(OverflowDeferral::TransientBlock)
                    );
                }
                "commit" => {
                    state.note_committed_compaction();
                    run = 0;
                }
                "answer_usage" | "answer_bare" => {
                    state.note_answered_request();
                    run = 0;
                }
                "noop" | "refused_bare" => {
                    assert_eq!(state.unread_rows_deferrals(), run);
                }
                other => panic!("unknown progress step {other}"),
            }
        }
    }

    #[test]
    fn every_committed_compaction_and_every_answer_end_the_deferral_run() {
        run_progress_script(&["unread", "unread", "commit", "unread", "unread", "unread"]);
        run_progress_script(&[
            "unread",
            "unread",
            "answer_bare",
            "unread",
            "unread",
            "unread",
        ]);
        run_progress_script(&[
            "unread",
            "unread",
            "answer_usage",
            "unread",
            "unread",
            "unread",
        ]);
        run_progress_script(&["unread", "unread", "noop", "unread"]);
        run_progress_script(&["unread", "unread", "refused_bare", "unread"]);
        // Every script of four steps.
        let step_count = PROGRESS_STEPS.len();
        for encoded in 0..step_count.pow(4) {
            let mut cursor = encoded;
            let script: Vec<&str> = (0..4)
                .map(|_| {
                    let step = PROGRESS_STEPS[cursor % step_count];
                    cursor /= step_count;
                    step
                })
                .collect();
            run_progress_script(&script);
        }
    }

    #[test]
    fn a_second_rejection_after_a_cooldown_resend_defers_without_buying_summaries() {
        // During a summary cooldown a provider-rejected request that fits by the local estimate
        // is resent. If the provider rejects it again without stating a smaller window, the turn
        // defers instead of compressing through the cooldown or exhausting.
        let controls = [
            "none",
            "smaller_limit",
            "answered",
            "no_cooldown",
            "switched",
            "elapsed",
        ];
        for control in controls {
            let mut state = OverflowDeferralState::new(session("resend"));
            let request = OverflowRequest {
                request_tokens: WINDOW / 2 + WINDOW / 10,
                policy: policy(WINDOW),
                fits_window: true,
                signal: None,
                cooldown_remaining_seconds: (control != "no_cooldown").then_some(600.0),
                now_monotonic: NOW,
            };
            assert_eq!(state.overflow_preflight(&request), OverflowPreflight::Send);
            assert_eq!(
                state.cooldown_resend_pending(),
                control != "no_cooldown",
                "{control}"
            );
            match control {
                "answered" => state.note_answered_request(),
                "switched" => state.reset_session_state(session("resend-other")),
                "no_cooldown" => state.note_committed_compaction(),
                _ => {}
            }
            let now = if control == "elapsed" {
                NOW + 601.0
            } else {
                NOW + 1.0
            };
            // The limit after adopting any window the server stated.
            let stated_window = if control == "smaller_limit" {
                32_000
            } else {
                WINDOW
            };
            let verdict = state.cooldown_resend_deferral(stated_window, now);
            let expected = if control == "none" {
                CooldownResendVerdict::Defer
            } else {
                CooldownResendVerdict::Proceed
            };
            assert_eq!(verdict, expected, "{control}");
            // The record is consumed either way.
            assert_eq!(
                state.cooldown_resend_deferral(WINDOW, now),
                CooldownResendVerdict::Proceed
            );
        }
    }

    #[test]
    fn a_latch_lapsing_mid_admission_is_never_an_unknown_block() {
        // The reason is read after the verdict; a latch that lapsed in between names no reason,
        // and no latch blocks any more: it is admitted instead of reported as an unrecognised
        // block, which the verdict owner must treat as fatal.
        assert_eq!(settled_block_reason(None), None);
        assert_eq!(settled_block_reason(Some("")), Some("unknown"));
        assert_eq!(
            settled_block_reason(Some("structural_backoff:30")),
            Some("structural_backoff:30")
        );

        let over = CompactionSnapshot {
            is_overflow: true,
            turn_fits_window: false,
            ..snapshot()
        };
        let lapsed = CompactionGuard {
            block_reason: settled_block_reason(None),
            ..CompactionGuard::default()
        };
        let decision = evaluate_compaction_decision(&over, &lapsed);
        assert_eq!(decision.action, CompactionAction::CompactSync);
        assert!(!decision.counts_as_exhaustion);

        let stale = CompactionGuard {
            block_reason: settled_block_reason(Some("")),
            ..CompactionGuard::default()
        };
        let decision = evaluate_compaction_decision(&over, &stale);
        assert_eq!(decision.action, CompactionAction::SkipGuard);
        assert_eq!(decision.reason, "unknown");
        assert!(decision.counts_as_exhaustion);

        let real = CompactionGuard {
            block_reason: settled_block_reason(Some("structural_backoff:30")),
            ..CompactionGuard::default()
        };
        let decision = evaluate_compaction_decision(&over, &real);
        assert!(decision.is_benign_deferral);
        assert!(!decision.counts_as_exhaustion);
    }

    #[test]
    fn block_vocabulary_is_closed() {
        assert_eq!(block_kind("cooldown:5"), BlockKind::Transient);
        assert_eq!(block_kind("structural_backoff:30"), BlockKind::Transient);
        assert_eq!(block_kind("rapid_refill"), BlockKind::Transient);
        assert_eq!(block_kind(UNREAD_ROWS_REASON), BlockKind::Transient);
        assert_eq!(block_kind("ineffective"), BlockKind::Fatal);
        assert_eq!(block_kind("blocked"), BlockKind::Fatal);
        assert_eq!(block_kind(""), BlockKind::Fatal);
        assert!(self_clearing("cooldown:5"));
        assert!(self_clearing("structural_backoff:30"));
        assert!(self_clearing("rapid_refill"));
        assert!(!self_clearing(UNREAD_ROWS_REASON));
        assert!(!self_clearing("ineffective"));

        let mut state = OverflowDeferralState::new(session("s1"));
        assert_eq!(
            overflow_turn(&mut state, Some(LOCK_SIGNAL)),
            OverflowPreflight::Defer(OverflowDeferral::Lock)
        );
        assert_eq!(OverflowDeferral::Lock.as_str(), LOCK_SIGNAL);
        assert_eq!(OverflowDeferral::TransientBlock.as_str(), "transient_block");
        assert_eq!(
            overflow_turn(&mut state, Some("ineffective")),
            OverflowPreflight::Exhaust
        );
        assert_eq!(overflow_turn(&mut state, None), OverflowPreflight::Exhaust);
    }

    #[test]
    fn repeated_reads_restart_only_when_the_compacted_text_left_the_context() {
        let mut guard = RepeatedReadGuard::new(5);
        assert!(!guard.refuses("read_file:a.py"));
        for expected in 1..=5 {
            assert_eq!(guard.note_result("read_file:a.py", 7), expected);
        }
        assert!(
            guard.refuses("read_file:a.py"),
            "five identical reads refuse the next one"
        );

        // Nothing left the context: the refusal stays true to what the model can still see.
        for unchanged in [
            ContextReduction::NoOp,
            ContextReduction::RetainedTailCheckpoint,
            ContextReduction::RolledBack,
        ] {
            assert!(!should_reset_repeated_reads(unchanged));
            guard.release_dropped_result(unchanged);
            assert!(guard.refuses("read_file:a.py"), "{unchanged:?}");
            assert_eq!(guard.tracked(), 1);
        }

        // The compacted text left the context: the count restarts and the read is delivered.
        assert!(should_reset_repeated_reads(ContextReduction::RowsLeft));
        guard.release_dropped_result(ContextReduction::RowsLeft);
        assert!(!guard.refuses("read_file:a.py"));
        assert_eq!(guard.tracked(), 0);
        assert_eq!(guard.note_result("read_file:a.py", 7), 1);

        // A changed result is not a repeat, and the count saturates rather than overflowing.
        assert_eq!(guard.note_result("read_file:a.py", 9), 1);
        let mut tiny = RepeatedReadGuard::new(1);
        assert_eq!(tiny.note_result("read_file:b.py", 1), 1);
        assert!(tiny.refuses("read_file:b.py"));
        assert!(!tiny.refuses("read_file:c.py"));
    }
}
