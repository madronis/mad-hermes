//! The one verdict every automatic compaction site reads: should this request
//! compact, and how?
//!
//! Turn preflight, provider-overflow recovery and the prepared-pass deferral
//! each used to re-derive "compact now, defer, or skip" from scattered signals,
//! and the copies drifted: a provider-proven overflow whose pass no-oped on a
//! held lock ended the turn as compression exhausted (which resets the session)
//! on one path and as a soft deferral on another. [`evaluate_compaction_decision`]
//! is the single pure answer; callers gather facts into a [`CompactionSnapshot`]
//! plus the latch owner's [`CompactionGuard`] and act on the returned
//! [`CompactionDecision`].
//!
//! Invariants that hold by construction:
//!
//! - A held compaction lock is never proof the transcript cannot compress: the
//!   verdict is always the benign `defer_lock` and never counts toward
//!   exhaustion, so a turn that fits the window is sent as-is instead of dying.
//! - After an overflow, a rebuilt request already under the threshold needs no
//!   model compaction.
//! - Only the provider-confirmed `ineffective` breaker (or an unrecognised
//!   block) is fatal; summary cooldowns, structural backoff, rapid refill and
//!   unread rows are transient. Only a block that lapses on its own clock
//!   defers an overflow without limit: `unread_rows` defers at most
//!   [`OVERFLOW_DEFERRAL_CAP`] consecutive overflow turns.
//! - Overflow recovery bypasses the minimum-new-messages rule; the elective
//!   latches (summary cooldown, rapid refill) are reported as `skip_cooldown`.
//!
//! Pure: no I/O and no clocks, so a fresh process can load it beside the older
//! compaction modules.

#![forbid(unsafe_code)]

/// Block reasons with a seconds suffix that lapse on their own clock.
const TRANSIENT_PREFIXES: [&str; 2] = ["cooldown", "structural_backoff"];
/// Block reasons without a suffix that lapse on their own clock.
const TRANSIENT_REASONS: [&str; 2] = ["rapid_refill", "unread_rows"];
/// Latches an overflow is admitted past, reported as a cooldown skip.
const ELECTIVE_ONLY_PREFIXES: [&str; 2] = ["cooldown", "rapid_refill"];
/// Latches that lapse on their own clock; any other transient block may be
/// re-armed every turn.
const SELF_CLEARING_PREFIXES: [&str; 3] = ["cooldown", "structural_backoff", "rapid_refill"];

/// Consecutive overflow turns a block that does not lapse on its own may defer
/// before it counts toward exhaustion.
pub const OVERFLOW_DEFERRAL_CAP: u32 = 2;

/// Signal that another path holds the compaction lock.
pub const LOCK_SIGNAL: &str = "lock";

/// What the caller does now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactionAction {
    /// Nothing to compact.
    None,
    /// Splice the matching prepared summary into the transcript now.
    SplicePrepared,
    /// Wait for the running prepared pass while this fitting request is sent.
    PrepareBg,
    /// Run a synchronous compaction pass before the request.
    CompactSync,
    /// Ask the provider's native compaction to shrink the request.
    NativeCompact,
    /// Another path holds the compaction lock: sit this pass out.
    DeferLock,
    /// A latch declined the pass.
    SkipGuard,
    /// An elective latch or the minimum-new-messages rule paused the pass.
    SkipCooldown,
}

impl CompactionAction {
    /// Stable wire spelling of the action.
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

/// How a route shrinks a transcript.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum CompactionStrategy {
    /// A model summary through the sync pass.
    #[default]
    Sync,
    /// A summary prepared beside the turn.
    Prepared,
    /// The provider's own compaction.
    Native,
}

/// Whether a block lapses on its own or proves the request cannot shrink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    /// A latch that clears with time or a refill.
    Transient,
    /// The provider-confirmed breaker, or a reason this owner does not know.
    Fatal,
}

/// The facts one automatic compaction decision is made from; gathered by the
/// caller and never re-read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct CompactionSnapshot {
    /// Tokens in the request as it would be sent.
    pub prompt_tokens: u64,
    /// Tokens above which an automatic pass is due.
    pub threshold_tokens: u64,
    /// The model's context window.
    pub context_window: u64,
    /// How the route compacts.
    pub strategy: CompactionStrategy,
    /// Whether a prepared summary can be awaited or spliced.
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
    pub new_messages_since_last_compaction: u64,
    /// The rebuilt request's size after overflow recovery, when known.
    pub post_truncation_tokens: Option<u64>,
    /// Consecutive overflow turns already deferred on a block that does not
    /// lapse on its own.
    pub overflow_deferrals: u32,
}

/// The latch owner's view for one decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionGuard {
    /// The highest-priority active latch, or `None` when none blocks.
    pub block_reason: Option<String>,
    /// Messages that must arrive after a completed pass before the next
    /// automatic one; `0` disables the rule.
    pub min_new_messages: u64,
    /// Whether compression is enabled at all.
    pub enabled: bool,
}

impl Default for CompactionGuard {
    fn default() -> Self {
        Self {
            block_reason: None,
            min_new_messages: 0,
            enabled: true,
        }
    }
}

/// What the caller does now, with the facts behind it.
///
/// `is_benign_deferral` marks a temporary hold the turn survives (clients must
/// not show it as a dropped reply or an error); `counts_as_exhaustion` is true
/// only when the no-op proves the request cannot be shrunk and the turn may
/// end as compression exhausted. `budget_tokens` is the size the request must
/// get under: the threshold, or the window on overflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionDecision {
    /// The action to take.
    pub action: CompactionAction,
    /// Why, in the block-reason vocabulary when a latch decided.
    pub reason: String,
    /// Whether the turn survives this verdict unchanged.
    pub is_benign_deferral: bool,
    /// The size the request must get under.
    pub budget_tokens: u64,
    /// Whether the no-op may end the turn as compression exhausted.
    pub counts_as_exhaustion: bool,
}

/// The part of a block reason before its `:<seconds>` suffix.
fn reason_head(reason: &str) -> &str {
    reason.split_once(':').map_or(reason, |(head, _)| head)
}

/// `Transient` for a latch that lapses on its own; `Fatal` for `ineffective`
/// or anything unrecognised.
#[must_use]
pub fn block_kind(reason: &str) -> BlockKind {
    let head = reason_head(reason);
    let transient = TRANSIENT_PREFIXES.contains(&head) || TRANSIENT_REASONS.contains(&head);
    if transient {
        BlockKind::Transient
    } else {
        BlockKind::Fatal
    }
}

/// Whether block `reason` lapses on its own clock (and so may defer an
/// overflow without limit).
#[must_use]
pub fn self_clearing(reason: &str) -> bool {
    SELF_CLEARING_PREFIXES.contains(&reason_head(reason))
}

fn elective_only(reason: &str) -> bool {
    ELECTIVE_ONLY_PREFIXES.contains(&reason_head(reason))
}

fn decision(
    action: CompactionAction,
    reason: impl Into<String>,
    benign: bool,
    exhausts: bool,
    budget_tokens: u64,
) -> CompactionDecision {
    CompactionDecision {
        action,
        reason: reason.into(),
        is_benign_deferral: benign,
        budget_tokens,
        counts_as_exhaustion: exhausts,
    }
}

/// The size the request must get under: the window on overflow, else the threshold.
#[must_use]
fn budget_tokens(snapshot: &CompactionSnapshot) -> u64 {
    if snapshot.is_overflow && snapshot.context_window > 0 {
        snapshot.context_window
    } else {
        snapshot.threshold_tokens
    }
}

/// The single automatic-compaction verdict for `snapshot` under `guard` (pure
/// and deterministic).
#[must_use]
pub fn evaluate_compaction_decision(
    snapshot: &CompactionSnapshot,
    guard: &CompactionGuard,
) -> CompactionDecision {
    let overflow = snapshot.is_overflow;
    let budget = budget_tokens(snapshot);
    if !guard.enabled {
        return decision(CompactionAction::None, "disabled", false, false, budget);
    }
    if overflow {
        let fits = snapshot
            .post_truncation_tokens
            .is_some_and(|tokens| tokens < snapshot.threshold_tokens);
        if fits {
            return decision(
                CompactionAction::None,
                "fits_after_truncation",
                false,
                false,
                budget,
            );
        }
    } else if snapshot.prompt_tokens < snapshot.threshold_tokens {
        return decision(
            CompactionAction::None,
            "below_threshold",
            false,
            false,
            budget,
        );
    }
    if snapshot.lock_held {
        let reason = if snapshot.turn_fits_window {
            "lock_held"
        } else {
            "lock_held_over_window"
        };
        return decision(CompactionAction::DeferLock, reason, true, false, budget);
    }
    if let Some(reason) = guard.block_reason.as_deref() {
        return blocked_decision(snapshot, reason, budget);
    }
    let too_few = !overflow
        && guard.min_new_messages > 0
        && snapshot.new_messages_since_last_compaction < guard.min_new_messages;
    if too_few {
        return decision(
            CompactionAction::SkipCooldown,
            "too_few_new_messages",
            true,
            false,
            budget,
        );
    }
    if snapshot.prepared_enabled && snapshot.has_pending_prepared {
        if snapshot.turn_fits_window && !overflow {
            return decision(
                CompactionAction::PrepareBg,
                "prepared_pass_pending",
                true,
                false,
                budget,
            );
        }
        return decision(
            CompactionAction::SplicePrepared,
            if overflow { "overflow" } else { "over_window" },
            false,
            false,
            budget,
        );
    }
    let reason = if overflow {
        "overflow"
    } else {
        "over_threshold"
    };
    if snapshot.strategy == CompactionStrategy::Native {
        return decision(
            CompactionAction::NativeCompact,
            reason,
            false,
            false,
            budget,
        );
    }
    decision(CompactionAction::CompactSync, reason, false, false, budget)
}

/// The verdict for a snapshot that reached its latches and found one active.
fn blocked_decision(
    snapshot: &CompactionSnapshot,
    reason: &str,
    budget: u64,
) -> CompactionDecision {
    if block_kind(reason) == BlockKind::Fatal {
        let exhausts = snapshot.is_overflow && !snapshot.turn_fits_window;
        return decision(CompactionAction::SkipGuard, reason, false, exhausts, budget);
    }
    let capped = snapshot.is_overflow
        && !self_clearing(reason)
        && snapshot.overflow_deferrals >= OVERFLOW_DEFERRAL_CAP;
    if capped {
        let exhausts = !snapshot.turn_fits_window;
        return decision(
            CompactionAction::SkipGuard,
            format!("{reason}:deferral_cap"),
            false,
            exhausts,
            budget,
        );
    }
    let action = if elective_only(reason) {
        CompactionAction::SkipCooldown
    } else {
        CompactionAction::SkipGuard
    };
    decision(action, reason, true, false, budget)
}

/// The session owner's read of the verdict: the latches are read at most once,
/// and only when they can change the verdict (not when compression is off, the
/// request is under its budget, or a held lock already defers it).
///
/// `allowed` and `reason` are the admission pair a caller already got from the
/// engine for this request; its reason is used as the active latch.
#[must_use]
pub fn evaluate_with_admission(
    snapshot: &CompactionSnapshot,
    enabled: bool,
    allowed: bool,
    reason: Option<&str>,
) -> CompactionDecision {
    let bare = evaluate_compaction_decision(
        snapshot,
        &CompactionGuard {
            block_reason: None,
            min_new_messages: 0,
            enabled,
        },
    );
    if matches!(
        bare.action,
        CompactionAction::None | CompactionAction::DeferLock
    ) {
        return bare;
    }
    let block_reason = (!allowed).then(|| reason.unwrap_or("blocked").to_owned());
    evaluate_compaction_decision(
        snapshot,
        &CompactionGuard {
            block_reason,
            min_new_messages: 0,
            enabled,
        },
    )
}

/// The policy facts an overflow deferral is judged against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverflowBudget {
    /// Tokens above which an automatic pass is due.
    pub threshold_tokens: u64,
    /// The model's context window.
    pub context_window: u64,
    /// Whether compression is enabled at all.
    pub enabled: bool,
}

/// Why an overflow turn deferred instead of ending as compression exhausted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowDeferral {
    /// Another path holds the compaction lock.
    Lock,
    /// A latch that lapses on its own clock held the pass.
    TransientBlock,
}

impl OverflowDeferral {
    /// Stable wire spelling of the deferral reason.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lock => "lock",
            Self::TransientBlock => "transient_block",
        }
    }
}

/// Whether the overflow turn whose pass left a `request_tokens` request
/// unshrunk on `signal` is a benign deferral, and why.
///
/// `signal` is [`LOCK_SIGNAL`] (another path holds the compaction lock) or the
/// block reason the pass published or admission declined with. A held lock or a
/// latch that lapses on its own clock is never proof the request cannot shrink,
/// so it must not end the turn as compression exhausted (which makes the
/// gateway reset the session). A block that can be re-armed every turn
/// (`unread_rows`) defers at most [`OVERFLOW_DEFERRAL_CAP`] consecutive turns:
/// `deferrals` is that count. `None` when the turn may exhaust.
#[must_use]
pub fn overflow_noop_deferral(
    request_tokens: u64,
    budget: OverflowBudget,
    signal: &str,
    deferrals: u32,
) -> Option<OverflowDeferral> {
    if signal.is_empty() {
        return None;
    }
    let lock = signal == LOCK_SIGNAL;
    let storage_block = !lock && !self_clearing(signal);
    let snapshot = CompactionSnapshot {
        prompt_tokens: request_tokens,
        threshold_tokens: budget.threshold_tokens,
        context_window: budget.context_window,
        lock_held: lock,
        is_overflow: true,
        overflow_deferrals: if storage_block { deferrals } else { 0 },
        ..CompactionSnapshot::default()
    };
    let verdict =
        evaluate_with_admission(&snapshot, budget.enabled, false, (!lock).then_some(signal));
    if !verdict.is_benign_deferral {
        return None;
    }
    Some(if verdict.action == CompactionAction::DeferLock {
        OverflowDeferral::Lock
    } else {
        OverflowDeferral::TransientBlock
    })
}

/// Consecutive overflow turns deferred on a block that does not lapse on its
/// own (`unread_rows`, re-armed every turn while the session's rows cannot be
/// read). A lock wait, a self-clearing pause, a committed pass or an answered
/// request clears the streak, so only an unbroken run spends the cap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OverflowDeferralStreak(u32);

impl OverflowDeferralStreak {
    /// Deferrals counted so far.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Count a deferral granted on `signal`: only a storage-read block spends
    /// the cap; a lock wait or a self-clearing pause clears the streak.
    pub fn note(&mut self, signal: &str) {
        let storage_block = signal != LOCK_SIGNAL && !self_clearing(signal);
        self.0 = if storage_block {
            self.0.saturating_add(1)
        } else {
            0
        };
    }

    /// End any run of overflow deferrals: a committed pass or an answered
    /// request clears the streak.
    pub fn clear(&mut self) {
        self.0 = 0;
    }
}

/// What one re-claim of a lost compaction lock did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReClaim {
    /// The re-claim won: the winner had released.
    Won,
    /// The re-claim lost again.
    Lost,
    /// The re-claim raised.
    Raised,
}

/// What a failed compaction-lock claim turned out to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockRace {
    /// Another path holds the lock, or the winner released between the lost
    /// claim and the holder lookup: healthy contention, which an overflow turn
    /// defers on without limit.
    Contended,
    /// The lock table cannot be claimed (a storage error): not contention, and
    /// no lock-skip signal is published.
    Unavailable,
}

/// The facts of one failed compaction-lock claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LostLockClaim {
    /// The claim itself raised instead of answering, so no holder identity is
    /// known and no re-claim is meaningful.
    pub claim_raised: bool,
    /// A holder is on record right after the claim.
    pub holder_on_record: bool,
    /// The re-claim tried when no holder is on record.
    pub re_claim: ReClaim,
    /// A holder is on record after that re-claim.
    pub holder_after_re_claim: bool,
}

/// Tell a healthy race from a broken lock table after a failed claim.
///
/// The store reports a write error as "not acquired", so a lost claim alone
/// proves nothing. A holder on record is contention. Without one, a single
/// re-claim decides: it wins when the winner released between the claim and
/// the lookup (still contention: the pass sits out and publishes the
/// lock-skip signal), or another holder shows up. A claim that raised, or a
/// re-claim that lost or raised again with still no holder on record, is a lock
/// table that cannot be claimed.
#[must_use]
pub fn classify_lock_race(lost: LostLockClaim) -> LockRace {
    if lost.holder_on_record {
        return LockRace::Contended;
    }
    if lost.claim_raised {
        return LockRace::Unavailable;
    }
    match lost.re_claim {
        ReClaim::Won => LockRace::Contended,
        ReClaim::Lost | ReClaim::Raised if lost.holder_after_re_claim => LockRace::Contended,
        ReClaim::Lost | ReClaim::Raised => LockRace::Unavailable,
    }
}

/// Result field that marks a turn which stopped for another path's compaction.
pub const COMPRESSION_DEFERRED_RESULT_KEY: &str = "compression_deferred";
/// Result field naming why a turn stopped for another path's compaction.
pub const COMPRESSION_DEFERRED_REASON_KEY: &str = "compression_deferred_reason";
/// Deferral reason of a hold the next request can clear on its own; a turn
/// that ended on it is never resumed, so a wedged lock cannot spin the loop.
pub const TRANSIENT_BLOCK_DEFERRAL: &str = "transient_block";
/// Other paths' compactions one turn waits out before it ends deferred after
/// all. The holder is bounded by its own time limit, so the turn waits it out.
pub const MAX_COMPACTION_WAITS: u32 = 3;

/// Whether a turn that ended with a `compression_deferred` result waits for
/// the running compaction and runs its next iteration instead.
///
/// The turn deferred to another path's compaction, and that one has finished
/// (or the user pressed Stop, which the iteration start handles). A result
/// without a reason and a `transient_block` hold never resume: nothing shows
/// when their holder ends, and a self-clearing block must not spin the loop.
/// Returns the waits count the resumed turn records, `None` when it ends.
#[must_use]
pub fn resume_after_compression_deferral(deferred_reason: Option<&str>, waits: u32) -> Option<u32> {
    if matches!(deferred_reason, None | Some(TRANSIENT_BLOCK_DEFERRAL)) {
        return None;
    }
    let waited = waits.saturating_add(1);
    (waited <= MAX_COMPACTION_WAITS).then_some(waited)
}

/// The deferral reason a benign compaction verdict reports on the turn result.
///
/// The result carries the hold's name so the caller can tell a real wait
/// (another holder's compaction) from a transient block. `None` for a verdict
/// that is not a benign deferral.
#[must_use]
pub fn compression_deferral_reason(decision: &CompactionDecision) -> Option<String> {
    decision.is_benign_deferral.then(|| match decision.action {
        CompactionAction::DeferLock => LOCK_SIGNAL.to_owned(),
        _ => decision.reason.clone(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        BlockKind, CompactionAction, CompactionDecision, CompactionGuard, CompactionSnapshot,
        CompactionStrategy, LOCK_SIGNAL, LostLockClaim, OVERFLOW_DEFERRAL_CAP, OverflowBudget,
        OverflowDeferral, OverflowDeferralStreak, ReClaim, block_kind, classify_lock_race,
        evaluate_compaction_decision, evaluate_with_admission, overflow_noop_deferral,
        self_clearing,
    };

    const WINDOW: u64 = 200_000;

    fn snapshot(prompt_tokens: u64) -> CompactionSnapshot {
        CompactionSnapshot {
            prompt_tokens,
            threshold_tokens: 100_000,
            context_window: WINDOW,
            ..CompactionSnapshot::default()
        }
    }

    fn overflow() -> CompactionSnapshot {
        CompactionSnapshot {
            is_overflow: true,
            ..snapshot(WINDOW + 1)
        }
    }

    fn guard(block_reason: &str) -> CompactionGuard {
        CompactionGuard {
            block_reason: Some(block_reason.to_owned()),
            ..CompactionGuard::default()
        }
    }

    fn budget() -> OverflowBudget {
        OverflowBudget {
            threshold_tokens: 100_000,
            context_window: WINDOW,
            enabled: true,
        }
    }

    /// Run one overflow turn whose pass ended on `signal` and return its
    /// deferral, the way the pre-API pass and overflow recovery share it.
    fn deferred_turn(
        streak: &mut OverflowDeferralStreak,
        signal: &str,
    ) -> Option<OverflowDeferral> {
        let deferral = overflow_noop_deferral(WINDOW + 1, budget(), signal, streak.get());
        if deferral.is_some() {
            streak.note(signal);
        }
        deferral
    }

    #[test]
    fn evaluator_is_pure_and_a_verdict_never_both_defers_and_exhausts() {
        let cases = [
            (snapshot(10), CompactionGuard::default()),
            (snapshot(100_001), CompactionGuard::default()),
            (overflow(), CompactionGuard::default()),
            (overflow(), guard("ineffective")),
            (overflow(), guard("cooldown:60")),
            (
                CompactionSnapshot {
                    lock_held: true,
                    ..overflow()
                },
                CompactionGuard::default(),
            ),
        ];
        for (snapshot, guard) in cases {
            let first = evaluate_compaction_decision(&snapshot, &guard);
            assert_eq!(first, evaluate_compaction_decision(&snapshot, &guard));
            assert!(!(first.counts_as_exhaustion && first.is_benign_deferral));
            assert!(!first.counts_as_exhaustion || snapshot.is_overflow);
            let expected = if snapshot.is_overflow {
                WINDOW
            } else {
                100_000
            };
            assert_eq!(first.budget_tokens, expected);
        }
        let empty_window = CompactionSnapshot {
            context_window: 0,
            ..overflow()
        };
        assert_eq!(
            evaluate_compaction_decision(&empty_window, &CompactionGuard::default()).budget_tokens,
            100_000
        );
    }

    #[test]
    fn a_fitting_turn_with_a_held_lock_is_always_a_benign_deferral() {
        let held = CompactionSnapshot {
            lock_held: true,
            turn_fits_window: true,
            ..snapshot(100_001)
        };
        let verdict = evaluate_compaction_decision(&held, &guard("ineffective"));
        assert_eq!(
            verdict,
            CompactionDecision {
                action: CompactionAction::DeferLock,
                reason: "lock_held".to_owned(),
                is_benign_deferral: true,
                budget_tokens: 100_000,
                counts_as_exhaustion: false,
            }
        );
        let below = CompactionSnapshot {
            prompt_tokens: 5,
            ..held
        };
        assert_eq!(
            evaluate_compaction_decision(&below, &guard("ineffective")).action,
            CompactionAction::None
        );
        let over = CompactionSnapshot {
            lock_held: true,
            ..overflow()
        };
        let verdict = evaluate_compaction_decision(&over, &guard("ineffective"));
        assert_eq!(verdict.reason, "lock_held_over_window");
        assert!(verdict.is_benign_deferral && !verdict.counts_as_exhaustion);
    }

    #[test]
    fn an_overflow_that_truncation_brought_under_the_threshold_needs_no_compaction() {
        let shrunk = CompactionSnapshot {
            post_truncation_tokens: Some(99_999),
            ..overflow()
        };
        let verdict = evaluate_compaction_decision(&shrunk, &guard("ineffective"));
        assert_eq!(
            (verdict.action, verdict.reason.as_str()),
            (CompactionAction::None, "fits_after_truncation")
        );
        assert!(!verdict.counts_as_exhaustion);
    }

    #[test]
    fn only_the_ineffective_breaker_exhausts_an_overflow_over_the_window() {
        let verdict = evaluate_compaction_decision(&overflow(), &guard("ineffective"));
        assert_eq!(
            (
                verdict.action,
                verdict.counts_as_exhaustion,
                verdict.is_benign_deferral
            ),
            (CompactionAction::SkipGuard, true, false)
        );
        let fits = CompactionSnapshot {
            turn_fits_window: true,
            ..overflow()
        };
        assert!(!evaluate_compaction_decision(&fits, &guard("ineffective")).counts_as_exhaustion);
        assert_eq!(block_kind("ineffective"), BlockKind::Fatal);
        assert_eq!(block_kind("mystery:30"), BlockKind::Fatal);
    }

    #[test]
    fn unread_rows_defer_a_bounded_number_of_overflow_turns() {
        for deferrals in [0, 1] {
            let snapshot = CompactionSnapshot {
                overflow_deferrals: deferrals,
                ..overflow()
            };
            let verdict = evaluate_compaction_decision(&snapshot, &guard("unread_rows"));
            assert_eq!(
                (
                    verdict.action,
                    verdict.is_benign_deferral,
                    verdict.counts_as_exhaustion
                ),
                (CompactionAction::SkipGuard, true, false)
            );
        }
        for deferrals in [OVERFLOW_DEFERRAL_CAP, OVERFLOW_DEFERRAL_CAP + 5] {
            let snapshot = CompactionSnapshot {
                overflow_deferrals: deferrals,
                ..overflow()
            };
            let verdict = evaluate_compaction_decision(&snapshot, &guard("unread_rows"));
            assert_eq!(
                (
                    verdict.action,
                    verdict.is_benign_deferral,
                    verdict.counts_as_exhaustion
                ),
                (CompactionAction::SkipGuard, false, true)
            );
            assert_eq!(verdict.reason, "unread_rows:deferral_cap");
        }
    }

    #[test]
    fn a_self_clearing_latch_defers_an_overflow_without_limit() {
        for reason in ["cooldown:60", "structural_backoff:30", "rapid_refill"] {
            assert!(self_clearing(reason), "{reason}");
            let snapshot = CompactionSnapshot {
                overflow_deferrals: 10_000,
                ..overflow()
            };
            let verdict = evaluate_compaction_decision(&snapshot, &guard(reason));
            assert!(
                verdict.is_benign_deferral && !verdict.counts_as_exhaustion,
                "{reason}"
            );
            assert_eq!(
                verdict.action,
                if reason == "structural_backoff:30" {
                    CompactionAction::SkipGuard
                } else {
                    CompactionAction::SkipCooldown
                }
            );
        }
        assert!(!self_clearing("unread_rows"));
        assert!(!self_clearing("ineffective"));
    }

    #[test]
    fn automatic_compaction_waits_for_new_messages_but_overflow_does_not() {
        let mut guard = CompactionGuard {
            min_new_messages: 3,
            ..CompactionGuard::default()
        };
        let verdict = evaluate_compaction_decision(
            &CompactionSnapshot {
                new_messages_since_last_compaction: 1,
                ..snapshot(100_001)
            },
            &guard,
        );
        assert_eq!(
            (
                verdict.action,
                verdict.reason.as_str(),
                verdict.is_benign_deferral
            ),
            (CompactionAction::SkipCooldown, "too_few_new_messages", true)
        );
        guard.enabled = false;
        assert_eq!(
            evaluate_compaction_decision(&snapshot(100_001), &guard).reason,
            "disabled"
        );
        let overflowing = CompactionSnapshot {
            new_messages_since_last_compaction: 1,
            ..overflow()
        };
        assert_ne!(
            evaluate_compaction_decision(
                &overflowing,
                &CompactionGuard {
                    min_new_messages: 3,
                    ..CompactionGuard::default()
                }
            )
            .reason,
            "too_few_new_messages"
        );
    }

    #[test]
    fn prepared_and_native_routes_get_their_own_actions() {
        let pending = CompactionSnapshot {
            prepared_enabled: true,
            has_pending_prepared: true,
            turn_fits_window: true,
            ..snapshot(100_001)
        };
        assert_eq!(
            evaluate_compaction_decision(&pending, &CompactionGuard::default()).action,
            CompactionAction::PrepareBg
        );
        let over_window = CompactionSnapshot {
            has_pending_prepared: true,
            prepared_enabled: true,
            ..overflow()
        };
        assert_eq!(
            evaluate_compaction_decision(&over_window, &CompactionGuard::default()).action,
            CompactionAction::SplicePrepared
        );
        let native = CompactionSnapshot {
            strategy: CompactionStrategy::Native,
            ..overflow()
        };
        let verdict = evaluate_compaction_decision(&native, &CompactionGuard::default());
        assert_eq!(
            (verdict.action, verdict.reason.as_str()),
            (CompactionAction::NativeCompact, "overflow")
        );
        let verdict = evaluate_compaction_decision(&overflow(), &CompactionGuard::default());
        assert_eq!(
            (verdict.action, verdict.reason.as_str()),
            (CompactionAction::CompactSync, "overflow")
        );
    }

    #[test]
    fn only_consecutive_unread_rows_deferrals_spend_the_cap() {
        let mut streak = OverflowDeferralStreak::default();
        let expected = [
            OverflowDeferral::Lock,
            OverflowDeferral::Lock,
            OverflowDeferral::TransientBlock,
        ];
        for (signal, wanted) in [LOCK_SIGNAL, LOCK_SIGNAL, "unread_rows"]
            .into_iter()
            .zip(expected)
        {
            assert_eq!(deferred_turn(&mut streak, signal), Some(wanted));
        }
        assert_eq!(streak.get(), 1, "a lock wait clears the streak");
        assert_eq!(
            deferred_turn(&mut streak, LOCK_SIGNAL),
            Some(OverflowDeferral::Lock)
        );
        assert_eq!(streak.get(), 0);
        for _ in 0..OVERFLOW_DEFERRAL_CAP {
            assert_eq!(
                deferred_turn(&mut streak, "unread_rows"),
                Some(OverflowDeferral::TransientBlock)
            );
        }
        assert_eq!(streak.get(), OVERFLOW_DEFERRAL_CAP);
        assert_eq!(
            deferred_turn(&mut streak, "unread_rows"),
            None,
            "the cap is spent"
        );
        streak.clear();
        assert_eq!(
            deferred_turn(&mut streak, "unread_rows"),
            Some(OverflowDeferral::TransientBlock)
        );
        assert_eq!(deferred_turn(&mut streak, ""), None);
        let mut disabled = budget();
        disabled.enabled = false;
        assert_eq!(
            overflow_noop_deferral(WINDOW + 1, disabled, LOCK_SIGNAL, 0),
            None
        );
    }

    #[test]
    fn a_lock_wait_does_not_exhaust_an_overflow_turn() {
        let mut streak = OverflowDeferralStreak::default();
        for _ in 0..5 {
            assert_eq!(
                deferred_turn(&mut streak, LOCK_SIGNAL),
                Some(OverflowDeferral::Lock)
            );
        }
        assert_eq!(streak.get(), 0);
        assert_eq!(
            overflow_noop_deferral(WINDOW + 1, budget(), "ineffective", 0),
            None,
            "the breaker still exhausts"
        );
        assert_eq!(
            overflow_noop_deferral(WINDOW + 1, budget(), "cooldown:60", 0),
            Some(OverflowDeferral::TransientBlock)
        );
        assert_eq!(
            overflow_noop_deferral(WINDOW + 1, budget(), "unread_rows", OVERFLOW_DEFERRAL_CAP),
            None
        );
    }

    #[test]
    fn admission_handed_in_is_used_without_reading_the_latches_again() {
        let verdict =
            evaluate_with_admission(&overflow(), true, false, Some("structural_backoff:30"));
        assert_eq!(
            (
                verdict.action,
                verdict.reason.as_str(),
                verdict.is_benign_deferral
            ),
            (CompactionAction::SkipGuard, "structural_backoff:30", true)
        );
        let verdict = evaluate_with_admission(&overflow(), true, false, None);
        assert_eq!(verdict.reason, "blocked");
        let verdict = evaluate_with_admission(&snapshot(5), true, false, Some("ineffective"));
        assert_eq!(verdict.reason, "below_threshold");
    }

    #[test]
    fn a_healthy_lock_race_stays_deferred_but_a_broken_table_does_not() {
        let released = LostLockClaim {
            claim_raised: false,
            holder_on_record: false,
            re_claim: ReClaim::Won,
            holder_after_re_claim: false,
        };
        assert_eq!(classify_lock_race(released), super::LockRace::Contended);
        let another_holder = LostLockClaim {
            re_claim: ReClaim::Lost,
            holder_after_re_claim: true,
            ..released
        };
        assert_eq!(
            classify_lock_race(another_holder),
            super::LockRace::Contended
        );
        let held = LostLockClaim {
            holder_on_record: true,
            ..released
        };
        assert_eq!(classify_lock_race(held), super::LockRace::Contended);
        let broken = LostLockClaim {
            re_claim: ReClaim::Lost,
            ..released
        };
        assert_eq!(classify_lock_race(broken), super::LockRace::Unavailable);
        let raised = LostLockClaim {
            claim_raised: true,
            ..broken
        };
        assert_eq!(classify_lock_race(raised), super::LockRace::Unavailable);
        let re_claim_raised = LostLockClaim {
            re_claim: ReClaim::Raised,
            ..broken
        };
        assert_eq!(
            classify_lock_race(re_claim_raised),
            super::LockRace::Unavailable
        );
    }

    #[test]
    fn a_deferred_turn_resumes_until_the_waits_cap() {
        use super::{
            MAX_COMPACTION_WAITS, TRANSIENT_BLOCK_DEFERRAL, resume_after_compression_deferral,
        };
        assert_eq!(resume_after_compression_deferral(Some("lock"), 0), Some(1));
        assert_eq!(
            resume_after_compression_deferral(Some("unread_rows"), 2),
            Some(3)
        );
        assert_eq!(
            resume_after_compression_deferral(Some("lock"), MAX_COMPACTION_WAITS),
            None,
            "a turn overtaken by this many holders in a row ends deferred after all"
        );
        assert_eq!(resume_after_compression_deferral(None, 0), None);
        assert_eq!(
            resume_after_compression_deferral(Some(TRANSIENT_BLOCK_DEFERRAL), 0),
            None
        );
    }

    #[test]
    fn a_benign_verdict_names_its_hold_and_a_fatal_one_names_nothing() {
        use super::{LOCK_SIGNAL, compression_deferral_reason};
        let held = CompactionSnapshot {
            lock_held: true,
            turn_fits_window: true,
            ..snapshot(100_001)
        };
        let verdict = evaluate_compaction_decision(&held, &CompactionGuard::default());
        assert_eq!(
            compression_deferral_reason(&verdict).as_deref(),
            Some(LOCK_SIGNAL)
        );
        let blocked = evaluate_compaction_decision(&snapshot(100_001), &guard("ineffective"));
        assert!(compression_deferral_reason(&blocked).is_none());
        let transient = evaluate_compaction_decision(&snapshot(100_001), &guard("cooldown:60"));
        assert_eq!(
            compression_deferral_reason(&transient).as_deref(),
            Some("cooldown:60")
        );
    }
}
