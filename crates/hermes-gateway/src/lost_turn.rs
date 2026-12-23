//! Discard and boot recovery for a turn whose worker was lost.
//!
//! A lost worker leaves its admission `unknown`. A drain that ran the turn can
//! settle it itself, or pause and wait for another recovery pass. A person's
//! `/discard` may arrive before that exit, between its read and its pause, or
//! while the pause releases its waiters. In every case the followers already
//! queued behind the lost turn must run in the same drain instead of waiting
//! for an unrelated wake. A boot recovery pass that loses the settle race to a
//! concurrent pass must also run the chat's queue.
//!
//! A drain never settles a queued follower before it executes: the drain
//! claims ONE admission at a time as `Running`, settles it only after its turn
//! returned successfully, and requeues it on error or interruption so the
//! message stays recoverable for a later drain. Later admissions stay
//! `Queued` until their turn comes.
//!
//! The state machine is deterministic: no clocks, no tasks, and no I/O. The
//! gateway drives it from its admission store and wake channel.

use std::collections::BTreeSet;

/// State of one admission in the recovery model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LostAdmissionState {
    /// Waiting behind an earlier turn.
    Queued,
    /// Currently owned by a drain.
    Running,
    /// The worker exited without settling the turn.
    Unknown,
    /// Resolved with a terminal status; it never runs again.
    Settled,
}

/// One queued admission and its current state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostAdmission {
    /// Admission identifier, unique within the chat.
    pub id: String,
    /// Text the admission will run.
    pub text: String,
    /// Current lifecycle state.
    pub state: LostAdmissionState,
    /// Whether the admission is a queued follower the chat sent behind a lost
    /// turn, as opposed to the turn pipeline's own head admission. A queued
    /// follower that fails or is interrupted requeues so its message stays
    /// recoverable; a head admission whose worker was lost turns `Unknown`.
    pub from_queue: bool,
}

/// When a `/discard` lands relative to the lost worker's exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiscardTiming {
    /// No discard landed during this exit.
    None,
    /// The turn was already discarded before the drain read its row.
    BeforeRead,
    /// The discard committed while the drain's re-read ran off the loop.
    DuringRead,
    /// The discard committed while the pause released its waiters.
    AfterPause,
}

/// What one drain or recovery pass did with the queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LostTurnOutcome {
    /// The queue may run: the drain claims one follower at a time as it
    /// executes, settling each only after its turn succeeded.
    Runnable,
    /// The lost turn is still unresolved, so the queue stays paused.
    Paused,
}

/// What a boot recovery pass found when it re-read the lost turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootRecovery {
    /// Another pass settled the lost turn before this one could.
    AnotherPassSettled,
    /// The admission is still unknown right now.
    Unresolved,
}

/// The admission queue for one chat, with its lost-turn recovery state.
///
/// The queue is FIFO. A drain takes the first queued admission, and a lost
/// turn stays in place as `Unknown` while its followers keep their positions.
#[derive(Debug, Default)]
pub struct LostTurnRecovery {
    rows: Vec<LostAdmission>,
    running: Option<String>,
    /// A wake arrived while a read was in flight; one last on-loop read is due.
    rescan: bool,
    claimed: Vec<String>,
    notices: BTreeSet<String>,
    withdrawn_cards: BTreeSet<String>,
}

impl LostTurnRecovery {
    /// Construct an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one head admission to the tail of the queue.
    ///
    /// Returns `false` when the identifier is already present; admissions are
    /// idempotent by identifier.
    pub fn submit(&mut self, id: impl Into<String>, text: impl Into<String>) -> bool {
        self.push_admission(id, text, false)
    }

    /// Add one queued follower behind the lost turn to the tail of the queue.
    ///
    /// Returns `false` when the identifier is already present; admissions are
    /// idempotent by identifier.
    pub fn submit_follower(&mut self, id: impl Into<String>, text: impl Into<String>) -> bool {
        self.push_admission(id, text, true)
    }

    fn push_admission(
        &mut self,
        id: impl Into<String>,
        text: impl Into<String>,
        from_queue: bool,
    ) -> bool {
        let id = id.into();
        if self.rows.iter().any(|row| row.id == id) {
            return false;
        }
        self.rows.push(LostAdmission {
            id,
            text: text.into(),
            state: LostAdmissionState::Queued,
            from_queue,
        });
        true
    }

    /// Claim the first queued admission for a drain.
    pub fn begin_next(&mut self) -> Option<String> {
        if self.running.is_some() {
            return None;
        }
        let row = self
            .rows
            .iter_mut()
            .find(|row| row.state == LostAdmissionState::Queued)?;
        row.state = LostAdmissionState::Running;
        self.running = Some(row.id.clone());
        Some(row.id.clone())
    }

    /// Claim the first queued follower for execution by a drain.
    ///
    /// Only one admission at a time is `Running`, and only after its turn
    /// returned successfully does the drain settle it; later followers keep
    /// their `Queued` positions until their turn comes.
    pub fn claim_next_follower(&mut self) -> Option<String> {
        let id = self.begin_next()?;
        self.claimed.push(id.clone());
        self.rows
            .iter()
            .find(|row| row.id == id)
            .map(|row| row.text.clone())
    }

    /// The identifier of the currently running admission.
    #[must_use]
    pub fn running_admission(&self) -> Option<&str> {
        self.running.as_deref()
    }

    /// Whether the running admission is a queued follower.
    #[must_use]
    pub fn running_from_queue(&self) -> bool {
        self.running
            .as_deref()
            .and_then(|id| self.rows.iter().find(|row| row.id == id))
            .is_some_and(|row| row.from_queue)
    }

    /// Record that the running worker exited without settling its turn.
    ///
    /// A head admission turns `Unknown`, pausing the chat's queue behind it
    /// until a `/discard` or a recovery pass settles it. A queued follower
    /// requeues instead: its text is fully known, so the message stays
    /// recoverable for the next drain rather than blocking the queue behind
    /// an admission whose prompt can simply run again.
    pub fn lose_running(&mut self) -> Option<String> {
        let id = self.running.take()?;
        let from_queue = self
            .rows
            .iter()
            .find(|row| row.id == id)
            .is_some_and(|row| row.from_queue);
        if let Some(row) = self.rows.iter_mut().find(|row| row.id == id) {
            row.state = if from_queue {
                LostAdmissionState::Queued
            } else {
                LostAdmissionState::Unknown
            };
        }
        Some(id)
    }

    /// Settle the running admission after its worker returned successfully.
    pub fn settle_running(&mut self) {
        let Some(id) = self.running.take() else {
            return;
        };
        if let Some(row) = self.rows.iter_mut().find(|row| row.id == id) {
            row.state = LostAdmissionState::Settled;
        }
    }

    /// Settle or requeue the running admission after its worker returned.
    ///
    /// A queued follower whose turn failed or was interrupted is requeued so
    /// its message stays recoverable for a later drain; a head admission
    /// settles, because its outcome was reported to the chat. A successful
    /// turn always settles.
    pub fn settle_running_after_turn(&mut self, succeeded: bool) {
        if !succeeded && self.running_from_queue() {
            self.requeue_running();
            return;
        }
        self.settle_running();
    }

    /// Put the running admission back to the tail state it came from.
    ///
    /// The admission returns to `Queued` in its original queue position, so
    /// the message runs again in the next drain instead of being lost.
    pub fn requeue_running(&mut self) -> Option<String> {
        let id = self.running.take()?;
        if let Some(row) = self.rows.iter_mut().find(|row| row.id == id) {
            row.state = LostAdmissionState::Queued;
        }
        Some(id)
    }

    /// Settle every lost turn, as `/discard` does.
    ///
    /// A repeated withdrawal finds nothing left to settle and returns `0`
    /// instead of failing. Settling a lost turn also marks this drain for a
    /// rescan, because its wake found a drain that was already running.
    pub fn discard_lost_turns(&mut self) -> usize {
        let mut discarded = 0_usize;
        for row in &mut self.rows {
            if row.state == LostAdmissionState::Unknown {
                row.state = LostAdmissionState::Settled;
                self.notices.insert(row.id.clone());
                discarded = discarded.saturating_add(1);
            }
        }
        if discarded > 0 {
            self.rescan = true;
        }
        discarded
    }

    /// Settle lost turns as an unattended recovery pass does, telling the chat once.
    pub fn settle_unattended_unknown(&mut self) -> bool {
        let discarded = self.discard_lost_turns();
        discarded > 0
    }

    /// Whether any admission is still [`LostAdmissionState::Unknown`].
    #[must_use]
    pub fn unknown_admission_current(&self) -> bool {
        self.rows
            .iter()
            .any(|row| row.state == LostAdmissionState::Unknown)
    }

    /// Whether a drain currently owns the running admission.
    ///
    /// A session whose worker is still running is not paused: its admission
    /// settles when the worker returns, or turns unknown when it is lost.
    #[must_use]
    pub fn running_admission_current(&self) -> bool {
        self.running.is_some()
    }

    /// Note that new input arrived while a read was in flight.
    ///
    /// A wake only marks the running drain. It never resolves the turn and
    /// never runs a follower on its own.
    pub fn wake(&mut self) {
        self.rescan = true;
    }

    /// Whether a wake arrived while a read was in flight.
    ///
    /// A wake retires nothing by itself: it asks the drain for one last read on
    /// the loop.
    #[must_use]
    pub fn rescan_requested(&self) -> bool {
        self.rescan
    }

    /// Finish the drain of a lost worker.
    ///
    /// The row is re-read before the pause. A `/discard` that landed before the
    /// read, during the read, or after the pause resolves the row, so the
    /// followers may run. A turn that is still unknown pauses after that one
    /// read, however many wakes arrived.
    pub fn exit_lost_worker(&mut self, timing: DiscardTiming, wakes: u32) -> LostTurnOutcome {
        if timing == DiscardTiming::BeforeRead {
            self.discard_lost_turns();
        }
        for _ in 0..wakes {
            self.wake();
        }
        if timing == DiscardTiming::DuringRead {
            self.discard_lost_turns();
        }
        if !self.unknown_admission_current() {
            self.rescan = false;
            return self.run_queue();
        }
        if timing == DiscardTiming::AfterPause {
            // The discard's wake found this drain still running: settle the row
            // after the pause and keep the drain going.
            self.discard_lost_turns();
            self.rescan = false;
            return self.run_queue();
        }
        LostTurnOutcome::Paused
    }

    /// Recover a chat at boot after a lost turn.
    ///
    /// A concurrent pass may settle the row between the recovery pass's first
    /// read and its settle call. The second read then finds nothing unknown and
    /// the chat's queue may run. A row that is still unknown right now keeps the
    /// queue paused.
    pub fn recover_at_boot(&mut self, recovery: BootRecovery) -> LostTurnOutcome {
        if self.unknown_admission_current() && recovery == BootRecovery::AnotherPassSettled {
            self.settle_unknown_by_other_pass();
        }
        if self.unknown_admission_current() {
            return LostTurnOutcome::Paused;
        }
        self.run_queue()
    }

    /// Withdraw one suggestion card.
    ///
    /// The card's queue check and the message's arrival can both observe the
    /// same card, so the owner may send the same withdrawal twice. The second
    /// withdrawal is accepted and reports that nothing was left to withdraw.
    pub fn withdraw_suggestion(&mut self, card_id: &str) -> bool {
        !card_id.is_empty() && self.withdrawn_cards.insert(card_id.to_owned())
    }

    /// Current state of one admission.
    #[must_use]
    pub fn state(&self, id: &str) -> Option<LostAdmissionState> {
        self.rows
            .iter()
            .find(|row| row.id == id)
            .map(|row| row.state)
    }

    /// Text of every admission still waiting to run, in queue order.
    #[must_use]
    pub fn queued_texts(&self) -> Vec<&str> {
        self.rows
            .iter()
            .filter(|row| row.state == LostAdmissionState::Queued)
            .map(|row| row.text.as_str())
            .collect()
    }

    /// Texts this recovery instance claimed for execution, in order.
    #[must_use]
    pub fn claimed(&self) -> &[String] {
        &self.claimed
    }

    /// Whether a recovery notice was already sent for `id`.
    #[must_use]
    pub fn notice_sent(&self, id: &str) -> bool {
        self.notices.contains(id)
    }

    /// Whether the queue holds a claimable follower: an admission `Queued`
    /// behind no unresolved lost turn and no drain already claiming one.
    #[must_use]
    pub fn has_claimable_follower(&self) -> bool {
        !self.unknown_admission_current()
            && self.running.is_none()
            && self
                .rows
                .iter()
                .any(|row| row.state == LostAdmissionState::Queued)
    }

    fn settle_unknown_by_other_pass(&mut self) {
        for row in &mut self.rows {
            if row.state == LostAdmissionState::Unknown {
                row.state = LostAdmissionState::Settled;
            }
        }
    }

    fn run_queue(&mut self) -> LostTurnOutcome {
        // The queue is runnable when nothing is unknown; the drain claims one
        // follower at a time as it executes, so no admission is settled here
        // and no follower's message can be lost to an execution failure.
        if self.unknown_admission_current() {
            return LostTurnOutcome::Paused;
        }
        self.rescan = false;
        LostTurnOutcome::Runnable
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        BootRecovery, DiscardTiming, LostAdmissionState, LostTurnOutcome, LostTurnRecovery,
    };

    fn lost_with_follower() -> LostTurnRecovery {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.submit("head", "HEAD"));
        assert!(recovery.submit_follower("follower", "FOLLOWER"));
        assert_eq!(recovery.begin_next().as_deref(), Some("head"));
        assert_eq!(recovery.lose_running().as_deref(), Some("head"));
        recovery
    }

    #[test]
    fn a_worker_that_returns_normally_settles_its_admission() {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.submit("head", "HEAD"));
        assert!(recovery.submit_follower("follower", "FOLLOWER"));
        assert_eq!(recovery.begin_next().as_deref(), Some("head"));
        recovery.settle_running_after_turn(true);

        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Settled));
        assert!(!recovery.unknown_admission_current());
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::None, 0),
            LostTurnOutcome::Runnable,
            "a returned worker leaves the queue running, not lost"
        );
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));
    }

    #[test]
    fn a_discard_that_beats_the_lost_exit_runs_the_queued_follower() {
        let mut recovery = lost_with_follower();
        assert_eq!(recovery.discard_lost_turns(), 1);
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::BeforeRead, 0),
            LostTurnOutcome::Runnable
        );
        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Settled));
        // The follower is only claimed, never settled before it executed.
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));
        assert_eq!(
            recovery.state("follower"),
            Some(LostAdmissionState::Running)
        );
    }

    #[test]
    fn a_discard_during_the_read_gets_one_last_read_and_runs_the_follower() {
        let mut recovery = lost_with_follower();
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::DuringRead, 1),
            LostTurnOutcome::Runnable
        );
    }

    #[test]
    fn a_discard_after_the_pause_keeps_the_drain_running() {
        let mut recovery = lost_with_follower();
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::AfterPause, 1),
            LostTurnOutcome::Runnable
        );
    }

    #[test]
    fn an_unresolved_lost_turn_pauses_however_many_messages_arrive() {
        let mut recovery = lost_with_follower();
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::None, 100),
            LostTurnOutcome::Paused
        );
        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Unknown));
        assert_eq!(recovery.queued_texts(), vec!["FOLLOWER"]);
    }

    #[test]
    fn an_execution_error_on_the_first_follower_preserves_every_follower() {
        let mut recovery = lost_with_follower();
        assert_eq!(recovery.discard_lost_turns(), 1);
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::AfterPause, 0),
            LostTurnOutcome::Runnable
        );
        assert!(recovery.submit_follower("follower-2", "SECOND"));
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));

        // The follower's turn failed: it requeues instead of settling, and the
        // later follower keeps its queued position, so both messages stay
        // recoverable for the next drain.
        recovery.settle_running_after_turn(false);
        assert_eq!(
            recovery.state("follower"),
            Some(LostAdmissionState::Queued),
            "a failed follower must be preserved for subsequent recovery"
        );
        assert_eq!(
            recovery.state("follower-2"),
            Some(LostAdmissionState::Queued),
            "a later follower must stay queued behind a failed one"
        );

        // The next drain claims the requeued follower first, in queue order.
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));
        recovery.settle_running_after_turn(true);
        assert_eq!(
            recovery.state("follower"),
            Some(LostAdmissionState::Settled)
        );
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("SECOND"));
    }

    #[test]
    fn an_interrupted_queued_follower_requeues_and_stays_recoverable() {
        let mut recovery = lost_with_follower();
        assert_eq!(recovery.discard_lost_turns(), 1);
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::AfterPause, 0),
            LostTurnOutcome::Runnable
        );
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));

        // The worker vanished mid-execution: the follower's text is fully
        // known, so it requeues instead of turning unknown and pausing the
        // queue behind an admission whose prompt can simply run again.
        assert_eq!(recovery.lose_running().as_deref(), Some("follower"));
        assert_eq!(recovery.state("follower"), Some(LostAdmissionState::Queued));
        assert!(!recovery.unknown_admission_current());
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));
    }

    #[test]
    fn a_failed_head_admission_settles_because_its_outcome_was_reported() {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.submit("head", "HEAD"));
        assert!(recovery.submit_follower("follower", "FOLLOWER"));
        assert_eq!(recovery.begin_next().as_deref(), Some("head"));
        recovery.settle_running_after_turn(false);
        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Settled));
    }

    #[test]
    fn a_repeated_withdrawal_of_the_same_suggestion_card_is_accepted() {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.withdraw_suggestion("card-1"));
        assert!(
            !recovery.withdraw_suggestion("card-1"),
            "the second withdrawal has nothing left to withdraw but must not fail"
        );
        assert!(!recovery.withdraw_suggestion(""));
    }

    #[test]
    fn a_repeated_discard_is_idempotent() {
        let mut recovery = lost_with_follower();
        assert_eq!(recovery.discard_lost_turns(), 1);
        assert_eq!(recovery.discard_lost_turns(), 0);
        assert!(recovery.notice_sent("head"));
    }

    #[test]
    fn a_boot_recovery_pass_that_loses_the_settle_race_runs_the_queue() {
        let mut recovery = lost_with_follower();
        assert_eq!(
            recovery.recover_at_boot(BootRecovery::AnotherPassSettled),
            LostTurnOutcome::Runnable
        );
        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Settled));
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FOLLOWER"));
    }

    #[test]
    fn a_boot_recovery_pass_with_an_unresolved_batch_stays_paused() {
        let mut recovery = lost_with_follower();
        assert_eq!(
            recovery.recover_at_boot(BootRecovery::Unresolved),
            LostTurnOutcome::Paused
        );
        assert_eq!(recovery.state("head"), Some(LostAdmissionState::Unknown));
        assert_eq!(recovery.queued_texts(), vec!["FOLLOWER"]);
    }

    #[test]
    fn a_settled_chat_resumes_with_one_notice() {
        let mut recovery = lost_with_follower();
        assert!(recovery.settle_unattended_unknown());
        assert!(!recovery.settle_unattended_unknown());
        assert!(recovery.notice_sent("head"));
    }

    #[test]
    fn duplicate_admissions_are_ignored_by_identifier() {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.submit("same", "first"));
        assert!(!recovery.submit("same", "second"));
        assert!(!recovery.submit_follower("same", "third"));
        assert_eq!(recovery.queued_texts(), vec!["first"]);
    }

    #[test]
    fn a_single_claim_at_a_time_leaves_later_followers_queued() {
        let mut recovery = LostTurnRecovery::new();
        assert!(recovery.submit("head", "HEAD"));
        assert!(recovery.submit_follower("first", "FIRST"));
        assert!(recovery.submit_follower("second", "SECOND"));
        assert_eq!(recovery.begin_next().as_deref(), Some("head"));
        assert_eq!(recovery.lose_running().as_deref(), Some("head"));
        assert_eq!(recovery.discard_lost_turns(), 1);
        assert_eq!(
            recovery.exit_lost_worker(DiscardTiming::None, 0),
            LostTurnOutcome::Runnable
        );

        // Claiming one follower never settles or claims the rest.
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("FIRST"));
        assert!(
            recovery.claim_next_follower().is_none(),
            "a second claim while one runs must not double-execute"
        );
        assert_eq!(recovery.state("second"), Some(LostAdmissionState::Queued));
        recovery.settle_running_after_turn(true);
        assert_eq!(recovery.claim_next_follower().as_deref(), Some("SECOND"));
        recovery.settle_running_after_turn(true);
        assert!(!recovery.has_claimable_follower());
        assert_eq!(recovery.claimed(), ["first", "second"]);
    }
}
