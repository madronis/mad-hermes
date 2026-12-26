//! The per-chat budget for routine offers: one offer per chat, and at most
//! [`ROUTINE_OFFER_MAX_ASKS`] routine questions, even after the chat's agent
//! is rebuilt.
//!
//! The gateway rebuilds a chat's agent between messages, in testing always
//! before the second one, so a count kept on the agent object reset with
//! every rebuild and a chat could get a second card and more questions than
//! its budget allows. The count is therefore kept per session id in the
//! process ([`RoutineOfferLedger`]), keyed by the id every rebuilt handle
//! shares; a compression rotation that changes the chat's id carries the
//! budget along through [`RoutineOfferLedger::rekey`].
//!
//! The ledger is bounded: at most [`MAX_ROUTINE_OFFER_SESSIONS`] chats are
//! retained, and the oldest chat is dropped first, so a long-lived process
//! cannot grow the map without bound. Empty session ids are never tracked:
//! a handle without a session cannot be keyed, so its budget stays fresh.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{LazyLock, Mutex, PoisonError};

/// Routine questions one chat may be asked before further offers stop.
pub const ROUTINE_OFFER_MAX_ASKS: usize = 3;

/// Chats tracked in one process before the oldest is dropped.
pub const MAX_ROUTINE_OFFER_SESSIONS: usize = 1_000;

/// One chat's routine-offer accounting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoutineOfferState {
    /// Whether this chat was already offered a routine.
    pub offered: bool,
    /// Routine questions asked so far.
    pub asked: usize,
}

/// The process-wide routine-offer budget every rebuilt chat handle shares.
static SHARED_ROUTINE_OFFER_LEDGER: LazyLock<RoutineOfferLedger> =
    LazyLock::new(RoutineOfferLedger::new);

/// Return the process-wide routine-offer budget keyed by chat/session id.
///
/// A gateway rebuilds a chat's agent between messages, so the count must not
/// live on one handle. Every turn and approval path consults this instance;
/// compression rotates a chat's id through [`RoutineOfferLedger::rekey`].
#[must_use]
pub fn shared_routine_offer_ledger() -> &'static RoutineOfferLedger {
    &SHARED_ROUTINE_OFFER_LEDGER
}

/// Per-session routine-offer state, shared by every handle serving the chat.
#[derive(Debug, Default)]
pub struct RoutineOfferLedger {
    inner: Mutex<LedgerInner>,
}

#[derive(Debug, Default)]
struct LedgerInner {
    states: BTreeMap<String, RoutineOfferState>,
    insertion_order: VecDeque<String>,
}

impl RoutineOfferLedger {
    /// An empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// This chat's offer state.
    ///
    /// The lookup is by session id, so a rebuilt agent handle serving the
    /// same chat shares the budget with its predecessors. A chat without an
    /// id is never tracked and always reads fresh.
    #[must_use]
    pub fn state_for(&self, session_id: &str) -> RoutineOfferState {
        let session_id = session_id.trim();
        if session_id.is_empty() {
            return RoutineOfferState::default();
        }
        let inner = self.lock();
        inner.state_for(session_id)
    }

    /// Whether this chat may still be offered a routine: it was not offered
    /// yet and its question budget is not spent. Whether a finished task is
    /// worth repeating stays the caller's business.
    #[must_use]
    pub fn should_offer(&self, session_id: &str) -> bool {
        let state = self.state_for(session_id);
        !state.offered && state.asked < ROUTINE_OFFER_MAX_ASKS
    }

    /// Record that this chat was shown its one routine offer.
    pub fn record_offer(&self, session_id: &str) {
        self.update(session_id, |state| state.offered = true);
    }

    /// Record one routine question asked to this chat.
    pub fn record_ask(&self, session_id: &str) {
        self.update(session_id, RoutineOfferState::asked_once);
    }

    /// Carry one chat's budget to a new session id.
    ///
    /// A compression rotation moves a conversation to a new id; the offer
    /// budget follows the chat, so the rotated id starts where the old one
    /// stopped. The previous id no longer names the chat and reads fresh.
    pub fn rekey(&self, previous: &str, next: &str) {
        let previous = previous.trim();
        let next = next.trim();
        if previous.is_empty() || next.is_empty() || previous == next {
            return;
        }
        let mut inner = self.lock();
        let Some(state) = inner.remove(previous) else {
            return;
        };
        inner.insert_state(next.to_owned(), state);
    }

    /// Forget one chat entirely: its next offer starts from a fresh budget.
    pub fn forget(&self, session_id: &str) {
        let session_id = session_id.trim();
        if session_id.is_empty() {
            return;
        }
        let mut inner = self.lock();
        inner.remove(session_id);
    }

    /// Chats currently tracked.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().states.len()
    }

    /// Whether no chat is tracked.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn update(&self, session_id: &str, apply: impl FnOnce(&mut RoutineOfferState)) {
        let session_id = session_id.trim();
        if session_id.is_empty() {
            return;
        }
        let mut inner = self.lock();
        let mut state = inner.state_for(session_id);
        apply(&mut state);
        inner.insert_state(session_id.to_owned(), state);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LedgerInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl RoutineOfferState {
    fn asked_once(&mut self) {
        self.asked = self.asked.saturating_add(1);
    }
}

impl LedgerInner {
    /// The chat's state, defaulting fresh without mutating tracked entries.
    fn state_for(&self, session_id: &str) -> RoutineOfferState {
        self.states.get(session_id).copied().unwrap_or_default()
    }

    /// Set one chat's state, registering it as the newest tracked chat.
    fn insert_state(&mut self, session_id: String, state: RoutineOfferState) {
        if self.states.insert(session_id.clone(), state).is_none() {
            self.insertion_order.push_back(session_id);
        }
        while self.states.len() > MAX_ROUTINE_OFFER_SESSIONS
            && let Some(oldest) = self.insertion_order.pop_front()
        {
            self.states.remove(&oldest);
        }
    }

    /// Remove one chat's state wherever it sits in the retention order.
    fn remove(&mut self, session_id: &str) -> Option<RoutineOfferState> {
        self.insertion_order.retain(|tracked| tracked != session_id);
        self.states.remove(session_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rebuilt_agent_handle_shares_the_offered_state() {
        let ledger = RoutineOfferLedger::new();
        // The first handle serving the chat was offered its routine.
        ledger.record_offer("chat-1");
        assert!(!ledger.should_offer("chat-1"));

        // The gateway rebuilt the chat's agent between messages: the new
        // handle shares the same session id and therefore the same budget,
        // whatever task the next message finished.
        assert_eq!(
            ledger.state_for("chat-1"),
            RoutineOfferState {
                offered: true,
                asked: 0
            }
        );
        assert!(!ledger.should_offer("chat-1"));
    }

    #[test]
    fn a_new_chat_gets_its_own_budget_and_empty_ids_stay_untracked() {
        let ledger = RoutineOfferLedger::new();
        ledger.record_offer("chat-1");
        assert!(ledger.should_offer("chat-2"));
        assert!(ledger.should_offer("chat-3"));

        // A handle without a session id cannot be keyed: its budget reads
        // fresh and nothing is ever tracked for it.
        assert!(ledger.should_offer(""));
        ledger.record_offer("   ");
        ledger.record_ask("");
        assert!(ledger.should_offer(""));
        assert_eq!(ledger.state_for(" "), RoutineOfferState::default());
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn the_asked_budget_stops_further_offers() {
        let ledger = RoutineOfferLedger::new();
        for _ in 0..ROUTINE_OFFER_MAX_ASKS {
            ledger.record_ask("chat-1");
        }
        assert_eq!(
            ledger.state_for("chat-1"),
            RoutineOfferState {
                offered: false,
                asked: ROUTINE_OFFER_MAX_ASKS
            }
        );
        assert!(!ledger.should_offer("chat-1"));

        // Another chat is unaffected.
        assert!(ledger.should_offer("chat-2"));
    }

    #[test]
    fn the_budget_follows_a_chat_whose_compression_changed_its_id() {
        let ledger = RoutineOfferLedger::new();
        ledger.record_offer("old-id");
        assert!(!ledger.should_offer("old-id"));

        // The conversation moved to a new id: its budget comes along, and
        // the old id no longer names the chat.
        ledger.rekey("old-id", "new-id");
        assert!(!ledger.should_offer("new-id"));
        assert_eq!(ledger.state_for("old-id"), RoutineOfferState::default());

        // Rekeying an unknown chat registers nothing, and neither does a
        // rekey onto the same id.
        ledger.rekey("missing", "elsewhere");
        ledger.rekey("new-id", "new-id");
        assert_eq!(ledger.len(), 1);
    }

    #[test]
    fn forgetting_a_chat_resets_its_budget() {
        let ledger = RoutineOfferLedger::new();
        ledger.record_offer("chat-1");
        ledger.forget("chat-1");
        assert!(ledger.should_offer("chat-1"));
        assert_eq!(ledger.len(), 0);
        ledger.forget("");
        assert_eq!(ledger.len(), 0);
    }

    #[test]
    fn the_shared_ledger_follows_a_chat_across_a_compression_id_rotation() {
        let ledger = shared_routine_offer_ledger();
        let old = "shared-routine-rotation-old";
        let next = "shared-routine-rotation-new";
        ledger.record_offer(old);
        assert!(!ledger.should_offer(old));
        ledger.rekey(old, next);
        assert!(!ledger.should_offer(next));
        assert!(ledger.should_offer(old));
        ledger.forget(next);
    }

    #[test]
    fn the_oldest_chat_is_dropped_past_the_cap() {
        let ledger = RoutineOfferLedger::new();
        for index in 0..MAX_ROUTINE_OFFER_SESSIONS {
            let session_id = format!("chat-{index}");
            ledger.record_offer(&session_id);
        }
        assert_eq!(ledger.len(), MAX_ROUTINE_OFFER_SESSIONS);
        assert!(!ledger.should_offer("chat-0"));

        // One chat past the cap drops the oldest tracked chat first.
        ledger.record_offer("chat-fresh");
        assert_eq!(ledger.len(), MAX_ROUTINE_OFFER_SESSIONS);
        assert!(ledger.should_offer("chat-0"));
        assert_eq!(
            ledger.state_for("chat-0"),
            RoutineOfferState::default(),
            "the evicted chat reads fresh again"
        );
        assert!(!ledger.should_offer("chat-fresh"));
    }
}
