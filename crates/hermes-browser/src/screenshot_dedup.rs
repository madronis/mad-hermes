//! Session-scoped ledger of the screenshots a model has actually been shown.
//!
//! A capture that repeats the exact pixels of one already delivered for the
//! same session and target is answered with text metadata instead of a second
//! copy of the image. The ledger keeps that omission honest:
//!
//! * A frame counts as seen only after an explicit delivery confirmation
//!   ([`ScreenshotLedger::commit`] or [`ScreenshotLedger::confirm`]) records it,
//!   so a capture that never reached the model is delivered again.
//! * A ticket whose call was abandoned ([`DeliveryTicket::abandon`]) is void,
//!   whichever of the abandon and the commit happened first, and a late commit
//!   never replaces the record of a newer delivery.
//! * A request that stripped the image ([`ScreenshotLedger::forget`]) drops the
//!   record and any pending ticket, so the next identical capture delivers the
//!   frame again.
//! * Omissions are bounded by [`MAX_CONSECUTIVE_OMISSIONS`], so compaction or a
//!   resumed session cannot leave the model with a note and no pixels.
//! * A sessionless capture never dedups, and both the session and pending
//!   ticket tables are bounded.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use sha2::{Digest, Sha256};

/// Consecutive omissions allowed for one unchanged frame.
///
/// The next identical capture re-delivers the pixels: the note that replaced
/// the image can outlive the image once the transcript is compacted or resumed.
pub const MAX_CONSECUTIVE_OMISSIONS: u32 = 2;

/// Sessions tracked at once; the least recently recorded session is evicted.
pub const MAX_TRACKED_SESSIONS: usize = 64;

/// Unconfirmed delivery tickets retained at once.
const MAX_PENDING_TICKETS: usize = 64;

/// Identity of one captured frame: the image digest plus the capture target.
///
/// Two captures dedup only when the pixels and the target both match, so a
/// viewport frame never suppresses a full-page one (or another window).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameKey {
    digest: String,
    target: String,
}

impl FrameKey {
    /// Build the identity of `image_base64` captured for `target`.
    ///
    /// The digest is a SHA-256 hex string; it identifies the pixels without
    /// retaining them and is never surfaced in tool output.
    #[must_use]
    pub fn new(image_base64: &str, target: &str) -> Self {
        Self {
            digest: hex::encode(Sha256::digest(image_base64.as_bytes())),
            target: target.to_owned(),
        }
    }

    /// Hex SHA-256 of the captured image payload.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Capture target this frame belongs to.
    #[must_use]
    pub fn target(&self) -> &str {
        &self.target
    }
}

/// One capture awaiting delivery confirmation.
///
/// Obtaining a ticket is not delivery: the caller holds it while building the
/// response and confirms it only after the image is in that response. Dropping
/// the ticket without confirmation leaves the frame unrecorded, so the next
/// identical capture delivers it again.
#[derive(Debug, Clone)]
pub struct DeliveryTicket {
    id: String,
    session: String,
    frame: FrameKey,
    tracked: bool,
    abandoned: Arc<AtomicBool>,
}

impl DeliveryTicket {
    fn new(session: &str, frame: FrameKey, tracked: bool) -> Self {
        Self {
            id: next_delivery_ticket_id(),
            session: session.to_owned(),
            frame,
            tracked,
            abandoned: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Opaque identifier a caller can return to confirm the delivery.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Session this ticket belongs to (empty when the capture is sessionless).
    #[must_use]
    pub fn session(&self) -> &str {
        &self.session
    }

    /// Frame this ticket would record.
    #[must_use]
    pub fn frame(&self) -> &FrameKey {
        &self.frame
    }

    /// Whether a commit through this ticket records anything.
    ///
    /// False for a sessionless capture, which never dedups.
    #[must_use]
    pub const fn is_tracked(&self) -> bool {
        self.tracked
    }

    /// Mark the call that produced this frame abandoned.
    ///
    /// A stopped or timed-out call may still finish its capture; its frame must
    /// never count as delivered. Returns `true` on the first abandon.
    pub fn abandon(&self) -> bool {
        !self.abandoned.swap(true, Ordering::SeqCst)
    }

    /// Whether this ticket has been abandoned.
    #[must_use]
    pub fn is_abandoned(&self) -> bool {
        self.abandoned.load(Ordering::SeqCst)
    }
}

/// Return a process-unique opaque delivery ticket identifier.
fn next_delivery_ticket_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    format!("{:016x}", NEXT.fetch_add(1, Ordering::Relaxed))
}

/// What one capture should do with its image.
#[derive(Debug, Clone)]
pub enum ScreenshotDelivery {
    /// Deliver the pixels; confirm the ticket after the model receives them.
    Deliver(DeliveryTicket),
    /// Omit the pixels: this frame was already delivered for this session.
    Omit {
        /// Consecutive omissions so far, including this one.
        streak: u32,
    },
}

/// One recorded delivery.
#[derive(Debug, Clone)]
struct Record {
    frame: FrameKey,
    ticket: String,
    streak: u32,
    abandoned: Option<Arc<AtomicBool>>,
}

impl Record {
    fn is_void(&self) -> bool {
        self.abandoned
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::SeqCst))
    }
}

/// Ledger state guarded by one mutex.
#[derive(Debug, Default)]
struct LedgerState {
    records: HashMap<String, Record>,
    order: VecDeque<String>,
    pending: HashMap<String, DeliveryTicket>,
    pending_order: VecDeque<String>,
}

impl LedgerState {
    fn record_delivery(&mut self, session: &str, record: Record) {
        if !self.records.contains_key(session) {
            while self.records.len() >= MAX_TRACKED_SESSIONS {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                self.records.remove(&oldest);
            }
        }
        self.records.insert(session.to_owned(), record);
        self.order.retain(|queued| queued != session);
        self.order.push_back(session.to_owned());
    }

    /// Drop every unconfirmed ticket for one session.
    fn discard_pending_for_session(&mut self, session: &str) -> bool {
        let stale: Vec<String> = self
            .pending
            .values()
            .filter(|ticket| ticket.session == session)
            .map(|ticket| ticket.id.clone())
            .collect();
        for id in &stale {
            self.pending_order.retain(|queued| queued != id);
            self.pending.remove(id);
        }
        !stale.is_empty()
    }

    /// Retain one unconfirmed ticket, superseding older tickets for its session.
    fn track_pending(&mut self, ticket: &DeliveryTicket) {
        self.discard_pending_for_session(ticket.session.as_str());
        while self.pending.len() >= MAX_PENDING_TICKETS {
            let Some(oldest) = self.pending_order.pop_front() else {
                break;
            };
            self.pending.remove(&oldest);
        }
        self.pending.insert(ticket.id.clone(), ticket.clone());
        self.pending_order.push_back(ticket.id.clone());
    }

    fn take_pending(&mut self, id: &str) -> Option<DeliveryTicket> {
        self.pending_order.retain(|queued| queued != id);
        self.pending.remove(id)
    }

    fn take_pending_for_session(&mut self, session: &str, id: &str) -> Option<DeliveryTicket> {
        if self
            .pending
            .get(id)
            .is_none_or(|ticket| ticket.session != session)
        {
            return None;
        }
        self.take_pending(id)
    }
}

/// Session-scoped screenshot delivery ledger.
#[derive(Debug, Default)]
pub struct ScreenshotLedger {
    state: Mutex<LedgerState>,
}

impl ScreenshotLedger {
    /// Build an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decide whether one capture is delivered or omitted.
    ///
    /// A hit increments the omission streak and keeps the record; any miss (new
    /// pixels, new target, streak exhausted, void record) drops the record and
    /// any older pending ticket for the session, so nothing counts as seen
    /// until delivery is explicitly confirmed with [`Self::commit`] or
    /// [`Self::confirm`].
    #[must_use]
    pub fn observe(&self, session: &str, frame: FrameKey) -> ScreenshotDelivery {
        if session.is_empty() {
            return ScreenshotDelivery::Deliver(DeliveryTicket::new(session, frame, false));
        }
        let mut state = self.lock();
        let mut omission = None;
        if let Some(record) = state.records.get_mut(session)
            && !record.is_void()
            && record.frame == frame
            && record.streak < MAX_CONSECUTIVE_OMISSIONS
        {
            record.streak += 1;
            omission = Some(record.streak);
        }
        if let Some(streak) = omission {
            return ScreenshotDelivery::Omit { streak };
        }
        state.records.remove(session);
        state.discard_pending_for_session(session);
        let ticket = DeliveryTicket::new(session, frame, true);
        state.track_pending(&ticket);
        ScreenshotDelivery::Deliver(ticket)
    }

    /// Record the frame as seen because the model received its image.
    ///
    /// Returns `false` without writing when the ticket is sessionless,
    /// abandoned, or no longer pending: a late worker must not claim a
    /// delivery it never made, and a superseded ticket must not replace the
    /// record of a newer capture.
    pub fn commit(&self, ticket: &DeliveryTicket) -> bool {
        if !ticket.tracked || ticket.is_abandoned() {
            return false;
        }
        let mut state = self.lock();
        if state.take_pending(ticket.id.as_str()).is_none() {
            return false;
        }
        state.record_delivery(
            ticket.session.as_str(),
            Record {
                frame: ticket.frame.clone(),
                ticket: ticket.id.clone(),
                streak: 0,
                abandoned: Some(Arc::clone(&ticket.abandoned)),
            },
        );
        true
    }

    /// Confirm a pending delivery by its opaque ticket identifier.
    ///
    /// The caller must have put the image in the response handed to the model.
    /// A missing, superseded, abandoned, or wrong-session ticket records
    /// nothing, so an unconfirmed capture can never suppress a later identical
    /// capture.
    pub fn confirm(&self, session: &str, ticket_id: &str) -> bool {
        let mut state = self.lock();
        let Some(ticket) = state.take_pending_for_session(session, ticket_id) else {
            return false;
        };
        if !ticket.tracked || ticket.is_abandoned() {
            return false;
        }
        state.record_delivery(
            ticket.session.as_str(),
            Record {
                frame: ticket.frame.clone(),
                ticket: ticket.id.clone(),
                streak: 0,
                abandoned: Some(Arc::clone(&ticket.abandoned)),
            },
        );
        true
    }

    /// Forget the frame recorded for `session` without touching other sessions.
    ///
    /// Called when a request-level image strip dropped a tool screenshot (the
    /// model never saw it, so the next identical capture must deliver it), and
    /// when a person takes control of the screen. It also invalidates a pending
    /// ticket so a late confirmation cannot recreate the record.
    pub fn forget(&self, session: &str) -> bool {
        let mut state = self.lock();
        state.order.retain(|queued| queued != session);
        let had_record = state.records.remove(session).is_some();
        let had_pending = state.discard_pending_for_session(session);
        had_record || had_pending
    }

    /// Forget only the delivery or pending confirmation carrying `ticket`.
    ///
    /// A stale ticket never removes a newer delivery or pending capture. When
    /// both exist, only the matching one is removed and the other stays intact.
    pub fn forget_delivered_screenshot(&self, session: &str, ticket: &str) -> bool {
        let mut state = self.lock();
        if state.take_pending_for_session(session, ticket).is_some() {
            return true;
        }
        if state
            .records
            .get(session)
            .is_none_or(|record| record.ticket != ticket)
        {
            return false;
        }
        state.records.remove(session);
        state.order.retain(|queued| queued != session);
        true
    }

    /// Forget every recorded frame and pending confirmation.
    pub fn forget_all(&self) {
        let mut state = self.lock();
        state.records.clear();
        state.order.clear();
        state.pending.clear();
        state.pending_order.clear();
    }

    /// Number of sessions currently holding a record.
    #[must_use]
    pub fn tracked_sessions(&self) -> usize {
        self.lock().records.len()
    }

    /// Lock the ledger, recovering from a poisoned writer.
    ///
    /// The guarded state is a self-contained table, so a panic in another
    /// thread leaves it consistent: recovering is safer than failing every
    /// later capture.
    fn lock(&self) -> std::sync::MutexGuard<'_, LedgerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn frame(image: &str, target: &str) -> FrameKey {
        FrameKey::new(image, target)
    }

    fn ticket_of(delivery: ScreenshotDelivery) -> DeliveryTicket {
        match delivery {
            ScreenshotDelivery::Deliver(ticket) => ticket,
            ScreenshotDelivery::Omit { streak } => {
                panic!("expected a delivery, got an omission of {streak}")
            }
        }
    }

    fn omission_of(delivery: &ScreenshotDelivery) -> u32 {
        match delivery {
            ScreenshotDelivery::Omit { streak } => *streak,
            ScreenshotDelivery::Deliver(_) => panic!("expected an omission, got a delivery"),
        }
    }

    #[test]
    fn a_delivered_frame_is_omitted_until_the_streak_cap() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ticket.is_tracked());
        assert!(ledger.commit(&ticket));

        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            1
        );
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            2
        );
        // The streak cap re-delivers the pixels even though nothing changed.
        let redelivery = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&redelivery));
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            1
        );
    }

    #[test]
    fn an_uncommitted_capture_never_counts_as_delivered() {
        let ledger = ScreenshotLedger::new();
        let first = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        drop(first);

        // Nothing was recorded, so the same frame is delivered again.
        let second = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&second));
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            1
        );
    }

    #[test]
    fn confirming_a_pending_ticket_records_only_the_matching_session_once() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert_ne!(ticket.id(), "");

        assert!(
            !ledger.confirm("other-session", ticket.id()),
            "a ticket never confirms under another session"
        );
        assert_eq!(ledger.tracked_sessions(), 0);
        assert!(
            ledger.confirm("session", ticket.id()),
            "the pending ticket still belongs to its own session"
        );
        assert_eq!(ledger.tracked_sessions(), 1);
        assert!(
            !ledger.confirm("session", ticket.id()),
            "confirmation is one-shot"
        );
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            1
        );
    }

    #[test]
    fn a_strip_invalidates_a_pending_ticket() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.forget("session"));
        assert!(!ledger.confirm("session", ticket.id()));
        assert_eq!(ledger.tracked_sessions(), 0);
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn an_abandoned_capture_never_counts_as_delivered() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ticket.abandon());
        assert!(!ticket.abandon(), "the first abandon is the reported one");
        assert!(ticket.is_abandoned());
        assert!(!ledger.commit(&ticket));
        assert_eq!(ledger.tracked_sessions(), 0);
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn abandoning_a_delivered_frame_voids_its_record() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-a", "viewport"))),
            1
        );

        // The call was abandoned after it recorded: the record is void.
        assert!(ticket.abandon());
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn a_late_commit_never_replaces_a_newer_delivery() {
        let ledger = ScreenshotLedger::new();
        let stale = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        let fresh = ticket_of(ledger.observe("session", frame("png-b", "viewport")));
        assert!(ledger.commit(&fresh));

        assert!(stale.abandon());
        assert!(
            !ledger.commit(&stale),
            "an abandoned late worker records nothing"
        );
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-b", "viewport"))),
            1,
            "the newer record still stands"
        );
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn stale_tickets_never_forget_newer_deliveries_or_pending_captures() {
        let ledger = ScreenshotLedger::new();
        let stale = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&stale));
        let fresh = ticket_of(ledger.observe("session", frame("png-b", "viewport")));
        assert!(ledger.commit(&fresh));

        assert!(!ledger.forget_delivered_screenshot("session", stale.id()));
        assert_eq!(
            omission_of(&ledger.observe("session", frame("png-b", "viewport"))),
            1,
            "the stale ticket left the newer confirmed frame delivered"
        );
        assert!(ledger.forget_delivered_screenshot("session", fresh.id()));

        let stale_pending = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        let fresh_pending = ticket_of(ledger.observe("session", frame("png-b", "viewport")));
        assert!(!ledger.forget_delivered_screenshot("session", stale_pending.id()));
        assert!(!ledger.forget_delivered_screenshot("other", fresh_pending.id()));
        assert!(
            ledger.confirm("session", fresh_pending.id()),
            "a stale removal left the newer pending ticket confirmable"
        );
        assert!(ledger.forget_delivered_screenshot("session", fresh_pending.id()));
    }

    #[test]
    fn a_request_level_image_strip_forgets_the_record() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));
        assert!(ledger.forget("session"));
        assert!(!ledger.forget("session"), "the record is already gone");
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());

        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));
        ledger.forget_all();
        assert_eq!(ledger.tracked_sessions(), 0);
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn sessionless_captures_never_dedup() {
        let ledger = ScreenshotLedger::new();
        let first = ticket_of(ledger.observe("", frame("png-a", "viewport")));
        assert!(!first.is_tracked());
        assert!(!ledger.commit(&first));
        let second = ticket_of(ledger.observe("", frame("png-a", "viewport")));
        assert!(!second.is_tracked());
        assert_eq!(ledger.tracked_sessions(), 0);
    }

    #[test]
    fn a_different_target_or_different_pixels_is_delivered_again() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session", frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));

        assert!(ticket_of(ledger.observe("session", frame("png-a", "page"))).is_tracked());
        assert!(ticket_of(ledger.observe("session", frame("png-b", "viewport"))).is_tracked());

        // Neither miss recorded anything, so the original frame is delivered.
        assert!(ticket_of(ledger.observe("session", frame("png-a", "viewport"))).is_tracked());
    }

    #[test]
    fn sessions_never_share_a_recorded_frame() {
        let ledger = ScreenshotLedger::new();
        let ticket = ticket_of(ledger.observe("session-a", frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));

        assert!(ticket_of(ledger.observe("session-b", frame("png-a", "viewport"))).is_tracked());
        assert_eq!(
            omission_of(&ledger.observe("session-a", frame("png-a", "viewport"))),
            1
        );
    }

    #[test]
    fn the_session_table_is_bounded() {
        let ledger = ScreenshotLedger::new();
        for index in 0..MAX_TRACKED_SESSIONS {
            let session = format!("session-{index}");
            let ticket = ticket_of(ledger.observe(&session, frame("png-a", "viewport")));
            assert!(ledger.commit(&ticket));
        }
        assert_eq!(ledger.tracked_sessions(), MAX_TRACKED_SESSIONS);

        let overflow = format!("session-{MAX_TRACKED_SESSIONS}");
        let ticket = ticket_of(ledger.observe(&overflow, frame("png-a", "viewport")));
        assert!(ledger.commit(&ticket));
        assert_eq!(ledger.tracked_sessions(), MAX_TRACKED_SESSIONS);

        // The oldest session was evicted, so its frame is delivered again.
        assert!(ticket_of(ledger.observe("session-0", frame("png-a", "viewport"))).is_tracked());
        assert_eq!(
            omission_of(&ledger.observe(&overflow, frame("png-a", "viewport"))),
            1
        );
    }

    #[test]
    fn frame_keys_identify_pixels_without_retaining_them() {
        let key = FrameKey::new("png-a", "viewport");
        assert_eq!(key.target(), "viewport");
        assert_eq!(key.digest().len(), 64);
        assert_ne!(key.digest(), FrameKey::new("png-b", "viewport").digest());
        assert_eq!(key, FrameKey::new("png-a", "viewport"));
    }
}
