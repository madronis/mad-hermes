//! Pure deterministic Stop queue-hold reservation state machine.
//!
//! A person's Stop pauses the session's FIFO behind the turn it stopped:
//! queued messages stay listed and none runs until the person resumes the
//! queue, sends new input after the Stop, or edits/deletes the rows.
//!
//! New input is reserved from arrival (before pre-admission checks, session
//! lock waits, or attachment copies) alongside in-flight replacements in
//! `hold_successors`. Overlapping retries of the same request identifier share
//! one [`Reservation`] until every caller and every enqueued write has ended.
//! Each caller and each enqueued write records the `hold_stops` counter seen
//! at arrival so a Stop stays attached only while at least one caller or write
//! from before that Stop remains, and a newer Stop still overtakes retries
//! that arrived before it.
//!
//! All bounded maps and vectors fail closed: exceeding [`MAX_HOLD_SUCCESSORS`]
//! or [`MAX_RESERVATION_TICKETS`] returns [`QueueHoldCapacityError`] instead
//! of issuing an untracked ticket, and exceeding [`MAX_HOLD_REQUESTS`] latches
//! `overflow_hold_all` so every request stays held until [`SessionQueueHold::lift`].
//!
//! [`TurnSettlementBook`] is the per-session settlement side of the same
//! contract: it tracks the claims still starting up, the Stops that reached a
//! session before it seeded its queue generation, and the generation each
//! session has seeded. A cold-started child session synchronizes its generation
//! from the baseline its admission observed, so a stale queued prompt or
//! notification from an earlier generation can never slip past a settlement or
//! auto-continue guard.
//!
//! This module is strictly pure and deterministic: no clocks, no tasks, and no
//! I/O. The gateway drives it from its admission store and ordered write queue.

#![forbid(unsafe_code)]

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use hermes_core::SessionId;

/// Maximum number of request identifiers retained in `held_requests`.
pub const MAX_HOLD_REQUESTS: usize = 4_096;

/// Maximum number of concurrent in-flight reservations tracked in
/// `hold_successors`.
pub const MAX_HOLD_SUCCESSORS: usize = 512;

/// Maximum number of overlapping caller or write tickets tracked per
/// [`Reservation`].
pub const MAX_RESERVATION_TICKETS: usize = 1_024;

/// Error returned when a bounded in-flight queue-hold capacity cap is reached.
///
/// Operations fail closed with this error instead of issuing an untracked
/// ticket that a Stop could miss or that could corrupt a surviving ticket.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueHoldCapacityError {
    /// `hold_successors` is already at [`MAX_HOLD_SUCCESSORS`] for a new
    /// request identifier.
    MaxSuccessorsReached {
        /// Configured maximum concurrent in-flight reservations.
        limit: usize,
    },
    /// A reservation's `callers` list is already at
    /// [`MAX_RESERVATION_TICKETS`].
    MaxCallersReached {
        /// Configured maximum overlapping caller tickets per reservation.
        limit: usize,
    },
    /// A reservation's `writes` list is already at
    /// [`MAX_RESERVATION_TICKETS`].
    MaxWritesReached {
        /// Configured maximum overlapping write tickets per reservation.
        limit: usize,
    },
}

impl fmt::Display for QueueHoldCapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaxSuccessorsReached { limit } => {
                write!(f, "session queue-hold successor capacity reached ({limit})")
            }
            Self::MaxCallersReached { limit } => {
                write!(f, "reservation caller ticket capacity reached ({limit})")
            }
            Self::MaxWritesReached { limit } => {
                write!(f, "reservation write ticket capacity reached ({limit})")
            }
        }
    }
}

impl std::error::Error for QueueHoldCapacityError {}

/// Lifecycle status of one admission row observed in the session queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionQueueStatus {
    /// Waiting in the FIFO to be claimed by a drain.
    Queued,
    /// Claimed and started under an execution generation.
    Started,
    /// Finished (completed, cancelled, or discarded).
    Terminal,
}

/// One admission row observed by the queue-hold state machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueuedAdmission {
    /// Durable admission identifier.
    pub admission_id: String,
    /// Client submission or request identifier.
    pub request_id: String,
    /// Lifecycle status of the row.
    pub status: AdmissionQueueStatus,
    /// Execution generation that claimed the row, if started.
    pub generation: Option<u64>,
    /// Monotonic sequence number within the session FIFO.
    pub seq: u64,
    /// Whether this row is a redirect/correction that sorts ahead of ordinary
    /// queued messages.
    pub is_redirect: bool,
}

/// An admission whose durable queue row does not exist yet.
///
/// Stored in [`SessionQueueHold`] by request identifier for both in-flight
/// replacements (`replaces = Some(...)`) and arriving new inputs
/// (`replaces = None`). Overlapping retries of one request identifier share
/// the same reservation until every caller and every enqueued write has ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reservation {
    /// Authenticated principal identifier owning this reservation.
    pub principal_id: String,
    /// Request identifier of the queued row being replaced, or `None` for new
    /// input.
    pub replaces: Option<String>,
    /// `hold_stops` value of the latest Stop that overtook this new input, or
    /// `0` when not overtaken.
    pub stopped: u64,
    /// `hold_stops` captured as each in-flight caller sharing this reservation
    /// arrived.
    pub callers: Vec<u64>,
    /// `hold_stops` captured for each enqueued write sharing this reservation.
    pub writes: Vec<u64>,
}

impl Reservation {
    /// Construct a reservation for arriving new input (`replaces = None`).
    #[must_use]
    pub fn new_input(principal_id: impl Into<String>) -> Self {
        Self {
            principal_id: principal_id.into(),
            replaces: None,
            stopped: 0,
            callers: Vec::new(),
            writes: Vec::new(),
        }
    }

    /// Construct a reservation for a replacement of `old_request_id`.
    #[must_use]
    pub fn replacement(principal_id: impl Into<String>, old_request_id: Option<&str>) -> Self {
        Self {
            principal_id: principal_id.into(),
            replaces: old_request_id
                .filter(|id| !id.is_empty())
                .map(str::to_owned),
            stopped: 0,
            callers: Vec::new(),
            writes: Vec::new(),
        }
    }

    /// Whether this reservation is currently held: either overtaken by a Stop
    /// (`stopped > 0`) or replacing a request identifier in `held_requests`.
    #[must_use]
    pub fn is_held(&self, held_requests: &BTreeSet<String>) -> bool {
        self.stopped > 0
            || self
                .replaces
                .as_deref()
                .is_some_and(|old_id| held_requests.contains(old_id))
    }
}

/// Ownership ticket for one caller currently in pre-admission checks or
/// waiting on the session lock.
///
/// Returned by [`SessionQueueHold::enter_in_flight`] and consumed by
/// [`SessionQueueHold::leave_in_flight`]. Carries `session_instance` so a
/// closed and recreated session ignores Stop counts captured on the retired
/// instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InFlightTicket {
    /// Request identifier reserved by this caller.
    pub request_id: String,
    /// `hold_stops` counter observed when this caller arrived.
    pub arrived_stops: u64,
    /// Session instance identifier on which this ticket was created.
    pub session_instance: u64,
}

/// Ticket for one enqueued admission write sharing a reservation.
///
/// Returned by [`SessionQueueHold::start_write`] so an enqueued write outlives
/// a cancelled caller as input from before or after a Stop, matching its
/// caller's arrival Stop count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteTicket {
    /// Request identifier whose write was enqueued.
    pub request_id: String,
    /// `hold_stops` counter captured when the write's caller arrived.
    pub arrived_stops: u64,
}

/// Outcome returned by [`SessionQueueHold::hold`] when a Stop held at least
/// one queued row, steer transfer, or arriving new input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopHoldOutcome {
    /// Held queued rows mapped from `admission_id` to `request_id` for durable
    /// persistence.
    pub held_queued: BTreeMap<String, String>,
    /// Updated `hold_stops` counter after recording this Stop.
    pub stop_count: u64,
}

/// Durable hold persistence set computed by
/// [`SessionQueueHold::pending_store_hold_ids`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingStoreHold {
    /// Bounded set of held request identifiers (up to [`MAX_HOLD_REQUESTS`])
    /// ready to persist in durable storage.
    pub request_ids: BTreeSet<String>,
    /// `true` when either [`SessionQueueHold::is_overflow_held`] is latched or
    /// adding committed held reservations exceeded [`MAX_HOLD_REQUESTS`],
    /// signaling that durable persistence is truncated and fail-closed hold
    /// semantics remain in effect.
    pub saturated: bool,
}

/// Sort key mirroring transactional claim order: active rows first, then
/// queued redirects before ordinary queued messages, then lowest `seq`.
#[must_use]
pub const fn queue_order(row: &QueuedAdmission) -> (bool, bool, u64) {
    let queued = matches!(row.status, AdmissionQueueStatus::Queued);
    (queued, queued && !row.is_redirect, row.seq)
}

/// Mirror the transactional claim: choose the next queued admission, ordering
/// redirects first and then lowest `seq`.
#[must_use]
pub fn next_queued(pending: &[QueuedAdmission]) -> Option<&QueuedAdmission> {
    pending
        .iter()
        .filter(|row| row.status == AdmissionQueueStatus::Queued)
        .min_by_key(|row| (!row.is_redirect, row.seq))
}

/// Pure deterministic queue-hold state machine for one live session instance.
///
/// Tracks the in-memory view of held request identifiers (`held_requests`),
/// fail-closed overflow latch (`overflow_hold_all`), view-update monotonic
/// version (`hold_version`), Stop counter (`hold_stops`), and in-flight
/// reservations (`hold_successors`), bounded by [`MAX_HOLD_REQUESTS`],
/// [`MAX_HOLD_SUCCESSORS`], and [`MAX_RESERVATION_TICKETS`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionQueueHold {
    session_instance: u64,
    held_requests: BTreeSet<String>,
    overflow_hold_all: bool,
    hold_version: u64,
    hold_stops: u64,
    hold_successors: BTreeMap<String, Reservation>,
}

impl SessionQueueHold {
    /// Construct a fresh queue-hold view for `session_instance`.
    ///
    /// Using a distinct `session_instance` whenever a session is closed and
    /// recreated prevents stale Stop counts captured before recreation from
    /// leaking into the new instance.
    #[must_use]
    pub const fn new(session_instance: u64) -> Self {
        Self {
            session_instance,
            held_requests: BTreeSet::new(),
            overflow_hold_all: false,
            hold_version: 0,
            hold_stops: 0,
            hold_successors: BTreeMap::new(),
        }
    }

    /// Select the next queued admission to claim: redirects first, then lowest
    /// `seq`.
    #[must_use]
    pub fn next_queued(pending: &[QueuedAdmission]) -> Option<&QueuedAdmission> {
        next_queued(pending)
    }

    /// Whether `request_id` is currently held: either `overflow_hold_all` is
    /// latched, `request_id` is in `held_requests`, or its reservation in
    /// `hold_successors` is held.
    #[must_use]
    pub fn is_held(&self, request_id: &str) -> bool {
        self.overflow_hold_all
            || self.held_requests.contains(request_id)
            || self
                .hold_successors
                .get(request_id)
                .is_some_and(|reserved| reserved.is_held(&self.held_requests))
    }

    /// Whether a drain must leave `first` (the FIFO head) queued.
    #[must_use]
    pub fn holds_head(&self, first: Option<&QueuedAdmission>) -> bool {
        first.is_some_and(|row| self.is_held(&row.request_id))
    }

    /// Whether any queued row in `pending` is currently held.
    #[must_use]
    pub fn queue_held(&self, pending: &[QueuedAdmission]) -> bool {
        pending
            .iter()
            .any(|row| row.status == AdmissionQueueStatus::Queued && self.is_held(&row.request_id))
    }

    /// Whether anything is currently held in this view (including the
    /// fail-closed overflow latch, any committed request identifier, or any
    /// overtaken arriving reservation).
    #[must_use]
    pub fn has_any_hold(&self) -> bool {
        self.overflow_hold_all
            || !self.held_requests.is_empty()
            || self
                .hold_successors
                .values()
                .any(|reserved| reserved.stopped > 0)
    }

    /// Whether `held_requests` overflowed [`MAX_HOLD_REQUESTS`] and latched
    /// fail-closed, holding every request until [`Self::lift`] clears it.
    #[must_use]
    pub const fn is_overflow_held(&self) -> bool {
        self.overflow_hold_all
    }

    /// Whether this view has neither read nor lifted the durable hold yet.
    #[must_use]
    pub const fn needs_initial_restore(&self) -> bool {
        self.hold_version == 0
    }

    /// Current monotonic version counting lifts and restores on this view.
    #[must_use]
    pub const fn hold_version(&self) -> u64 {
        self.hold_version
    }

    /// Current Stop counter on this session instance.
    #[must_use]
    pub const fn hold_stops(&self) -> u64 {
        self.hold_stops
    }

    /// Unique instance identifier of this live session.
    #[must_use]
    pub const fn session_instance(&self) -> u64 {
        self.session_instance
    }

    /// Currently held committed request identifiers.
    #[must_use]
    pub const fn held_requests(&self) -> &BTreeSet<String> {
        &self.held_requests
    }

    /// Currently active in-flight reservations by request identifier.
    #[must_use]
    pub const fn hold_successors(&self) -> &BTreeMap<String, Reservation> {
        &self.hold_successors
    }

    /// Reserve a replacement (`new_request_id`) of queued row `old_request_id`
    /// before its write is enqueued (such as an edit, supersede, or fold).
    ///
    /// If `hold_successors` already contains a reservation for
    /// `new_request_id`, preserves its existing `stopped`, `callers`, and
    /// `writes`, updating `replaces` only when `old_request_id` is non-empty
    /// and updating `principal_id` only when non-empty.
    ///
    /// Fails closed with [`QueueHoldCapacityError::MaxSuccessorsReached`] when
    /// inserting a new key would exceed [`MAX_HOLD_SUCCESSORS`].
    pub fn reserve_replacement(
        &mut self,
        new_request_id: impl Into<String>,
        old_request_id: Option<&str>,
        principal_id: impl Into<String>,
    ) -> Result<(), QueueHoldCapacityError> {
        let new_request_id = new_request_id.into();
        let normalized_old = old_request_id.filter(|id| !id.is_empty());
        let at_cap = self.hold_successors.len() >= MAX_HOLD_SUCCESSORS;
        match self.hold_successors.entry(new_request_id) {
            Entry::Occupied(mut entry) => {
                let existing = entry.get_mut();
                if let Some(old_id) = normalized_old {
                    existing.replaces = Some(old_id.to_owned());
                }
                let principal = principal_id.into();
                if !principal.is_empty() {
                    existing.principal_id = principal;
                }
                Ok(())
            }
            Entry::Vacant(entry) => {
                if at_cap {
                    return Err(QueueHoldCapacityError::MaxSuccessorsReached {
                        limit: MAX_HOLD_SUCCESSORS,
                    });
                }
                entry.insert(Reservation::replacement(principal_id, normalized_old));
                Ok(())
            }
        }
    }

    /// Reserve arriving input (or join an existing reservation for the same
    /// `request_id`, such as an overlapping retry or an already-reserved
    /// replacement) and record `self.hold_stops` in `callers`.
    ///
    /// Fails closed with [`QueueHoldCapacityError`] instead of issuing an
    /// untracked ticket when inserting a new key would exceed
    /// [`MAX_HOLD_SUCCESSORS`] or when `callers` would exceed
    /// [`MAX_RESERVATION_TICKETS`].
    pub fn enter_in_flight(
        &mut self,
        request_id: impl Into<String>,
        principal_id: impl Into<String>,
    ) -> Result<InFlightTicket, QueueHoldCapacityError> {
        let request_id = request_id.into();
        let arrived_stops = self.hold_stops;
        let at_cap = self.hold_successors.len() >= MAX_HOLD_SUCCESSORS;
        match self.hold_successors.entry(request_id.clone()) {
            Entry::Occupied(mut entry) => {
                let callers = &mut entry.get_mut().callers;
                if callers.len() >= MAX_RESERVATION_TICKETS {
                    return Err(QueueHoldCapacityError::MaxCallersReached {
                        limit: MAX_RESERVATION_TICKETS,
                    });
                }
                callers.push(arrived_stops);
            }
            Entry::Vacant(entry) => {
                if at_cap {
                    return Err(QueueHoldCapacityError::MaxSuccessorsReached {
                        limit: MAX_HOLD_SUCCESSORS,
                    });
                }
                let mut reserved = Reservation::new_input(principal_id);
                reserved.callers.push(arrived_stops);
                entry.insert(reserved);
            }
        }
        Ok(InFlightTicket {
            request_id,
            arrived_stops,
            session_instance: self.session_instance,
        })
    }

    /// Return the arrival Stop count governing a submission entering
    /// admission.
    ///
    /// Uses `ticket.arrived_stops` only when `ticket.session_instance` matches
    /// this session instance; otherwise uses `self.hold_stops` so a session
    /// closed and recreated during pre-admission checks starts clean.
    #[must_use]
    pub const fn effective_stops_for_submit(&self, ticket: Option<&InFlightTicket>) -> u64 {
        match ticket {
            Some(existing) if existing.session_instance == self.session_instance => {
                existing.arrived_stops
            }
            _ => self.hold_stops,
        }
    }

    /// End one caller's share of an in-flight reservation.
    ///
    /// Removes at most one matching `arrived_stops` entry from `callers` and
    /// reconciles the reservation: if no callers or writes remain, the
    /// reservation is dropped; if every remaining caller and write arrived at
    /// or after `reserved.stopped`, `reserved.stopped` resets to `0`.
    ///
    /// Tickets belonging to another `session_instance` are ignored.
    pub fn leave_in_flight(&mut self, ticket: InFlightTicket) {
        if ticket.session_instance != self.session_instance {
            return;
        }
        let Entry::Occupied(mut entry) = self.hold_successors.entry(ticket.request_id) else {
            return;
        };
        remove_one(&mut entry.get_mut().callers, ticket.arrived_stops);
        if reconcile_left(entry.get_mut()) {
            entry.remove();
        }
    }

    /// Whether a submission arriving at `arrival_stops` may lift a queue hold.
    ///
    /// Only interactive input (`resumes_hold == true`) that no Stop has
    /// overtaken (`self.hold_stops == arrival_stops`) lifts the hold.
    #[must_use]
    pub const fn should_lift_on_submit(&self, resumes_hold: bool, arrival_stops: u64) -> bool {
        resumes_hold && self.hold_stops == arrival_stops
    }

    /// Record that an admission write for `request_id` has been enqueued with
    /// its caller's `arrival_stops`.
    ///
    /// Keeping `arrival_stops` in `writes` lets the enqueued write outlive a
    /// cancelled caller while preserving whether that caller arrived before or
    /// after a Stop. If no reservation exists yet for `request_id`, one is
    /// created within [`MAX_HOLD_SUCCESSORS`] so every issued [`WriteTicket`]
    /// is guaranteed tracked.
    ///
    /// Fails closed with [`QueueHoldCapacityError`] if creating a reservation
    /// would exceed [`MAX_HOLD_SUCCESSORS`] or if appending to `writes` would
    /// exceed [`MAX_RESERVATION_TICKETS`].
    pub fn start_write(
        &mut self,
        request_id: &str,
        arrival_stops: u64,
    ) -> Result<WriteTicket, QueueHoldCapacityError> {
        let request_id = request_id.to_owned();
        let at_cap = self.hold_successors.len() >= MAX_HOLD_SUCCESSORS;
        match self.hold_successors.entry(request_id.clone()) {
            Entry::Occupied(mut entry) => {
                let writes = &mut entry.get_mut().writes;
                if writes.len() >= MAX_RESERVATION_TICKETS {
                    return Err(QueueHoldCapacityError::MaxWritesReached {
                        limit: MAX_RESERVATION_TICKETS,
                    });
                }
                writes.push(arrival_stops);
            }
            Entry::Vacant(entry) => {
                if at_cap {
                    return Err(QueueHoldCapacityError::MaxSuccessorsReached {
                        limit: MAX_HOLD_SUCCESSORS,
                    });
                }
                let mut reserved = Reservation::new_input(String::new());
                reserved.writes.push(arrival_stops);
                entry.insert(reserved);
            }
        }
        Ok(WriteTicket {
            request_id,
            arrived_stops: arrival_stops,
        })
    }

    /// End a reservation once its write committed, or retire only one write's
    /// share when the write was refused or observed an existing duplicate row.
    ///
    /// When `committed` is `true`, the reservation is removed from
    /// `hold_successors` and, if it was held (or `overflow_hold_all` is
    /// latched), `request_id` is transferred into `held_requests` (latching
    /// `overflow_hold_all` if [`MAX_HOLD_REQUESTS`] would be exceeded). When
    /// `committed` is `false`, at most one matching `arrival_stops` value is
    /// removed from `writes` (when `Some`) and reconciliation runs.
    pub fn retire(&mut self, request_id: &str, committed: bool, arrival_stops: Option<u64>) {
        if committed {
            if let Some(reserved) = self.hold_successors.remove(request_id)
                && (self.overflow_hold_all || reserved.is_held(&self.held_requests))
            {
                self.insert_held_request(request_id.to_owned());
            }
            return;
        }
        let should_remove = {
            let Some(reserved) = self.hold_successors.get_mut(request_id) else {
                return;
            };
            if let Some(stops) = arrival_stops {
                remove_one(&mut reserved.writes, stops);
            }
            reconcile_left(reserved)
        };
        if should_remove {
            self.hold_successors.remove(request_id);
        }
    }

    /// Convenience wrapper around [`Self::retire`] that consumes a
    /// [`WriteTicket`].
    pub fn retire_write(&mut self, ticket: WriteTicket, committed: bool) {
        if committed {
            if let Some(reserved) = self.hold_successors.remove(&ticket.request_id)
                && (self.overflow_hold_all || reserved.is_held(&self.held_requests))
            {
                self.insert_held_request(ticket.request_id);
            }
            return;
        }
        let Entry::Occupied(mut entry) = self.hold_successors.entry(ticket.request_id) else {
            return;
        };
        remove_one(&mut entry.get_mut().writes, ticket.arrived_stops);
        if reconcile_left(entry.get_mut()) {
            entry.remove();
        }
    }

    /// Record in the in-memory view that a replacement's admission write
    /// inherited a durable hold from the row it replaced.
    ///
    /// Latches `overflow_hold_all` if `held_requests` would exceed
    /// [`MAX_HOLD_REQUESTS`].
    pub fn inherit_stored(&mut self, request_id: impl Into<String>, held: bool) {
        if held {
            self.insert_held_request(request_id.into());
        }
    }

    /// Hold every queued row, every row started past `generation`, every
    /// `steer_transfers` entry `(admission_id, request_id)` for the stopped
    /// generation, and every arriving new input (`replaces.is_none()`).
    ///
    /// Returns `None` without bumping `hold_stops` when there is nothing to
    /// hold, so an empty Stop never gates unrelated future input. Latches
    /// `overflow_hold_all` if adding held request identifiers would exceed
    /// [`MAX_HOLD_REQUESTS`].
    #[must_use]
    pub fn hold(
        &mut self,
        pending: &[QueuedAdmission],
        generation: u64,
        steer_transfers: &[(&str, &str)],
    ) -> Option<StopHoldOutcome> {
        let mut held_queued = BTreeMap::new();
        for row in pending {
            let started_after = row.status == AdmissionQueueStatus::Started
                && row.generation.is_some_and(|row_gen| row_gen > generation);
            if row.status == AdmissionQueueStatus::Queued || started_after {
                held_queued.insert(row.admission_id.clone(), row.request_id.clone());
            }
        }
        for &(admission_id, request_id) in steer_transfers {
            held_queued.insert(admission_id.to_owned(), request_id.to_owned());
        }
        let has_arriving = self
            .hold_successors
            .values()
            .any(|reserved| reserved.replaces.is_none());
        if held_queued.is_empty() && !has_arriving {
            return None;
        }
        self.hold_stops = self.hold_stops.saturating_add(1);
        for reserved in self.hold_successors.values_mut() {
            if reserved.replaces.is_none() {
                reserved.stopped = self.hold_stops;
            }
        }
        for request_id in held_queued.values() {
            self.insert_held_request(request_id.clone());
        }
        Some(StopHoldOutcome {
            held_queued,
            stop_count: self.hold_stops,
        })
    }

    /// Whether an input whose admission write just committed should persist a
    /// durable queue hold for `request_id` because a Stop overtook it (or
    /// `overflow_hold_all` is latched).
    ///
    /// Evaluated after the row commits so any Resume ordered in between has
    /// already lifted the hold.
    #[must_use]
    pub fn should_store_overtaken(&self, request_id: &str) -> bool {
        self.is_held(request_id)
    }

    /// Compute the request identifiers that `store_hold` should persist: all
    /// currently `held_requests` plus any held reservation in `hold_successors`
    /// whose row has already committed according to
    /// `committed_lookup(request_id, principal_id)`.
    ///
    /// Sets [`PendingStoreHold::saturated`] when [`Self::is_overflow_held`] is
    /// latched or when adding committed reservations would exceed
    /// [`MAX_HOLD_REQUESTS`].
    #[must_use]
    pub fn pending_store_hold_ids<F>(&self, mut committed_lookup: F) -> PendingStoreHold
    where
        F: FnMut(&str, &str) -> bool,
    {
        let mut request_ids = self.held_requests.clone();
        let mut saturated = self.overflow_hold_all;
        for (request_id, reserved) in &self.hold_successors {
            let is_reserved_held = self.overflow_hold_all || reserved.is_held(&self.held_requests);
            if is_reserved_held && committed_lookup(request_id, &reserved.principal_id) {
                if request_ids.contains(request_id) {
                    continue;
                }
                if request_ids.len() >= MAX_HOLD_REQUESTS {
                    saturated = true;
                } else {
                    request_ids.insert(request_id.clone());
                }
            }
        }
        PendingStoreHold {
            request_ids,
            saturated,
        }
    }

    /// Clear the in-memory hold view, clear the fail-closed overflow latch,
    /// reset all overtaken reservation Stop marks, and increment
    /// `hold_version` so any earlier durable read in flight is discarded.
    pub fn lift(&mut self) {
        self.held_requests.clear();
        self.overflow_hold_all = false;
        for reserved in self.hold_successors.values_mut() {
            reserved.stopped = 0;
        }
        self.hold_version = self.hold_version.saturating_add(1);
    }

    /// Lift the hold after a `prompt.resume_queue` durable release when
    /// something was held (in this view or in durable storage) and no newer
    /// Stop landed since `expected_stops`.
    ///
    /// Returns `true` if the hold was lifted, or `false` if this release is a
    /// no-op.
    pub fn release(&mut self, expected_stops: u64, stored: bool) -> bool {
        if !(self.has_any_hold() || stored) || self.hold_stops != expected_stops {
            return false;
        }
        self.lift();
        true
    }

    /// Merge a durable hold snapshot read from storage into this view unless
    /// `hold_version` changed while the read was in flight.
    ///
    /// Always increments `hold_version` when the read matches
    /// `version_before_read`, marking the view as read. Latches
    /// `overflow_hold_all` if merging `stored_held` would exceed
    /// [`MAX_HOLD_REQUESTS`]. Returns `true` if the held view changed (new
    /// identifier added or overflow latch newly engaged).
    pub fn restore<I, S>(&mut self, version_before_read: u64, stored_held: I) -> bool
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        if self.hold_version != version_before_read {
            return false;
        }
        self.hold_version = self.hold_version.saturating_add(1);
        let mut changed = false;
        for request_id in stored_held {
            let id = request_id.as_ref();
            if !self.held_requests.contains(id) && self.insert_held_request(id.to_owned()) {
                changed = true;
            }
        }
        changed
    }

    fn insert_held_request(&mut self, request_id: String) -> bool {
        if self.held_requests.contains(&request_id) {
            return false;
        }
        if self.held_requests.len() >= MAX_HOLD_REQUESTS {
            let was_overflow = self.overflow_hold_all;
            self.overflow_hold_all = true;
            return !was_overflow;
        }
        self.held_requests.insert(request_id)
    }
}

/// Per-session queue generation state seeded by a cold-started turn.
#[derive(Debug, Clone, Copy, Default)]
struct QueueGenerationState {
    /// The generation the session seeded. While the session is unseeded, the
    /// number of Stops that advanced its queue generation before the first
    /// turn seeded it (a pre-seed advance).
    current: u64,
    /// Whether a turn has seeded the session's generation yet.
    seeded: bool,
}

/// Per-session turn settlement book: the claims still starting up, the Stops
/// that reached a session before it seeded its queue generation, and the
/// queue generation each session has seeded.
///
/// The parent owns the queue. A cold-started child session seeds its
/// generation from the baseline its admission observed, plus any Stop that
/// arrived while the session had no seeded generation yet (a missed Stop). A
/// queued prompt or notification from an earlier generation is stale and must
/// not run: the settlement guard refuses it before its body starts, so it can
/// never slip past a Stop or an auto-continue gate.
#[derive(Debug, Default)]
pub struct TurnSettlementBook {
    starting: HashMap<SessionId, Vec<u64>>,
    missed_stops: HashMap<SessionId, u64>,
    generations: HashMap<SessionId, QueueGenerationState>,
    /// Sessions with a Stop pending against an in-flight turn start.
    ///
    /// A Stop that wins the dispatch lock against a start already in flight
    /// cannot latch a claim that does not exist yet, so it leaves the pending
    /// mark here. The start's admission consumes it and creates its claim
    /// already stopped, so a `turn.start` can never race past an in-flight
    /// Stop and resurrect a stopping session.
    stop_pending: HashMap<SessionId, bool>,
}

impl TurnSettlementBook {
    /// Record a claim that has been accepted but has not seeded its session's
    /// queue generation yet.
    pub fn begin_turn(&mut self, session_id: &SessionId, claim_id: u64) {
        self.starting
            .entry(session_id.clone())
            .or_default()
            .push(claim_id);
    }

    /// Drop a starting claim whose turn ended before it seeded the session.
    ///
    /// When the last starting claim for the session goes, the session's
    /// missed Stops are returned so the caller can settle them once. A claim
    /// that is not still starting is a no-op.
    pub fn forget_starting(&mut self, session_id: &SessionId, claim_id: u64) -> u64 {
        self.drop_starting(session_id, claim_id, false)
    }

    /// Seed the session's queue generation once this turn stops starting up.
    ///
    /// The parent owns the queue, so a session not yet seeded starts from the
    /// baseline its admission observed plus its pre-seed advances (Stops that
    /// arrived before the first turn) plus any missed Stop, so a Stop that
    /// reached the session before it seeded is never erased. A seeded session
    /// counts its own Stops.
    pub fn take_queue_generation(
        &mut self,
        session_id: &SessionId,
        claim_id: u64,
        baseline: u64,
    ) -> u64 {
        let missed = self.drop_starting(session_id, claim_id, true);
        let state = self.generations.entry(session_id.clone()).or_default();
        let own = state.current;
        let current = if state.seeded {
            own
        } else {
            baseline + own + missed
        };
        state.current = current;
        state.seeded = true;
        current
    }

    /// Record a Stop for the session, returning whether it was missed.
    ///
    /// A Stop that reaches a session with starting turns but no seeded
    /// generation is missed: the session's first turn counts it once on top of
    /// its baseline, so the Stop is neither lost nor counted twice. A Stop for
    /// a session with no starting turn and no seeded generation is lost, as
    /// there is no claim left to cancel.
    pub fn interrupt(&mut self, session_id: &SessionId, stop: bool) -> bool {
        if !stop {
            return false;
        }
        let has_starting = self
            .starting
            .get(session_id)
            .is_some_and(|starting| !starting.is_empty());
        let missed = has_starting
            && self
                .generations
                .get(session_id)
                .is_none_or(|state| !state.seeded);
        if missed {
            *self.missed_stops.entry(session_id.clone()).or_default() += 1;
        }
        missed
    }

    /// Advance the session's queue generation, as the user's Stop does.
    ///
    /// A session that has not seeded yet records the advance as a pre-seed
    /// Stop: the first turn still seeds from its admission baseline plus the
    /// recorded advance, so the Stop is neither lost nor counted twice.
    pub fn advance(&mut self, session_id: &SessionId) -> u64 {
        let state = self.generations.entry(session_id.clone()).or_default();
        state.current = state.current.saturating_add(1);
        state.current
    }

    /// The session's seeded queue generation, when a turn has seeded it.
    pub fn current_generation(&self, session_id: &SessionId) -> Option<u64> {
        self.generations
            .get(session_id)
            .filter(|state| state.seeded)
            .map(|state| state.current)
    }

    /// Whether `queued_generation` is stale for the session: the session has
    /// seeded a different generation, so a prompt or notification queued at
    /// the older one must not run.
    pub fn is_stale_generation(&self, session_id: &SessionId, queued_generation: u64) -> bool {
        self.current_generation(session_id)
            .is_some_and(|current| current != queued_generation)
    }

    /// Whether the session has seeded its queue generation.
    pub fn seeded(&self, session_id: &SessionId) -> bool {
        self.generations
            .get(session_id)
            .is_some_and(|state| state.seeded)
    }

    /// Leave a Stop pending against the session's in-flight turn start.
    ///
    /// Idempotent: a pending Stop stays pending until the start's admission
    /// consumes it, so every Stop that wins the dispatch lock against the same
    /// in-flight start is accounted for once.
    pub fn request_stop_pending(&mut self, session_id: &SessionId) {
        self.stop_pending.insert(session_id.clone(), true);
    }

    /// Consume the session's pending Stop, returning whether one was left.
    pub fn take_stop_pending(&mut self, session_id: &SessionId) -> bool {
        self.stop_pending.remove(session_id).unwrap_or_default()
    }

    /// Under the book's lock: drop a starting claim, returning the missed
    /// Stops when `take_missed` or when the last starting claim goes.
    fn drop_starting(&mut self, session_id: &SessionId, claim_id: u64, take_missed: bool) -> u64 {
        let empty = match self.starting.get_mut(session_id) {
            Some(starting) => {
                starting.retain(|id| *id != claim_id);
                starting.is_empty()
            }
            None => true,
        };
        if empty {
            self.starting.remove(session_id);
        }
        if take_missed || empty {
            self.missed_stops.remove(session_id).unwrap_or_default()
        } else {
            0
        }
    }
}

fn remove_one(values: &mut Vec<u64>, target: u64) {
    if let Some(pos) = values.iter().position(|&value| value == target) {
        values.remove(pos);
    }
}

/// Reconcile a reservation after a caller or write leaves.
///
/// Computes `min(callers ++ writes)`: if every remaining arrival is at or
/// after `reserved.stopped`, clears `reserved.stopped = 0`; if both lists are
/// empty, returns `true` so the caller removes the reservation.
fn reconcile_left(reserved: &mut Reservation) -> bool {
    let Some(min_stops) = reserved
        .callers
        .iter()
        .chain(reserved.writes.iter())
        .copied()
        .min()
    else {
        return true;
    };
    if min_stops >= reserved.stopped {
        reserved.stopped = 0;
    }
    false
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use hermes_core::SessionId;

    use super::{
        AdmissionQueueStatus, InFlightTicket, MAX_HOLD_REQUESTS, MAX_HOLD_SUCCESSORS,
        MAX_RESERVATION_TICKETS, QueueHoldCapacityError, QueuedAdmission, SessionQueueHold,
        StopHoldOutcome, TurnSettlementBook, WriteTicket, queue_order,
    };

    fn session(id: &str) -> SessionId {
        SessionId(id.to_owned())
    }

    #[test]
    fn cold_start_seeds_queue_generation_from_the_admission_baseline() {
        let mut book = TurnSettlementBook::default();
        let session = session("cold-start");
        // Nothing seeded yet: the admission baseline is the parent's generation.
        assert_eq!(book.current_generation(&session), None);
        book.begin_turn(&session, 1);
        assert_eq!(book.take_queue_generation(&session, 1, 7), 7);
        assert!(book.seeded(&session));
        assert_eq!(book.current_generation(&session), Some(7));
        // A second turn on the seeded session counts its own generation.
        book.begin_turn(&session, 2);
        assert_eq!(book.take_queue_generation(&session, 2, 99), 7);
    }

    #[test]
    fn stop_before_seed_counts_once_and_refuses_the_stale_generation() {
        let mut book = TurnSettlementBook::default();
        let session = session("missed-stop");
        book.begin_turn(&session, 1);
        // A Stop that reaches a starting turn before the session seeded is
        // missed exactly once; a busy correction never misses.
        assert!(book.interrupt(&session, true));
        assert!(!book.interrupt(&session, false));
        assert_eq!(book.take_queue_generation(&session, 1, 3), 4);
        // The seeded generation refuses a prompt queued at the older one.
        assert!(book.is_stale_generation(&session, 3));
        assert!(!book.is_stale_generation(&session, 4));
        // A later Stop advances the seeded generation.
        book.advance(&session);
        assert_eq!(book.current_generation(&session), Some(5));
        assert!(book.is_stale_generation(&session, 4));
    }

    #[test]
    fn stop_without_starting_turns_is_lost_and_never_counts() {
        let mut book = TurnSettlementBook::default();
        let session = session("no-start");
        assert!(!book.interrupt(&session, true));
        book.begin_turn(&session, 1);
        assert_eq!(book.take_queue_generation(&session, 1, 0), 0);
        assert!(!book.is_stale_generation(&session, 0));
    }

    #[test]
    fn busy_correction_does_not_advance_or_miss() {
        let mut book = TurnSettlementBook::default();
        let session = session("busy-correction");
        book.begin_turn(&session, 1);
        assert!(!book.interrupt(&session, false));
        assert_eq!(book.take_queue_generation(&session, 1, 2), 2);
        assert!(!book.is_stale_generation(&session, 2));
    }

    #[test]
    fn forgetting_the_last_starting_turn_settles_missed_stops_once() {
        let mut book = TurnSettlementBook::default();
        let session = session("forget");
        book.begin_turn(&session, 1);
        book.begin_turn(&session, 2);
        assert!(book.interrupt(&session, true));
        // Dropping one of two starting turns keeps the missed Stop pending.
        assert_eq!(book.forget_starting(&session, 1), 0);
        assert!(!book.seeded(&session));
        // The last starting turn takes the missed Stop once.
        assert_eq!(book.forget_starting(&session, 2), 1);
        assert_eq!(book.forget_starting(&session, 2), 0);
        book.begin_turn(&session, 3);
        assert_eq!(book.take_queue_generation(&session, 3, 5), 5);
    }

    #[test]
    fn a_pending_stop_survives_until_the_in_flight_start_consumes_it() {
        let mut book = TurnSettlementBook::default();
        let session = session("pending-stop");
        assert!(!book.take_stop_pending(&session));
        book.request_stop_pending(&session);
        book.request_stop_pending(&session);
        assert!(book.take_stop_pending(&session));
        assert!(!book.take_stop_pending(&session));
        // A later start is not cancelled by a Stop already consumed.
        book.begin_turn(&session, 1);
        assert_eq!(book.take_queue_generation(&session, 1, 0), 0);
        assert!(!book.take_stop_pending(&session));
    }

    #[test]
    fn pre_seed_stop_advance_is_preserved_on_cold_start() {
        let mut book = TurnSettlementBook::default();
        let session = session("stale");
        // An unseeded session has no current generation to refuse against.
        assert!(!book.is_stale_generation(&session, 0));
        // A Stop that arrives before the first turn seeds is recorded, not
        // erased: the cold start seeds from the admission baseline plus the
        // pre-seed advance, so a generation-0 prompt is stale.
        book.advance(&session);
        assert!(!book.seeded(&session));
        book.begin_turn(&session, 1);
        assert_eq!(book.take_queue_generation(&session, 1, 0), 1);
        assert!(book.seeded(&session));
        assert!(book.is_stale_generation(&session, 0));
        assert!(!book.is_stale_generation(&session, 1));
        // A Stop after seeding advances the generation the next turn sees.
        book.advance(&session);
        assert!(book.is_stale_generation(&session, 1));
        book.begin_turn(&session, 2);
        assert_eq!(book.take_queue_generation(&session, 2, 0), 2);
        assert!(!book.is_stale_generation(&session, 2));
    }

    #[test]
    fn cold_start_counts_the_baseline_pre_seed_advances_and_missed_stops() {
        let mut book = TurnSettlementBook::default();
        let session = session("cold-baseline");
        // A pre-seed Stop and a Stop that reached a starting turn before the
        // session seeded both count once on top of the admission baseline.
        book.advance(&session);
        book.begin_turn(&session, 1);
        assert!(book.interrupt(&session, true));
        assert_eq!(book.take_queue_generation(&session, 1, 7), 9);
        assert!(book.is_stale_generation(&session, 8));
        assert!(!book.is_stale_generation(&session, 9));
    }

    fn must_enter(
        state: &mut SessionQueueHold,
        request_id: &str,
        principal: &str,
    ) -> InFlightTicket {
        let Ok(ticket) = state.enter_in_flight(request_id, principal) else {
            panic!("expected in-flight reservation for {request_id}");
        };
        ticket
    }

    fn must_start_write(
        state: &mut SessionQueueHold,
        request_id: &str,
        arrival_stops: u64,
    ) -> WriteTicket {
        let Ok(ticket) = state.start_write(request_id, arrival_stops) else {
            panic!("expected write ticket for {request_id}");
        };
        ticket
    }

    struct MockQueueHarness {
        state: SessionQueueHold,
        durable_hold: BTreeSet<String>,
        pending: Vec<QueuedAdmission>,
        next_seq: u64,
        ran: Vec<String>,
    }

    impl MockQueueHarness {
        fn with_running_turn(session_instance: u64) -> Self {
            Self {
                state: SessionQueueHold::new(session_instance),
                durable_hold: BTreeSet::new(),
                pending: vec![QueuedAdmission {
                    admission_id: "adm-running".to_owned(),
                    request_id: "running".to_owned(),
                    status: AdmissionQueueStatus::Started,
                    generation: Some(1),
                    seq: 1,
                    is_redirect: false,
                }],
                next_seq: 2,
                ran: vec!["running".to_owned()],
            }
        }

        fn add_queued(&mut self, request_id: &str) {
            self.pending.push(QueuedAdmission {
                admission_id: format!("adm-{request_id}"),
                request_id: request_id.to_owned(),
                status: AdmissionQueueStatus::Queued,
                generation: None,
                seq: self.next_seq,
                is_redirect: false,
            });
            self.next_seq += 1;
        }

        fn finish_running(&mut self) {
            for row in &mut self.pending {
                if row.status == AdmissionQueueStatus::Started {
                    row.status = AdmissionQueueStatus::Terminal;
                }
            }
        }

        fn has_row(&self, request_id: &str) -> bool {
            self.pending.iter().any(|row| row.request_id == request_id)
        }

        fn stop(&mut self, generation: u64) -> Option<StopHoldOutcome> {
            self.state.hold(&self.pending, generation, &[])
        }

        fn store_hold(&mut self) {
            let pending_store = self
                .state
                .pending_store_hold_ids(|request_id, _principal| self.has_row(request_id));
            self.durable_hold.extend(pending_store.request_ids);
        }

        fn commit_submit(&mut self, ticket: WriteTicket, resumes_hold: bool) -> bool {
            let created = !self.has_row(&ticket.request_id);
            let arrival_stops = ticket.arrived_stops;
            let lifts = self
                .state
                .should_lift_on_submit(resumes_hold, arrival_stops);
            if created {
                self.add_queued(&ticket.request_id);
                if lifts {
                    self.durable_hold.clear();
                }
                if self.state.should_store_overtaken(&ticket.request_id) {
                    self.durable_hold.insert(ticket.request_id.clone());
                }
            }
            self.state.retire_write(ticket, created);
            if created
                && self
                    .state
                    .should_lift_on_submit(resumes_hold, arrival_stops)
            {
                self.state.lift();
            }
            created
        }

        fn resume(&mut self, expected_stops: u64) -> bool {
            let had_stored = !self.durable_hold.is_empty();
            self.durable_hold.clear();
            self.state.release(expected_stops, had_stored)
        }

        fn drain(&mut self) {
            loop {
                if self.state.needs_initial_restore() {
                    let version = self.state.hold_version();
                    let _ = self.state.restore(version, &self.durable_hold);
                }
                let next_id = SessionQueueHold::next_queued(&self.pending)
                    .filter(|&row| !self.state.holds_head(Some(row)))
                    .map(|row| row.admission_id.clone());
                let Some(admission_id) = next_id else {
                    break;
                };
                let Some(row) = self
                    .pending
                    .iter_mut()
                    .find(|row| row.admission_id == admission_id)
                else {
                    break;
                };
                if self.durable_hold.contains(&row.request_id) {
                    let version = self.state.hold_version();
                    let _ = self.state.restore(version, &self.durable_hold);
                    break;
                }
                row.status = AdmissionQueueStatus::Terminal;
                self.ran.push(row.request_id.clone());
            }
        }

        fn restart(&mut self, next_instance: u64) {
            self.state = SessionQueueHold::new(next_instance);
            self.drain();
        }
    }

    fn id_set(items: &[&str]) -> BTreeSet<String> {
        items.iter().copied().map(str::to_owned).collect()
    }

    fn fill_held_to_cap(state: &mut SessionQueueHold) {
        let version = state.hold_version();
        let ids: Vec<String> = (0..MAX_HOLD_REQUESTS)
            .map(|idx| format!("req-{idx}"))
            .collect();
        assert!(state.restore(version, &ids));
        assert_eq!(state.held_requests().len(), MAX_HOLD_REQUESTS);
        assert!(!state.is_overflow_held());
    }

    #[test]
    fn stop_holds_in_flight_attachment_copy_and_queued_follower_without_row_yet() {
        for resumed_during_copy in [false, true] {
            let mut harness = MockQueueHarness::with_running_turn(1);
            let image_caller = must_enter(&mut harness.state, "image", "alice");
            let image_write =
                must_start_write(&mut harness.state, "image", image_caller.arrived_stops);
            let text_caller = must_enter(&mut harness.state, "text", "alice");

            let outcome = harness.stop(1);
            assert!(outcome.is_some());
            assert_eq!(harness.state.hold_stops(), 1);
            let resume_stops = harness.state.hold_stops();

            assert!(harness.commit_submit(image_write, true));
            harness.state.leave_in_flight(image_caller);
            harness.store_hold();

            if resumed_during_copy {
                assert!(harness.resume(resume_stops));
            }
            let text_write =
                must_start_write(&mut harness.state, "text", text_caller.arrived_stops);
            assert!(harness.commit_submit(text_write, true));
            harness.state.leave_in_flight(text_caller);
            harness.finish_running();
            harness.drain();

            if !resumed_during_copy {
                assert_eq!(harness.ran, ["running"]);
                assert_eq!(harness.durable_hold, id_set(&["image", "text"]));
                assert_eq!(*harness.state.held_requests(), id_set(&["image", "text"]));
                harness.restart(2);
                assert_eq!(harness.ran, ["running"]);
                let current_stops = harness.state.hold_stops();
                assert!(harness.resume(current_stops));
                harness.drain();
            }
            assert_eq!(harness.ran, ["running", "image", "text"]);
            assert!(harness.durable_hold.is_empty());
            assert!(harness.state.held_requests().is_empty());
            assert!(harness.state.hold_successors().is_empty());
        }
    }

    #[test]
    fn input_refused_or_abandoned_before_write_leaves_no_empty_hold() {
        let mut harness = MockQueueHarness::with_running_turn(1);
        let abandoned = must_enter(&mut harness.state, "abandoned", "alice");
        assert!(harness.state.hold_successors().contains_key("abandoned"));
        harness.state.leave_in_flight(abandoned);
        assert!(harness.state.hold_successors().is_empty());

        let refused_caller = must_enter(&mut harness.state, "refused", "alice");
        let refused_write =
            must_start_write(&mut harness.state, "refused", refused_caller.arrived_stops);
        harness.state.retire_write(refused_write, false);
        harness.state.leave_in_flight(refused_caller);

        assert!(harness.state.hold_successors().is_empty());
        assert!(harness.state.held_requests().is_empty());
        assert!(harness.stop(1).is_none());
        assert_eq!(harness.state.hold_stops(), 0);
    }

    #[test]
    fn stop_holds_message_still_in_pre_admission_checks_and_post_stop_message_lifts() {
        let mut harness = MockQueueHarness::with_running_turn(1);
        harness.add_queued("queued");
        let outer = must_enter(&mut harness.state, "checked", "alice");

        let outcome = harness.stop(1);
        assert!(outcome.is_some());
        harness.store_hold();

        let checked_stops = harness.state.effective_stops_for_submit(Some(&outer));
        assert_eq!(checked_stops, 0);
        let inner = must_enter(&mut harness.state, "checked", "alice");
        let checked_write = must_start_write(&mut harness.state, "checked", checked_stops);
        assert!(harness.commit_submit(checked_write, true));
        harness.state.leave_in_flight(inner);
        harness.state.leave_in_flight(outer);
        harness.finish_running();
        harness.drain();

        assert_eq!(harness.ran, ["running"]);
        assert_eq!(harness.durable_hold, id_set(&["queued", "checked"]));

        let after_outer = must_enter(&mut harness.state, "after", "alice");
        let after_stops = harness.state.effective_stops_for_submit(Some(&after_outer));
        assert_eq!(after_stops, 1);
        let after_write = must_start_write(&mut harness.state, "after", after_stops);
        assert!(harness.commit_submit(after_write, true));
        harness.state.leave_in_flight(after_outer);
        harness.drain();
        assert_eq!(harness.ran, ["running", "queued", "checked", "after"]);
        assert!(harness.durable_hold.is_empty());
        assert!(harness.state.hold_successors().is_empty());

        // Session closed and recreated during pre-admission checks: stale ticket ignored.
        let mut old_session = SessionQueueHold::new(10);
        let stale_ticket = must_enter(&mut old_session, "recreated", "alice");
        assert!(old_session.hold(&[], 1, &[]).is_some());
        let mut new_session = SessionQueueHold::new(11);
        let other_caller = must_enter(&mut new_session, "other", "alice");
        assert_eq!(other_caller.arrived_stops, 0);
        assert!(new_session.hold(&[], 1, &[]).is_some());
        assert_eq!(
            new_session.effective_stops_for_submit(Some(&stale_ticket)),
            1
        );
        assert!(new_session.should_lift_on_submit(true, 1));
        new_session.leave_in_flight(stale_ticket);
        assert!(new_session.hold_successors().contains_key("other"));
        new_session.leave_in_flight(other_caller);
    }

    #[test]
    fn message_ending_during_pre_admission_checks_leaves_no_hold_behind() {
        for refused in [false, true] {
            let mut harness = MockQueueHarness::with_running_turn(1);
            let ticket = must_enter(&mut harness.state, "gone", "alice");
            assert!(harness.stop(1).is_some());
            harness.store_hold();

            if refused {
                harness.state.retire("gone", false, None);
            }
            harness.state.leave_in_flight(ticket);
            assert!(harness.state.hold_successors().is_empty());
            assert!(harness.state.held_requests().is_empty());
            assert!(!harness.state.has_any_hold());

            harness.finish_running();
            let after_caller = must_enter(&mut harness.state, "after", "alice");
            let after_write =
                must_start_write(&mut harness.state, "after", after_caller.arrived_stops);
            assert!(harness.commit_submit(after_write, true));
            harness.state.leave_in_flight(after_caller);
            harness.drain();

            assert_eq!(harness.ran, ["running", "after"]);
            assert!(harness.durable_hold.is_empty());
        }
    }

    #[derive(Clone, Copy)]
    enum FirstCallerExit {
        CancelledBeforeStop,
        CancelledAfterStop,
        RefusedByWrite,
    }

    #[test]
    fn stop_holds_overlapping_retry_when_first_caller_leaves() {
        for exit in [
            FirstCallerExit::CancelledBeforeStop,
            FirstCallerExit::CancelledAfterStop,
            FirstCallerExit::RefusedByWrite,
        ] {
            let mut harness = MockQueueHarness::with_running_turn(1);
            let first_caller = must_enter(&mut harness.state, "x", "alice");
            let second_caller = must_enter(&mut harness.state, "x", "alice");

            match exit {
                FirstCallerExit::CancelledBeforeStop => {
                    harness.state.leave_in_flight(first_caller);
                    assert!(harness.stop(1).is_some());
                    harness.store_hold();
                }
                FirstCallerExit::CancelledAfterStop => {
                    assert!(harness.stop(1).is_some());
                    harness.store_hold();
                    harness.state.leave_in_flight(first_caller);
                }
                FirstCallerExit::RefusedByWrite => {
                    assert!(harness.stop(1).is_some());
                    harness.store_hold();
                    let first_write =
                        must_start_write(&mut harness.state, "x", first_caller.arrived_stops);
                    harness.state.retire_write(first_write, false);
                    harness.state.leave_in_flight(first_caller);
                }
            }

            let second_write =
                must_start_write(&mut harness.state, "x", second_caller.arrived_stops);
            assert!(harness.commit_submit(second_write, true));
            harness.state.leave_in_flight(second_caller);
            harness.finish_running();
            harness.drain();

            assert_eq!(harness.ran, ["running"]);
            assert_eq!(harness.durable_hold, id_set(&["x"]));
            assert!(harness.state.hold_successors().is_empty());

            let stops = harness.state.hold_stops();
            assert!(harness.resume(stops));
            harness.drain();
            assert_eq!(harness.ran, ["running", "x"]);
            assert!(harness.durable_hold.is_empty());
            assert!(harness.state.held_requests().is_empty());
        }
    }

    #[test]
    fn retry_sent_after_stop_resumes_queue_once_stopped_send_leaves() {
        let mut harness = MockQueueHarness::with_running_turn(1);
        harness.add_queued("queued");
        let pre_stop_caller = must_enter(&mut harness.state, "x", "alice");
        assert!(harness.stop(1).is_some());
        harness.store_hold();

        let post_stop_caller = must_enter(&mut harness.state, "x", "alice");
        assert_eq!(post_stop_caller.arrived_stops, 1);
        assert!(harness.state.is_held("x"));

        harness.state.leave_in_flight(pre_stop_caller);
        assert!(!harness.state.is_held("x"));
        assert!(harness.state.hold_successors().contains_key("x"));

        let post_write = must_start_write(&mut harness.state, "x", post_stop_caller.arrived_stops);
        assert!(harness.commit_submit(post_write, true));
        harness.state.leave_in_flight(post_stop_caller);
        harness.finish_running();
        harness.drain();

        assert_eq!(harness.ran, ["running", "queued", "x"]);
        assert!(harness.durable_hold.is_empty());
        assert!(harness.state.held_requests().is_empty());
        assert!(harness.state.hold_successors().is_empty());
    }

    #[test]
    fn retry_already_writing_drops_stop_of_refused_pre_stop_send_but_keeps_second_stop() {
        for stopped_again in [false, true] {
            let mut harness = MockQueueHarness::with_running_turn(1);
            harness.add_queued("queued");

            let pre_caller = must_enter(&mut harness.state, "x", "alice");
            let pre_write = must_start_write(&mut harness.state, "x", pre_caller.arrived_stops);
            assert!(harness.stop(1).is_some());
            harness.state.leave_in_flight(pre_caller);

            let retry_caller = must_enter(&mut harness.state, "x", "alice");
            assert_eq!(retry_caller.arrived_stops, 1);
            let retry_write = must_start_write(&mut harness.state, "x", retry_caller.arrived_stops);

            if stopped_again {
                assert!(harness.stop(1).is_some());
                assert_eq!(harness.state.hold_stops(), 2);
            }

            // First write fails; Stop #1 leaves with it, while Stop #2 still holds the retry.
            harness.state.retire_write(pre_write, false);
            assert_eq!(harness.state.is_held("x"), stopped_again);

            harness.store_hold();
            assert!(harness.commit_submit(retry_write, true));
            harness.state.leave_in_flight(retry_caller);
            harness.finish_running();
            harness.drain();

            assert!(harness.state.hold_successors().is_empty());
            if stopped_again {
                assert_eq!(harness.ran, ["running"]);
                assert_eq!(harness.durable_hold, id_set(&["queued", "x"]));
                assert_eq!(*harness.state.held_requests(), id_set(&["queued", "x"]));
                let stops = harness.state.hold_stops();
                assert!(harness.resume(stops));
                harness.drain();
            }
            assert_eq!(harness.ran, ["running", "queued", "x"]);
            assert!(harness.durable_hold.is_empty());
            assert!(harness.state.held_requests().is_empty());
        }
    }

    #[test]
    fn overlapping_retries_that_both_leave_in_either_order_keep_nothing_reserved() {
        for first_index in [0_usize, 1_usize] {
            let mut harness = MockQueueHarness::with_running_turn(1);
            let first_caller = must_enter(&mut harness.state, "x", "alice");
            let second_caller = must_enter(&mut harness.state, "x", "alice");
            assert!(harness.stop(1).is_some());
            harness.store_hold();

            let (leave_first, leave_second) = if first_index == 0 {
                (first_caller, second_caller)
            } else {
                (second_caller, first_caller)
            };
            harness.state.leave_in_flight(leave_first);
            assert!(harness.state.hold_successors().contains_key("x"));
            assert!(harness.state.is_held("x"));

            harness.state.leave_in_flight(leave_second);
            assert!(harness.state.hold_successors().is_empty());
            assert!(harness.state.held_requests().is_empty());

            harness.finish_running();
            let after_caller = must_enter(&mut harness.state, "after", "alice");
            let after_write =
                must_start_write(&mut harness.state, "after", after_caller.arrived_stops);
            assert!(harness.commit_submit(after_write, true));
            harness.state.leave_in_flight(after_caller);
            harness.drain();

            assert_eq!(harness.ran, ["running", "after"]);
            assert!(harness.durable_hold.is_empty());
        }
    }

    #[test]
    fn send_cancelled_during_write_commits_and_leaves_stop_to_committed_row_while_retry_waits() {
        let mut harness = MockQueueHarness::with_running_turn(1);
        let first_caller = must_enter(&mut harness.state, "x", "alice");
        let second_caller = must_enter(&mut harness.state, "x", "alice");
        let first_write = must_start_write(&mut harness.state, "x", first_caller.arrived_stops);

        assert!(harness.stop(1).is_some());
        harness.state.leave_in_flight(first_caller);
        assert!(harness.state.hold_successors().contains_key("x"));

        // Cancelled caller's write commits the single row and transfers the Stop to it.
        assert!(harness.commit_submit(first_write, true));
        harness.store_hold();

        // Waiting retry observes the existing row (created = false) and lifts nothing.
        let second_write = must_start_write(&mut harness.state, "x", second_caller.arrived_stops);
        assert!(!harness.commit_submit(second_write, true));
        harness.state.leave_in_flight(second_caller);
        harness.finish_running();
        harness.drain();

        assert_eq!(harness.ran, ["running"]);
        assert_eq!(harness.durable_hold, id_set(&["x"]));
        assert_eq!(*harness.state.held_requests(), id_set(&["x"]));
        assert!(harness.state.hold_successors().is_empty());
        let queued_ids: Vec<&str> = harness
            .pending
            .iter()
            .filter(|row| row.status == AdmissionQueueStatus::Queued)
            .map(|row| row.request_id.as_str())
            .collect();
        assert_eq!(queued_ids, ["x"]);
    }

    #[test]
    fn next_queued_orders_redirects_first_and_hold_captures_transfers_and_replacements() {
        let pending = vec![
            QueuedAdmission {
                admission_id: "adm-run".to_owned(),
                request_id: "run".to_owned(),
                status: AdmissionQueueStatus::Started,
                generation: Some(2),
                seq: 1,
                is_redirect: false,
            },
            QueuedAdmission {
                admission_id: "adm-later".to_owned(),
                request_id: "later".to_owned(),
                status: AdmissionQueueStatus::Started,
                generation: Some(3),
                seq: 2,
                is_redirect: false,
            },
            QueuedAdmission {
                admission_id: "adm-q1".to_owned(),
                request_id: "q1".to_owned(),
                status: AdmissionQueueStatus::Queued,
                generation: None,
                seq: 3,
                is_redirect: false,
            },
            QueuedAdmission {
                admission_id: "adm-redir".to_owned(),
                request_id: "redir".to_owned(),
                status: AdmissionQueueStatus::Queued,
                generation: None,
                seq: 4,
                is_redirect: true,
            },
        ];
        assert!(queue_order(&pending[0]) < queue_order(&pending[3]));
        let head = SessionQueueHold::next_queued(&pending);
        assert_eq!(head.map(|row| row.request_id.as_str()), Some("redir"));

        let mut state = SessionQueueHold::new(7);
        assert_eq!(state.session_instance(), 7);
        assert_eq!(
            state.reserve_replacement("edit-q1", Some("q1"), "alice"),
            Ok(())
        );
        let outcome = state.hold(&pending, 2, &[("adm-steer", "steer-req")]);
        assert!(outcome.is_some());
        assert!(state.queue_held(&pending));
        assert!(state.is_held("later"));
        assert!(state.is_held("steer-req"));
        assert!(state.is_held("edit-q1"));

        state.retire("edit-q1", true, None);
        assert!(state.held_requests().contains("edit-q1"));
        state.inherit_stored("inherited-edit", true);
        assert!(state.held_requests().contains("inherited-edit"));

        let version_before_lift = state.hold_version();
        state.lift();
        assert!(!state.restore(version_before_lift, ["stale-row"]));
        assert!(state.held_requests().is_empty());
    }

    #[test]
    fn re_reserving_replacement_preserves_callers_writes_and_stop_state() {
        let mut state = SessionQueueHold::new(3);
        let caller = must_enter(&mut state, "edit-1", "alice");
        let write = must_start_write(&mut state, "edit-1", caller.arrived_stops);
        assert!(state.hold(&[], 1, &[]).is_some());

        assert_eq!(
            state.reserve_replacement("edit-1", Some("orig-1"), "bob"),
            Ok(())
        );
        assert_eq!(state.reserve_replacement("edit-1", None, ""), Ok(()));

        let Some(reserved) = state.hold_successors().get("edit-1") else {
            panic!("reservation must remain present");
        };
        assert_eq!(reserved.replaces.as_deref(), Some("orig-1"));
        assert_eq!(reserved.principal_id, "bob");
        assert_eq!(reserved.stopped, 1);
        assert_eq!(reserved.callers, [0]);
        assert_eq!(reserved.writes, [0]);
        assert!(state.is_held("edit-1"));

        state.retire_write(write, false);
        assert!(state.hold_successors().contains_key("edit-1"));
        state.leave_in_flight(caller);
        assert!(state.hold_successors().is_empty());
    }

    #[test]
    fn successor_and_ticket_capacity_caps_fail_closed_without_corrupting_tickets() {
        let mut state = SessionQueueHold::new(1);
        for idx in 0..MAX_HOLD_SUCCESSORS {
            assert_eq!(
                state.reserve_replacement(format!("new-{idx}"), Some("old"), "alice"),
                Ok(())
            );
        }
        assert_eq!(
            state.reserve_replacement("overflow-rep", Some("old"), "alice"),
            Err(QueueHoldCapacityError::MaxSuccessorsReached {
                limit: MAX_HOLD_SUCCESSORS,
            })
        );
        assert_eq!(
            state.enter_in_flight("overflow-in-flight", "alice"),
            Err(QueueHoldCapacityError::MaxSuccessorsReached {
                limit: MAX_HOLD_SUCCESSORS,
            })
        );
        assert_eq!(
            state.start_write("overflow-write", 0),
            Err(QueueHoldCapacityError::MaxSuccessorsReached {
                limit: MAX_HOLD_SUCCESSORS,
            })
        );
        assert_eq!(state.hold_successors().len(), MAX_HOLD_SUCCESSORS);

        let mut busy_state = SessionQueueHold::new(2);
        let mut caller_tickets = Vec::with_capacity(MAX_RESERVATION_TICKETS);
        let mut write_tickets = Vec::with_capacity(MAX_RESERVATION_TICKETS);
        for _ in 0..MAX_RESERVATION_TICKETS {
            caller_tickets.push(must_enter(&mut busy_state, "busy", "alice"));
            write_tickets.push(must_start_write(&mut busy_state, "busy", 0));
        }
        assert_eq!(
            busy_state.enter_in_flight("busy", "alice"),
            Err(QueueHoldCapacityError::MaxCallersReached {
                limit: MAX_RESERVATION_TICKETS,
            })
        );
        assert_eq!(
            busy_state.start_write("busy", 0),
            Err(QueueHoldCapacityError::MaxWritesReached {
                limit: MAX_RESERVATION_TICKETS,
            })
        );
        assert!(busy_state.hold(&[], 1, &[]).is_some());
        for ticket in caller_tickets {
            busy_state.leave_in_flight(ticket);
        }
        assert!(busy_state.is_held("busy"));
        for ticket in write_tickets {
            busy_state.retire_write(ticket, false);
        }
        assert!(busy_state.hold_successors().is_empty());
    }

    #[test]
    fn max_hold_requests_latches_fail_closed_until_lift() {
        let unrelated = QueuedAdmission {
            admission_id: "adm-unrelated".to_owned(),
            request_id: "unrelated".to_owned(),
            status: AdmissionQueueStatus::Queued,
            generation: None,
            seq: 1,
            is_redirect: false,
        };

        // Exact cap with a committed held successor marks pending_store_hold_ids saturated.
        let mut state = SessionQueueHold::new(1);
        fill_held_to_cap(&mut state);
        let caller = must_enter(&mut state, "extra-succ", "alice");
        assert!(state.hold(&[], 1, &[]).is_some());
        let snapshot = state.pending_store_hold_ids(|id, _| id == "extra-succ");
        assert_eq!(snapshot.request_ids.len(), MAX_HOLD_REQUESTS);
        assert!(snapshot.saturated);

        // retire(committed = true) past cap latches overflow_hold_all fail-closed.
        state.retire("extra-succ", true, None);
        state.leave_in_flight(caller);
        assert!(state.is_overflow_held());
        assert!(state.is_held("unrelated"));
        assert!(state.holds_head(Some(&unrelated)));
        assert!(state.has_any_hold());
        assert!(state.should_store_overtaken("unrelated"));
        assert!(state.pending_store_hold_ids(|_, _| false).saturated);

        // Only lift() clears the fail-closed overflow latch.
        state.lift();
        assert!(!state.is_overflow_held());
        assert!(!state.has_any_hold());
        assert!(!state.is_held("unrelated"));

        // restore(), inherit_stored(), and hold() also latch fail-closed past cap.
        fill_held_to_cap(&mut state);
        let version = state.hold_version();
        assert!(state.restore(version, ["overflow-restore"]));
        assert!(state.is_overflow_held());
        state.lift();

        fill_held_to_cap(&mut state);
        state.inherit_stored("overflow-inherit", true);
        assert!(state.is_overflow_held());
        state.lift();

        fill_held_to_cap(&mut state);
        assert!(state.hold(&[unrelated], 1, &[]).is_some());
        assert!(state.is_overflow_held());
        let stops = state.hold_stops();
        assert!(state.release(stops, false));
        assert!(!state.is_overflow_held());
    }
}
