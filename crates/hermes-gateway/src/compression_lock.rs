//! Hold a fresh turn behind a context compression that is still committing.
//!
//! A compression can outlive the turn that started it, so a message arriving
//! right after that turn ended finds the session idle while the compression
//! lease is still held. Started at once, that turn would load the transcript
//! the compression is about to replace, and its own compression would later
//! commit that pre-commit snapshot. The fresh-turn path waits here, up to the
//! turn-hold budget, so a compression that commits inside the budget is the
//! history the turn loads. Past the budget the turn proceeds: the
//! watermark-fenced in-place commit keeps the turn's rows as live concurrent
//! tail ([`hermes_storage::StateStore::replace_messages_in_place_compressed`]).
//! Until the budget is known, a held or unanswered lock waits for a clear
//! reading or displacement, not a guessed deadline.
//!
//! For an in-place attempt that attested its captured watermark in this
//! process ([`CompressionHoldCoordinator::attest_in_place_fenced`]), the
//! budget is charged per attempt, not per turn. Every other holder (rotating,
//! watermark-less, another process's, unidentified) keeps the full per-turn
//! wait, because a turn released early can append rows that holder's commit
//! would lose. Credit is charged per compression attempt and only for time
//! the lock was actually observed held by that holder: the span between two
//! consecutive reads in one hold that both returned it (read durations are
//! not counted, so a stalled first read can never charge its own latency, or
//! a predecessor's hold, to the holder it finally returns). Turns accumulate
//! that observed time per holder; once it reaches the current budget, later
//! turns proceed at once on that same attempt instead of each waiting another
//! full budget, and a partial total shortens the next turn's wait by exactly
//! what was already observed. Each turn's own wall-clock wait stays capped at
//! the budget.
//!
//! Credit releases a turn only if its holder is still attested after the
//! hold's bookkeeping; otherwise the turn keeps waiting to its original
//! deadline. A displaced hold commits nothing; a cleared lock drops the
//! entry; an unknown read breaks continuity (spans already proven for the
//! same holder stay counted, the unobserved gap does not); a different holder
//! replaces the entry. The attempt keeps running and commits behind its
//! watermark fence exactly as after the first expiry.
//!
//! The hold itself is a state machine (the private `CompressionHold`) driven
//! by completed lock reads, budget arrivals, park elapses, and deadline
//! reaches - fully deterministic under a virtual [`HoldClocks`] - while
//! [`hold_for_inflight_compression`] drives it from async lock reads,
//! budget reads, and injectable timers.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_agent::{DeferredCompression, DeferredRoute};
use hermes_core::{HermesError, HermesResult, SessionId};
use hermes_storage::StateStore;
use time::OffsetDateTime;
use tracing::warn;

/// Poll cadence between lock reads: a `/stop` is never stuck behind a long park.
pub const HOLD_POLL_INTERVAL: Duration = Duration::from_millis(250);
/// Budget the busy-path decision probe waits for one lock reading before
/// assuming the lock is held.
pub const DECISION_PROBE_TIMEOUT: Duration = Duration::from_secs(1);
/// Default turn-hold budget: the wall-clock ceiling one turn waits behind a
/// session's in-flight compression before proceeding on the live transcript.
pub const DEFAULT_TURN_HOLD_BUDGET: Duration = Duration::from_secs(10);
/// Sessions tracked in the wait-credit ledger before the oldest is evicted.
pub const SPENT_LEDGER_MAX: usize = 512;

/// Typed observation of one compression-lock read.
///
/// The variants distinguish a confirmed watermark-protected in-place
/// compression holder from every other reading: a named holder is confirmed
/// only while its attestation is live, a held-but-unnamed reading (a failed
/// read assumed active, or a probe that only answers held or clear) is never
/// confirmed, and [`CompressionLockRead::Clear`] means no lock at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressionLockRead {
    /// The session's compression lock reads clear.
    Clear,
    /// The lock reads held, but the reading could not name the attempt: a
    /// failed read assumed active, or a decision probe that only answers
    /// held or clear. Such a hold waits the full per-turn budget.
    HeldByUnknownAttempt,
    /// The lock reads held by one named attempt.
    Held {
        /// The attempt's unique lock holder name.
        holder: String,
    },
}

impl CompressionLockRead {
    /// Whether the lock reads held, whatever the reading could name.
    pub fn is_active(&self) -> bool {
        !matches!(self, Self::Clear)
    }

    /// The named holder, when the reading could name one.
    pub fn holder(&self) -> Option<&str> {
        match self {
            Self::Held { holder } => Some(holder),
            _ => None,
        }
    }
}

/// The two clocks a compression hold consults: monotonic time for wait
/// accounting and deadlines, wall time for durable lease expiry.
///
/// Monotonic time is a [`Duration`] since the clock's own epoch so a virtual
/// clock can advance it deterministically in tests; production uses
/// [`SystemHoldClocks`], whose epoch is process start.
pub trait HoldClocks: Send + Sync {
    /// Monotonic reading since the clock's epoch; never steps backwards.
    fn monotonic(&self) -> Duration;
    /// Wall-clock reading, compared against durable lease expiry.
    fn wall(&self) -> OffsetDateTime;
}

/// Production clocks: monotonic time since process start and the real wall
/// clock.
#[derive(Debug, Default, Clone, Copy)]
pub struct SystemHoldClocks;

impl SystemHoldClocks {
    fn process_monotonic() -> Duration {
        static PROCESS_START: OnceLock<Instant> = OnceLock::new();
        PROCESS_START.get_or_init(Instant::now).elapsed()
    }
}

impl HoldClocks for SystemHoldClocks {
    fn monotonic(&self) -> Duration {
        Self::process_monotonic()
    }

    fn wall(&self) -> OffsetDateTime {
        OffsetDateTime::now_utc()
    }
}

/// Async parking the hold's driver performs, injectable so tests run the
/// driver on a virtual clock without real sleeps.
#[async_trait]
pub trait HoldTimers: Send + Sync {
    /// Resolve once the monotonic clock reaches `until`.
    async fn sleep_until(&self, until: Duration);
}

/// Production timers backed by `tokio::time`.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokioHoldTimers;

#[async_trait]
impl HoldTimers for TokioHoldTimers {
    async fn sleep_until(&self, until: Duration) {
        let remaining = until.saturating_sub(SystemHoldClocks::process_monotonic());
        tokio::time::sleep(remaining).await;
    }
}

/// Reads a session's compression lock.
#[async_trait]
pub trait CompressionLockReader: Send + Sync {
    /// One typed lock read. A failed read is reported as held by an unknown
    /// attempt so a possible parent-session rotation is never interrupted.
    async fn read(&self, session_key: &str) -> CompressionLockRead;
}

/// The session's durable compression lease, read through the state store.
///
/// The gateway keys turns by their [`SessionId`] directly, so the reader
/// resolves a lock holder by the same identifier a turn is admitted under.
#[derive(Debug, Clone)]
pub struct StateStoreLockReader {
    store: Arc<StateStore>,
}

impl StateStoreLockReader {
    /// Read the given store's compression locks.
    pub fn new(store: Arc<StateStore>) -> Self {
        Self { store }
    }
}

#[async_trait]
impl CompressionLockReader for StateStoreLockReader {
    async fn read(&self, session_key: &str) -> CompressionLockRead {
        let session_id = SessionId(session_key.to_owned());
        let store = Arc::clone(&self.store);
        // The lookup takes the store's connection mutex, a synchronous lock a
        // contended writer can hold indefinitely. Offloading it keeps this
        // task awaitable: every `tokio::select!` deadline arm that races a
        // read - the turn-hold budget, the decision probe - preempts cleanly
        // instead of stalling behind the mutex.
        match tokio::task::spawn_blocking(move || store.compression_lock_holder(&session_id)).await
        {
            Ok(Ok(None)) => CompressionLockRead::Clear,
            Ok(Ok(Some(holder))) => CompressionLockRead::Held { holder },
            Ok(Err(error)) => {
                warn!(
                    session_key = crate::server::sanitize_audit_identifier(session_key),
                    %error,
                    "compression in-flight check failed; treating compression as active"
                );
                CompressionLockRead::HeldByUnknownAttempt
            }
            Err(error) => {
                warn!(
                    session_key = crate::server::sanitize_audit_identifier(session_key),
                    %error,
                    "compression in-flight check task failed; treating compression as active"
                );
                CompressionLockRead::HeldByUnknownAttempt
            }
        }
    }
}

/// Source of the turn-hold budget a hold waits within.
#[async_trait]
pub trait HoldBudgetSource: Send + Sync {
    /// The per-turn hold budget. The reading may take as long as the
    /// settings it reads take to load; while it is outstanding the hold
    /// waits for a clear reading or displacement, not a guessed deadline.
    async fn budget(&self) -> Duration;
}

/// A fixed turn-hold budget, read at once.
#[derive(Debug, Clone, Copy)]
pub struct ConstHoldBudget(Duration);

#[async_trait]
impl HoldBudgetSource for ConstHoldBudget {
    async fn budget(&self) -> Duration {
        self.0
    }
}

/// Whether the turn this hold guards is still the session's current run.
///
/// A `/stop` or a newer run displaces the waiting turn; the hold then
/// resolves without charging anything.
pub trait HoldDisplacement: Send + Sync {
    /// The displacement verdict right now.
    fn is_current(&self) -> bool;
}

/// How a compression hold resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldDecision {
    /// The turn may start: the lock read clear, the budget ran out, or
    /// confirmed wait credit released the turn early.
    Admit,
    /// The turn was displaced while waiting; the caller drops it.
    Displaced,
}

impl HoldDecision {
    /// Whether the waiting turn may start.
    pub fn admits(self) -> bool {
        matches!(self, Self::Admit)
    }
}

/// The busy-path decision probe's answer: only [`CompressionDecision::Clear`]
/// permits interruption or hygiene; [`CompressionDecision::Unknown`] is a
/// timeout, not a confirmed lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionDecision {
    /// The lock reads clear.
    Clear,
    /// The lock reads held.
    Active,
    /// The probe timed out; treated as active without being confirmed.
    Unknown,
}

/// The instant an in-process watermark-fenced attestation lapses, on both
/// clocks.
///
/// The bound is read before the lock claim, so it never outlives the claimed
/// row's first expiry: past that instant a successor may reclaim the row by
/// TTL while the attempt has not released (a failed refresher never
/// withdraws). Refreshes never extend it. The wall clock is the one lock
/// expiry is compared against; the monotonic bound also ends the attestation
/// when the wall clock is stepped back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeaseBound {
    /// Wall-clock bound: no later than the claimed row's first expiry.
    wall: OffsetDateTime,
    /// Monotonic bound: ends the attestation even when the wall clock steps.
    monotonic: Duration,
}

/// Lock time a session's turns observed one holder hold while a turn waited
/// on it.
///
/// `seconds` counts only spans proven held (no instant is counted twice:
/// every counted span ends by `until`). `pending_to` beyond `until` is a
/// waited tail after the last read that saw the holder; it counts once a
/// later read sees the same holder again, proving it held throughout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedWait {
    /// The holder the observed time is charged to.
    holder: String,
    /// Time the holder was proven to hold the lock while turns waited.
    seconds: Duration,
    /// End of the last span proven held.
    until: Duration,
    /// Waited tail after `until` that a later read of the same holder may
    /// prove, when it exceeds `until`.
    pending_to: Option<Duration>,
}

impl ObservedWait {
    /// The holder this observed time is charged to.
    pub fn holder(&self) -> &str {
        &self.holder
    }

    /// Time the holder was proven to hold the lock while turns waited.
    pub fn seconds(&self) -> Duration {
        self.seconds
    }

    /// The waited tail a later read of the same holder may yet prove.
    pub fn pending_tail(&self) -> Duration {
        self.pending_to
            .filter(|pending| *pending > self.until)
            .map_or(Duration::ZERO, |pending| pending.saturating_sub(self.until))
    }
}

/// The session-keyed wait-credit ledger, bounded at [`SPENT_LEDGER_MAX`].
///
/// A re-put moves the session to the newest position so live entries outlast
/// stale ones; the oldest sessions are evicted first.
#[derive(Debug, Default)]
struct WaitCreditLedger {
    entries: HashMap<String, ObservedWait>,
    order: VecDeque<String>,
}

impl WaitCreditLedger {
    /// The entry charged to `holder`, when the ledger's newest entry for this
    /// session names it.
    fn entry(&self, session_key: &str, holder: &str) -> Option<ObservedWait> {
        self.entries
            .get(session_key)
            .filter(|observed| observed.holder == holder)
            .cloned()
    }

    /// Record the session's newest observed wait, evicting the oldest session
    /// when the ledger is at capacity.
    fn put(&mut self, session_key: &str, observed: ObservedWait) {
        self.order.retain(|key| key != session_key);
        self.order.push_back(session_key.to_owned());
        self.entries.insert(session_key.to_owned(), observed);
        while self.order.len() > SPENT_LEDGER_MAX {
            match self.order.pop_front() {
                Some(oldest) => {
                    self.entries.remove(&oldest);
                }
                None => break,
            }
        }
    }

    /// Drop the session's entry; a cleared lock has no attempt left to charge.
    fn remove(&mut self, session_key: &str) {
        self.entries.remove(session_key);
        self.order.retain(|key| key != session_key);
    }
}

/// The entry plus the proven-held span `[start, end]`; only the part after the
/// entry's `until` is new.
fn with_span(
    entry: Option<ObservedWait>,
    holder: &str,
    start: Duration,
    end: Duration,
) -> ObservedWait {
    match entry {
        None => ObservedWait {
            holder: holder.to_owned(),
            seconds: end.saturating_sub(start),
            until: end.max(start),
            pending_to: None,
        },
        Some(entry) => ObservedWait {
            holder: entry.holder,
            seconds: entry
                .seconds
                .saturating_add(end.saturating_sub(start.max(entry.until))),
            until: entry.until.max(end),
            pending_to: entry.pending_to,
        },
    }
}

/// Process-shared wait-credit accounting and in-place watermark-fenced
/// attestations for compression holds.
///
/// The coordinator is shared by every hold in the process, so one turn's
/// observed wait behind an attempt shortens the next turn's wait behind the
/// same attempt. Production reaches it through
/// [`global_compression_coordinator`]; tests build their own with a virtual
/// [`HoldClocks`].
pub struct CompressionHoldCoordinator {
    clocks: Arc<dyn HoldClocks>,
    attestations: Mutex<HashMap<String, LeaseBound>>,
    ledger: Mutex<WaitCreditLedger>,
}

impl CompressionHoldCoordinator {
    /// Create a coordinator reading the given clocks.
    pub fn new(clocks: Arc<dyn HoldClocks>) -> Self {
        Self {
            clocks,
            attestations: Mutex::new(HashMap::new()),
            ledger: Mutex::new(WaitCreditLedger::default()),
        }
    }

    /// The clocks this coordinator reads.
    pub fn clocks(&self) -> &dyn HoldClocks {
        self.clocks.as_ref()
    }

    /// The attestation lapse bound for a lease of `ttl`, read before the
    /// lock claim so it is no later than the claimed row's first expiry.
    pub fn lease_bound(&self, ttl: Duration) -> Option<LeaseBound> {
        let wall = self
            .clocks
            .wall()
            .checked_add(time::Duration::try_from(ttl).ok()?)?;
        Some(LeaseBound {
            wall,
            monotonic: self.clocks.monotonic().checked_add(ttl)?,
        })
    }

    /// Attest `holder` as a watermark-fenced in-place attempt until its
    /// bound lapses or [`Self::withdraw`] is called.
    ///
    /// A compressor that summarizes in place attests itself after it captures
    /// the watermark for its own fixed mode, and withdraws when it releases
    /// the lock. Configuration is never read.
    pub fn attest_in_place_fenced(&self, holder: &str, bound: LeaseBound) {
        if holder.is_empty() {
            return;
        }
        self.lock_attestations().insert(holder.to_owned(), bound);
    }

    /// Withdraw `holder`'s attestation; releasing the lock withdraws before
    /// the lock row goes.
    pub fn withdraw(&self, holder: &str) {
        self.lock_attestations().remove(holder);
    }

    /// Whether `holder` is a live, unlapsed, watermark-fenced in-place
    /// attempt of this exact name.
    pub fn is_in_place_fenced(&self, holder: Option<&str>) -> bool {
        let Some(holder) = holder.filter(|holder| !holder.is_empty()) else {
            return false;
        };
        let Some(bound) = self.lock_attestations().get(holder).copied() else {
            return false;
        };
        self.clocks.wall() < bound.wall && self.clocks.monotonic() < bound.monotonic
    }

    /// Charge `holder` for `[start, end]`, a span a turn waited while it held
    /// the lock (the hygiene turn-hold path).
    ///
    /// Only a confirmed watermark-fenced in-place attempt is charged, and
    /// only a real forward span: an empty session key, an unconfirmed
    /// holder, or an empty or reversed span charges nothing.
    pub fn note_turn_hold_observed(
        &self,
        session_key: &str,
        holder: Option<&str>,
        start: Duration,
        end: Duration,
    ) {
        if session_key.is_empty() || start >= end || !self.is_in_place_fenced(holder) {
            return;
        }
        let Some(holder) = holder else {
            return;
        };
        let entry = self.observed_entry(session_key, holder);
        let span = with_span(entry, holder, start, end);
        self.put_observed(session_key, span);
    }

    /// The session's newest observed wait, whatever holder it names.
    pub fn observed_wait(&self, session_key: &str) -> Option<ObservedWait> {
        self.lock_ledger().entries.get(session_key).cloned()
    }

    /// The entry charged to one holder, when the session's newest names it.
    fn observed_entry(&self, session_key: &str, holder: &str) -> Option<ObservedWait> {
        self.lock_ledger().entry(session_key, holder)
    }

    /// Record the session's newest observed wait.
    fn put_observed(&self, session_key: &str, observed: ObservedWait) {
        self.lock_ledger().put(session_key, observed);
    }

    /// Drop the session's entry.
    fn remove_observed(&self, session_key: &str) {
        self.lock_ledger().remove(session_key);
    }

    /// A read starting at `read_started` saw `holder`: an earlier waited tail
    /// up to then is proven.
    fn confirm_pending(&self, session_key: &str, holder: &str, read_started: Duration) {
        let Some(entry) = self.observed_entry(session_key, holder) else {
            return;
        };
        let until = entry.until;
        let Some(pending_to) = entry.pending_to.filter(|pending| *pending > until) else {
            return;
        };
        let upto = pending_to.min(read_started);
        let mut confirmed = with_span(Some(entry), holder, until, upto);
        confirmed.pending_to = (upto < pending_to).then_some(pending_to);
        self.put_observed(session_key, confirmed);
    }

    fn lock_attestations(&self) -> std::sync::MutexGuard<'_, HashMap<String, LeaseBound>> {
        self.attestations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock_ledger(&self) -> std::sync::MutexGuard<'_, WaitCreditLedger> {
        self.ledger
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl std::fmt::Debug for CompressionHoldCoordinator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CompressionHoldCoordinator")
            .finish_non_exhaustive()
    }
}

static GLOBAL_COORDINATOR: OnceLock<Arc<CompressionHoldCoordinator>> = OnceLock::new();

fn shared_compression_coordinator() -> &'static Arc<CompressionHoldCoordinator> {
    GLOBAL_COORDINATOR
        .get_or_init(|| Arc::new(CompressionHoldCoordinator::new(Arc::new(SystemHoldClocks))))
}

/// The process-wide hold coordinator, on the system clocks.
///
/// The compressor side of the attestation contract (an in-place attempt
/// attesting its captured watermark, and withdrawing on release) reaches this
/// same coordinator.
pub fn global_compression_coordinator() -> &'static CompressionHoldCoordinator {
    let coordinator: &'static CompressionHoldCoordinator = shared_compression_coordinator();
    coordinator
}

/// This hold's reads behind one holder.
///
/// A holder seen by two consecutive reads held the lock between them; time
/// before the first read returned it (including that read's own latency) is
/// never counted. `proven` is the holder's ledger entry when this hold first
/// saw it, plus every span this hold proved before an unknown read broke
/// continuity, folded in as reads finish. `since`..`latest` is the current
/// unbroken span (end of its first read, start of its latest read). `broken`
/// holds while no read has seen the holder since an unknown one: the
/// unobserved gap is never counted.
#[derive(Debug, Clone, Default)]
struct Stretch {
    holder: Option<String>,
    proven: Option<ObservedWait>,
    since: Duration,
    latest: Duration,
    broken: bool,
}

impl Stretch {
    /// The proven wait this hold would charge its holder, when one is known.
    fn observed(&self) -> Option<ObservedWait> {
        self.holder
            .as_deref()
            .map(|holder| with_span(self.proven.clone(), holder, self.since, self.latest))
    }
}

/// What the hold's driver should do next.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HoldAction {
    /// A lock read is, or should be, outstanding.
    AwaitingRead,
    /// Parked between reads until `until`, or until the budget read resolves.
    Parking { until: Duration },
    /// The hold resolved.
    Done(HoldDecision),
}

/// What the core is waiting for between events.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HoldPhase {
    /// A lock read is outstanding, started with the budget captured in
    /// `phase_limit`.
    Probing,
    /// Parked between reads until `until`.
    Parking { until: Duration },
    /// The hold resolved.
    Resolved(HoldDecision),
}

/// One fresh turn's compression hold: the wait a turn spends behind another
/// attempt's in-flight compression.
///
/// The hold owns the session's claimed admission slot, so no other hold
/// writes this session's ledger entry while it runs. Drive it with the
/// completed reads, budget arrivals, park elapses, and deadline reaches the
/// driver observes; every decision - handoffs, credit, expiry, displacement -
/// is made here, deterministically on the coordinator's clock.
struct CompressionHold<'a> {
    coordinator: &'a CompressionHoldCoordinator,
    session_key: String,
    started: Duration,
    budget: Option<Duration>,
    held_logged: bool,
    stretch: Stretch,
    phase: HoldPhase,
    phase_limit: Option<Duration>,
}

impl<'a> CompressionHold<'a> {
    /// Begin a hold for one session's fresh turn, starting the clock now.
    fn new(coordinator: &'a CompressionHoldCoordinator, session_key: &str) -> Self {
        Self {
            coordinator,
            session_key: session_key.to_owned(),
            started: coordinator.clocks().monotonic(),
            budget: None,
            held_logged: false,
            stretch: Stretch::default(),
            phase: HoldPhase::Probing,
            phase_limit: None,
        }
    }

    /// The hold's wall-clock deadline: its start plus the budget, once known.
    fn deadline(&self) -> Option<Duration> {
        self.budget
            .and_then(|budget| self.started.checked_add(budget))
    }

    /// Dispatch the first lock read.
    fn start(&mut self) -> HoldAction {
        self.dispatch_probe()
    }

    /// Dispatch a lock read; the budget captured now is the only one that
    /// may release a turn early on that read's completion.
    fn dispatch_probe(&mut self) -> HoldAction {
        self.phase = HoldPhase::Probing;
        self.phase_limit = self.budget;
        HoldAction::AwaitingRead
    }

    /// The settings budget resolved. The first arrival arms the deadline and
    /// interrupts a park between reads so the holder is rechecked at once;
    /// later arrivals change nothing.
    fn budget_arrived(&mut self, budget: Duration, current: bool) -> HoldAction {
        if !current {
            self.phase = HoldPhase::Resolved(HoldDecision::Displaced);
            return HoldAction::Done(HoldDecision::Displaced);
        }
        if self.budget.is_some() {
            return self.phase_action();
        }
        self.budget = Some(budget);
        match self.phase {
            HoldPhase::Probing => HoldAction::AwaitingRead,
            HoldPhase::Parking { .. } => self.dispatch_probe(),
            HoldPhase::Resolved(decision) => HoldAction::Done(decision),
        }
    }

    /// The action that continues the current phase unchanged.
    fn phase_action(&self) -> HoldAction {
        match self.phase {
            HoldPhase::Probing => HoldAction::AwaitingRead,
            HoldPhase::Parking { until } => HoldAction::Parking { until },
            HoldPhase::Resolved(decision) => HoldAction::Done(decision),
        }
    }

    /// One lock read completed, from `started` to `finished`.
    fn read_completed(
        &mut self,
        started: Duration,
        finished: Duration,
        read: &CompressionLockRead,
        current: bool,
    ) -> HoldAction {
        if !current {
            self.phase = HoldPhase::Resolved(HoldDecision::Displaced);
            return HoldAction::Done(HoldDecision::Displaced);
        }
        if !read.is_active() {
            // Lock clear: no attempt left to charge.
            self.coordinator.remove_observed(&self.session_key);
            self.phase = HoldPhase::Resolved(HoldDecision::Admit);
            return HoldAction::Done(HoldDecision::Admit);
        }
        if !self.held_logged {
            self.held_logged = true;
            tracing::info!(
                session_key = crate::server::sanitize_audit_identifier(&self.session_key),
                "Holding new turn for compression"
            );
        }
        self.after_read(read.holder(), started, finished);
        match self.phase_limit {
            None => {
                if self.budget.is_none() {
                    let until = finished.saturating_add(HOLD_POLL_INTERVAL);
                    self.phase = HoldPhase::Parking { until };
                    HoldAction::Parking { until }
                } else {
                    // The budget arrived during the read: recheck the holder.
                    self.dispatch_probe()
                }
            }
            Some(limit) => self.pace_after_read(limit, finished),
        }
    }

    /// The probe's park elapsed; the next read rechecks the lock.
    fn park_elapsed(&mut self, now: Duration, current: bool) -> HoldAction {
        if !current {
            self.phase = HoldPhase::Resolved(HoldDecision::Displaced);
            return HoldAction::Done(HoldDecision::Displaced);
        }
        if self.deadline().is_some_and(|deadline| now >= deadline) {
            return self.expire(now);
        }
        self.dispatch_probe()
    }

    /// The hold's wall-clock deadline arrived; the turn proceeds on the
    /// uncompressed transcript.
    fn deadline_reached(&mut self, now: Duration, current: bool) -> HoldAction {
        if !current {
            self.phase = HoldPhase::Resolved(HoldDecision::Displaced);
            return HoldAction::Done(HoldDecision::Displaced);
        }
        self.expire(now)
    }

    /// Pace the probe after a read that started with the budget known: the
    /// observed credit may release the turn at once, else the next poll waits
    /// only the credit's shortfall.
    fn pace_after_read(&mut self, limit: Duration, finished: Duration) -> HoldAction {
        let credit = self.stretch_credit();
        if credit >= limit {
            return self.spent(limit, finished);
        }
        let until = finished.saturating_add(HOLD_POLL_INTERVAL.min(limit.saturating_sub(credit)));
        self.phase = HoldPhase::Parking { until };
        HoldAction::Parking { until }
    }

    /// The probe found the budget already observed behind this attempt.
    ///
    /// The holder check is the last operation before early admission,
    /// including after ledger maintenance: withdrawal or lease expiry
    /// invalidates the probe's decision, and the turn keeps waiting to its
    /// original deadline.
    fn spent(&mut self, limit: Duration, finished: Duration) -> HoldAction {
        tracing::info!(
            session_key = crate::server::sanitize_audit_identifier(&self.session_key),
            "Compression hold budget already observed; checking holder"
        );
        self.commit_observed(finished);
        if limit <= self.stretch_credit() {
            self.phase = HoldPhase::Resolved(HoldDecision::Admit);
            return HoldAction::Done(HoldDecision::Admit);
        }
        tracing::info!(
            session_key = crate::server::sanitize_audit_identifier(&self.session_key),
            "Compression wait credit lost its holder before release; holding"
        );
        // Same deadline as before: the retry parks and reads against the
        // turn's original budget, never a fresh one.
        self.dispatch_probe()
    }

    /// The budget ran out on the turn's own wall clock; charge the proven
    /// span and admit.
    fn expire(&mut self, now: Duration) -> HoldAction {
        tracing::info!(
            session_key = crate::server::sanitize_audit_identifier(&self.session_key),
            "Compression hold reached the turn-hold budget"
        );
        self.commit_observed(now);
        self.phase = HoldPhase::Resolved(HoldDecision::Admit);
        HoldAction::Done(HoldDecision::Admit)
    }

    /// Record the observed span for the stretch's holder, when one is
    /// confirmed: the proven spans, with the waited tail pending unless an
    /// unknown read broke continuity.
    fn commit_observed(&self, finished: Duration) {
        let confirmed = self
            .stretch
            .holder
            .as_deref()
            .is_some_and(|holder| self.coordinator.is_in_place_fenced(Some(holder)));
        if !confirmed {
            return;
        }
        if let Some(mut span) = self.stretch.observed() {
            // A later read must confirm the pending tail; after an unknown
            // read the tail is unobserved, so nothing is pending.
            span.pending_to = (!self.stretch.broken).then_some(finished);
            self.coordinator.put_observed(&self.session_key, span);
        }
    }

    /// Observed seconds that may release a turn early.
    ///
    /// While broken the lock may have passed to another attempt, so proven
    /// spans stay recorded but authorize nothing. Only a confirmed in-place,
    /// watermark-fenced attempt keeps a turn released early: any other
    /// holder may drop rows appended before it commits, so its turns each
    /// wait the full budget.
    fn stretch_credit(&self) -> Duration {
        if let Some(holder) = self.stretch.holder.as_deref()
            && !self.stretch.broken
            && self.coordinator.is_in_place_fenced(Some(holder))
        {
            return self
                .stretch
                .observed()
                .map_or(Duration::ZERO, |observed| observed.seconds);
        }
        Duration::ZERO
    }

    /// Fold one completed read into the stretch.
    ///
    /// The hold owns the session's claimed slot, so no other hold writes
    /// this session's ledger entry while it runs: the entry read when the
    /// holder first appears stays the base it folds onto.
    fn after_read(&mut self, seen: Option<&str>, before: Duration, after: Duration) {
        let Some(seen) = seen else {
            // Unreadable: no span crosses this read.
            self.stretch.broken = self.stretch.holder.is_some();
            return;
        };
        if self.stretch.holder.as_deref() == Some(seen) {
            if self.stretch.broken {
                // The same holder seen again: the pre-break span is proven
                // and a fresh span starts at this read's end.
                self.stretch.proven = self.stretch.observed();
                self.stretch.since = after;
                self.stretch.latest = after;
                self.stretch.broken = false;
            } else {
                self.stretch.latest = before;
            }
            return;
        }
        // A different holder: confirm its pending tail from an earlier hold,
        // then charge it from its own ledger entry.
        self.coordinator
            .confirm_pending(&self.session_key, seen, before);
        self.stretch.holder = Some(seen.to_owned());
        self.stretch.proven = self.coordinator.observed_entry(&self.session_key, seen);
        self.stretch.since = after;
        self.stretch.latest = after;
        self.stretch.broken = false;
    }
}

static NEXT_DETACHED_HYGIENE_ID: AtomicU64 = AtomicU64::new(1);
const MAX_DETACHED_HYGIENE: usize = 512;

#[derive(Clone)]
struct DetachedJob {
    id: u64,
    marker: DeferredCompression,
}

/// Owner of one registered detached compression attempt.
///
/// Dropping or cancelling this owner immediately makes its marker inactive and
/// removes only that registration, never a newer attempt for the same session.
pub struct DetachedHygiene {
    gate: CompressionHoldGate,
    session_key: String,
    id: u64,
    running: Arc<AtomicBool>,
    cancelled: Arc<AtomicBool>,
}

impl DetachedHygiene {
    /// Stop this attempt's marker from admitting any further sends.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.running.store(false, Ordering::Release);
    }
}

impl Drop for DetachedHygiene {
    fn drop(&mut self) {
        self.cancel();
        let mut jobs = self
            .gate
            .detached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if jobs
            .get(&self.session_key)
            .is_some_and(|job| job.id == self.id)
        {
            jobs.remove(&self.session_key);
        }
    }
}

/// Everything a fresh turn needs to wait behind a session's in-flight
/// compression: the lock reader, the budget, the timers, and the
/// process-shared wait-credit coordinator.
///
/// The gateway's turn admission holds through [`Self::hold`] before a turn
/// loads its transcript; construct one with [`Self::new`] from the state
/// store (production) or [`Self::with_parts`] (tests).
#[derive(Clone)]
pub struct CompressionHoldGate {
    coordinator: Arc<CompressionHoldCoordinator>,
    reader: Arc<dyn CompressionLockReader>,
    budget: Arc<dyn HoldBudgetSource>,
    timers: Arc<dyn HoldTimers>,
    detached: Arc<Mutex<HashMap<String, DetachedJob>>>,
}

impl CompressionHoldGate {
    /// A production gate: the state store's locks, a fixed budget, tokio
    /// timers, and the process-wide coordinator.
    pub fn new(store: Arc<StateStore>, budget: Duration) -> Self {
        Self {
            coordinator: Arc::clone(shared_compression_coordinator()),
            reader: Arc::new(StateStoreLockReader::new(store)),
            budget: Arc::new(ConstHoldBudget(budget)),
            timers: Arc::new(TokioHoldTimers),
            detached: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// A gate from explicit parts, for tests on virtual clocks.
    pub fn with_parts(
        coordinator: Arc<CompressionHoldCoordinator>,
        reader: Arc<dyn CompressionLockReader>,
        budget: Arc<dyn HoldBudgetSource>,
        timers: Arc<dyn HoldTimers>,
    ) -> Self {
        Self {
            coordinator,
            reader,
            budget,
            timers,
            detached: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Publish one live fenced attempt whose fitting turns may run beside it.
    pub fn register_detached_hygiene(
        &self,
        session_key: &str,
        holder: &str,
        route: DeferredRoute,
    ) -> HermesResult<DetachedHygiene> {
        if session_key.is_empty()
            || holder.is_empty()
            || !self.coordinator.is_in_place_fenced(Some(holder))
        {
            return Err(HermesError::Conflict(
                "detached compression requires a live fenced holder".to_owned(),
            ));
        }
        let previous = NEXT_DETACHED_HYGIENE_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| HermesError::Conflict("detached compression ids exhausted".to_owned()))?;
        let id = previous.saturating_add(1);
        let running = Arc::new(AtomicBool::new(true));
        let cancelled = Arc::new(AtomicBool::new(false));
        let coordinator = Arc::downgrade(&self.coordinator);
        let worker_running = Arc::clone(&running);
        let worker_cancelled = Arc::clone(&cancelled);
        let worker_holder = holder.to_owned();
        let marker = DeferredCompression::new(
            SessionId(session_key.to_owned()),
            holder,
            route,
            move || {
                worker_running.load(Ordering::Acquire)
                    && !worker_cancelled.load(Ordering::Acquire)
                    && coordinator.upgrade().is_some_and(|coordinator| {
                        coordinator.is_in_place_fenced(Some(worker_holder.as_str()))
                    })
            },
        );
        let job = DetachedJob { id, marker };
        let mut jobs = self
            .detached
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        jobs.retain(|_, current| current.marker.is_active());
        if !jobs.contains_key(session_key) && jobs.len() >= MAX_DETACHED_HYGIENE {
            return Err(HermesError::Conflict(
                "too many detached compressions registered".to_owned(),
            ));
        }
        jobs.insert(session_key.to_owned(), job);
        drop(jobs);
        Ok(DetachedHygiene {
            gate: self.clone(),
            session_key: session_key.to_owned(),
            id,
            running,
            cancelled,
        })
    }

    /// Publish the hygiene hook for the session's live fenced holder, if any.
    ///
    /// Production turn dispatch calls this before
    /// [`Self::defer_in_place_turn`] so a fitting turn genuinely runs beside
    /// its compression through the registered detached hygiene path instead
    /// of falling back to the ordinary hold: whenever the session's
    /// compression lock is held by an attempt this process attested as
    /// watermark-fenced in-place, the attempt's fitting turns may run beside
    /// it. Returns the owning guard, or `None` when the lock reads clear, the
    /// holder is unnamed, or the holder is not attested in this process; the
    /// caller must hold the guard for as long as the admission it published
    /// for, because dropping it removes the hook and deactivates its marker.
    pub async fn publish_detached_hygiene_for(
        &self,
        session_key: &str,
        route: &DeferredRoute,
    ) -> Option<DetachedHygiene> {
        if session_key.is_empty() {
            return None;
        }
        let read = tokio::time::timeout(DECISION_PROBE_TIMEOUT, self.reader.read(session_key))
            .await
            .ok()?;
        let holder = read.holder()?;
        self.register_detached_hygiene(session_key, holder, route.clone())
            .ok()
    }

    /// Return the marker for a fitting-turn attempt after confirming its holder.
    pub async fn defer_in_place_turn(
        &self,
        session_key: &str,
        route: &DeferredRoute,
    ) -> Option<DeferredCompression> {
        let job = {
            let jobs = self
                .detached
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            jobs.get(session_key).cloned()
        }?;
        if job.marker.route() != route || !job.marker.is_active() {
            return None;
        }
        let read = tokio::time::timeout(DECISION_PROBE_TIMEOUT, self.reader.read(session_key))
            .await
            .ok()?;
        if read.holder() != Some(job.marker.holder()) || !job.marker.is_active() {
            return None;
        }
        Some(job.marker)
    }

    /// Wait behind this session's in-flight compression until the turn may
    /// start, the budget runs out, confirmed credit releases it, or the
    /// displacement verdict drops it.
    pub async fn hold(
        &self,
        session_key: &str,
        displacement: &dyn HoldDisplacement,
    ) -> HoldDecision {
        hold_for_inflight_compression(
            self.coordinator.as_ref(),
            self.reader.as_ref(),
            self.budget.as_ref(),
            self.timers.as_ref(),
            session_key,
            displacement,
        )
        .await
    }
}

impl std::fmt::Debug for CompressionHoldGate {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CompressionHoldGate")
            .finish_non_exhaustive()
    }
}

/// The in-flight budget read, or a permanent park once it has resolved.
enum PendingBudget<'a> {
    /// The read is outstanding.
    Reading(Pin<Box<dyn Future<Output = Duration> + Send + 'a>>),
    /// The read resolved; the arm parks forever.
    Done,
}

/// Await the budget read, or park forever once it has resolved.
async fn next_budget(pending: &mut PendingBudget<'_>) -> Duration {
    let PendingBudget::Reading(future) = pending else {
        return std::future::pending().await;
    };
    let budget = future.as_mut().await;
    *pending = PendingBudget::Done;
    budget
}

/// The outstanding lock read, or none.
enum PendingProbe<'a> {
    /// A read is outstanding, started at `started`.
    Reading {
        /// Monotonic instant the read was dispatched.
        started: Duration,
        /// The read itself.
        future: Pin<Box<dyn Future<Output = CompressionLockRead> + Send + 'a>>,
    },
    /// No read is outstanding.
    Idle,
}

/// Await the outstanding lock read, or park forever while none is reading.
async fn next_probe_read(probe: &mut PendingProbe<'_>) -> (Duration, CompressionLockRead) {
    let PendingProbe::Reading { started, future } = probe else {
        return std::future::pending().await;
    };
    let read = future.as_mut().await;
    let started = *started;
    *probe = PendingProbe::Idle;
    (started, read)
}

/// Run one fresh turn's compression hold to a decision.
///
/// The probe's first read is dispatched before the budget read can surface,
/// and every park, read, and budget wait races the hold's deadline: the wall
/// clock cap holds even while a read is outstanding. Displacement is
/// re-checked as each wait resolves.
pub async fn hold_for_inflight_compression(
    coordinator: &CompressionHoldCoordinator,
    reader: &dyn CompressionLockReader,
    budget_source: &dyn HoldBudgetSource,
    timers: &dyn HoldTimers,
    session_key: &str,
    displacement: &dyn HoldDisplacement,
) -> HoldDecision {
    let clocks = coordinator.clocks();
    let mut hold = CompressionHold::new(coordinator, session_key);
    let mut budget_pending = PendingBudget::Reading(budget_source.budget());
    let mut probe = PendingProbe::Idle;
    let mut action = hold.start();
    loop {
        match action {
            HoldAction::AwaitingRead => {
                if matches!(probe, PendingProbe::Idle) {
                    let started = clocks.monotonic();
                    probe = PendingProbe::Reading {
                        started,
                        future: reader.read(session_key),
                    };
                }
                let deadline = hold.deadline();
                tokio::select! {
                    (started, read) = next_probe_read(&mut probe) => {
                        let finished = clocks.monotonic();
                        action = hold.read_completed(
                            started,
                            finished,
                            &read,
                            displacement.is_current(),
                        );
                    }
                    budget = next_budget(&mut budget_pending) => {
                        action = hold.budget_arrived(budget, displacement.is_current());
                    }
                    () = timers.sleep_until(deadline.unwrap_or(Duration::ZERO)),
                        if deadline.is_some() =>
                    {
                        action =
                            hold.deadline_reached(clocks.monotonic(), displacement.is_current());
                    }
                }
            }
            HoldAction::Parking { until } => {
                let deadline = hold.deadline();
                tokio::select! {
                    () = timers.sleep_until(until) => {
                        action = hold.park_elapsed(clocks.monotonic(), displacement.is_current());
                    }
                    budget = next_budget(&mut budget_pending) => {
                        action = hold.budget_arrived(budget, displacement.is_current());
                    }
                    () = timers.sleep_until(deadline.unwrap_or(Duration::ZERO)),
                        if deadline.is_some() =>
                    {
                        action =
                            hold.deadline_reached(clocks.monotonic(), displacement.is_current());
                    }
                }
            }
            HoldAction::Done(decision) => return decision,
        }
    }
}

/// The busy-path decision probe: one lock reading bounded by
/// [`DECISION_PROBE_TIMEOUT`].
///
/// A timeout is reported as [`CompressionDecision::Unknown`]: treated as
/// active, but never a confirmed lock.
pub async fn compression_active_for_decision(
    reader: &dyn CompressionLockReader,
    timers: &dyn HoldTimers,
    clocks: &dyn HoldClocks,
    session_key: &str,
) -> CompressionDecision {
    let deadline = clocks.monotonic() + DECISION_PROBE_TIMEOUT;
    tokio::select! {
        read = reader.read(session_key) => {
            if read.is_active() {
                CompressionDecision::Active
            } else {
                CompressionDecision::Clear
            }
        }
        () = timers.sleep_until(deadline) => CompressionDecision::Unknown,
    }
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::unchecked_time_subtraction,
    clippy::needless_pass_by_value,
    clippy::match_same_arms
)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex as StdMutex, MutexGuard, PoisonError};

    use async_trait::async_trait;
    use hermes_core::{HermesResult, TokenUsage};
    use tokio::sync::{Notify, watch};

    use super::*;
    use crate::server::{GatewayAgent, TurnControls, TurnOutput, run_controlled_turn};

    /// One full turn-hold budget in the tests; eight poll intervals.
    const BUDGET: Duration = Duration::from_millis(2000);
    /// Nonzero virtual-clock base so pre-charged spans stay non-negative.
    const T0: Duration = Duration::from_secs(3600);

    fn held(holder: &str) -> CompressionLockRead {
        CompressionLockRead::Held {
            holder: holder.to_owned(),
        }
    }

    fn unknown() -> CompressionLockRead {
        CompressionLockRead::HeldByUnknownAttempt
    }

    fn lock_state(state: &StdMutex<ManualClockState>) -> MutexGuard<'_, ManualClockState> {
        state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    struct ManualClockState {
        monotonic: Duration,
        wall_step_back: Duration,
    }

    /// A hand-driven clock: monotonic time moves only when the test moves it.
    struct ManualClock {
        state: StdMutex<ManualClockState>,
    }

    impl ManualClock {
        fn new(start: Duration) -> Arc<Self> {
            Arc::new(Self {
                state: StdMutex::new(ManualClockState {
                    monotonic: start,
                    wall_step_back: Duration::ZERO,
                }),
            })
        }

        fn set_monotonic(&self, at: Duration) {
            lock_state(&self.state).monotonic = at;
        }

        fn step_wall_back(&self, step: Duration) {
            lock_state(&self.state).wall_step_back = step;
        }
    }

    impl HoldClocks for ManualClock {
        fn monotonic(&self) -> Duration {
            lock_state(&self.state).monotonic
        }

        fn wall(&self) -> OffsetDateTime {
            let state = lock_state(&self.state);
            let wall = state.monotonic.saturating_sub(state.wall_step_back);
            let nanos = i64::try_from(wall.as_nanos()).unwrap_or(i64::MAX);
            OffsetDateTime::UNIX_EPOCH + time::Duration::nanoseconds(nanos)
        }
    }

    /// Attest a holder for a lease that cannot lapse during a test.
    fn attest_forever(coordinator: &CompressionHoldCoordinator, holder: &str) {
        coordinator.attest_in_place_fenced(
            holder,
            LeaseBound {
                wall: OffsetDateTime::UNIX_EPOCH + time::Duration::days(36_500),
                monotonic: Duration::MAX,
            },
        );
    }

    fn coordinator_on(clock: &Arc<ManualClock>) -> CompressionHoldCoordinator {
        CompressionHoldCoordinator::new(Arc::clone(clock) as Arc<dyn HoldClocks>)
    }

    fn coordinator_on_timeline(timeline: &Arc<VirtualTimeline>) -> CompressionHoldCoordinator {
        CompressionHoldCoordinator::new(Arc::clone(timeline) as Arc<dyn HoldClocks>)
    }

    /// Drives one core hold the way the async driver would: reads complete
    /// instantly at the current virtual time, parks jump to their target
    /// bounded by the deadline, and the manual clock follows along.
    struct CoreHarness<'c> {
        hold: CompressionHold<'c>,
        clock: Arc<ManualClock>,
        now: Duration,
        reads: usize,
    }

    impl<'c> CoreHarness<'c> {
        /// Begin a hold on session `k` at the clock's current time, optionally
        /// with the budget already resolved.
        fn begin(
            coordinator: &'c CompressionHoldCoordinator,
            clock: Arc<ManualClock>,
            budget: Option<Duration>,
        ) -> Self {
            let mut hold = CompressionHold::new(coordinator, "k");
            hold.start();
            let mut harness = Self {
                hold,
                clock,
                now: coordinator.clocks().monotonic(),
                reads: 0,
            };
            if let Some(budget) = budget {
                harness.deliver_budget(budget);
            }
            harness
        }

        /// Deliver the settings budget; a park it interrupts re-reads at once.
        fn deliver_budget(&mut self, budget: Duration) {
            let action = self.hold.budget_arrived(budget, true);
            self.follow(action);
        }

        /// Deliver one completed read that saw `read` instantly at the
        /// current time, without following parks: the raw next action.
        fn observe_raw(&mut self, read: CompressionLockRead) -> HoldAction {
            let at = self.now;
            self.reads += 1;
            let action = self.hold.read_completed(at, at, &read, true);
            self.sync_clock();
            action
        }

        /// Deliver one completed read that saw `read` instantly at the
        /// current time.
        fn observe(&mut self, read: CompressionLockRead) -> HoldAction {
            let at = self.now;
            self.observe_span(read, at, at)
        }

        /// Deliver one completed read that spanned `[started, finished]`.
        fn observe_span(
            &mut self,
            read: CompressionLockRead,
            started: Duration,
            finished: Duration,
        ) -> HoldAction {
            self.reads += 1;
            let action = self.hold.read_completed(started, finished, &read, true);
            self.now = self.now.max(finished);
            self.sync_clock();
            self.follow(action)
        }

        /// The hold was displaced as its latest read resolved.
        fn displaced_at_read(&mut self) -> HoldAction {
            let at = self.now;
            self.reads += 1;
            let action = self.hold.read_completed(at, at, &held("attempt-a"), false);
            self.follow(action)
        }

        /// The hold was displaced as a park elapsed.
        fn displaced_at_park(&mut self) -> HoldAction {
            let action = self.hold.park_elapsed(self.now, false);
            self.follow(action)
        }

        /// Advance the clock through parks until the next read is wanted or
        /// the hold resolves; every park races the deadline like the driver's
        /// select arm.
        fn follow(&mut self, mut action: HoldAction) -> HoldAction {
            while let HoldAction::Parking { until } = action {
                let target = self
                    .hold
                    .deadline()
                    .map_or(until, |deadline| until.min(deadline));
                self.now = self.now.max(target);
                self.sync_clock();
                action = self.hold.park_elapsed(self.now, true);
            }
            action
        }

        /// Run to a decision where every read observes what `next` returns.
        fn run_to_decision(
            &mut self,
            mut next: impl FnMut(usize) -> CompressionLockRead,
        ) -> (HoldDecision, Duration) {
            loop {
                let read = next(self.reads);
                match self.observe(read) {
                    HoldAction::Done(decision) => return (decision, self.now),
                    HoldAction::AwaitingRead => {}
                    HoldAction::Parking { .. } => {}
                }
            }
        }

        fn sync_clock(&self) {
            self.clock.set_monotonic(self.now);
        }
    }

    /// One wait, from the clock's current time: the decision and the virtual
    /// instant the turn was admitted at.
    fn wait_once(
        coordinator: &CompressionHoldCoordinator,
        clock: &Arc<ManualClock>,
        budget: Duration,
        read: impl Fn(usize) -> CompressionLockRead,
    ) -> (HoldDecision, Duration) {
        let mut harness = CoreHarness::begin(coordinator, Arc::clone(clock), Some(budget));
        harness.run_to_decision(read)
    }

    fn charged(coordinator: &CompressionHoldCoordinator) -> Option<(String, Duration)> {
        coordinator
            .observed_wait("k")
            .map(|observed| (observed.holder, observed.seconds))
    }

    #[test]
    fn second_turn_does_not_wait_again_for_the_same_attempt() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        let (decision, admitted_at) =
            wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        // The second turn proceeds at once on the same attempt's credit.
        let (decision, admitted_at) =
            wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let entry = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(entry.holder, "attempt-a");
        assert_eq!(entry.seconds, BUDGET);
    }

    #[test]
    fn a_new_attempt_gets_a_full_budget() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        let (_, first) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-b"));
        assert_eq!(first, T0 + BUDGET);
        assert_eq!(second, first + BUDGET);
        assert_eq!(
            charged(&coordinator).map(|(holder, _)| holder),
            Some("attempt-b".to_owned())
        );
    }

    #[test]
    fn a_commit_inside_the_budget_charges_nothing() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        // The summary commits after two reads saw the lock held.
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let action = harness.observe(CompressionLockRead::Clear);
        assert_eq!(action, HoldAction::Done(HoldDecision::Admit));
        assert!(harness.now < T0 + BUDGET);
        assert_eq!(coordinator.observed_wait("k"), None);
        let (_, admitted_at) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(admitted_at, harness.now + BUDGET);
    }

    #[test]
    fn a_displaced_hold_charges_nothing() {
        for displaced_in in ["read", "park"] {
            let clock = ManualClock::new(T0);
            let coordinator = coordinator_on(&clock);
            attest_forever(&coordinator, "attempt-a");
            let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
            let _ = harness.observe(held("attempt-a"));
            let _ = harness.observe(held("attempt-a"));
            let action = if displaced_in == "read" {
                harness.displaced_at_read()
            } else {
                harness.displaced_at_park()
            };
            assert_eq!(action, HoldAction::Done(HoldDecision::Displaced));
            assert_eq!(coordinator.observed_wait("k"), None);
            let after = clock.monotonic();
            let (_, admitted_at) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
            assert_eq!(admitted_at, after + BUDGET);
        }
    }

    #[test]
    fn an_unknown_holder_keeps_the_full_per_turn_budget() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        let (_, first) = wait_once(&coordinator, &clock, BUDGET, |_| unknown());
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| unknown());
        assert_eq!(first, T0 + BUDGET);
        assert_eq!(second, first + BUDGET);
        assert_eq!(coordinator.observed_wait("k"), None);
    }

    #[test]
    fn a_holder_change_charges_only_the_new_holder() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        // A hands off to B while the third read is outstanding.
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let swapped_at = T0 + HOLD_POLL_INTERVAL * 2;
        let action = harness.observe_span(held("attempt-b"), T0, swapped_at);
        assert_eq!(action, HoldAction::AwaitingRead);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-b"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let entry = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(entry.holder, "attempt-b");
        // Only time B was actually seen holding is charged to B; the last
        // poll before expiry is its unproven tail.
        assert_eq!(entry.seconds, admitted_at - swapped_at - HOLD_POLL_INTERVAL);
        assert_eq!(entry.pending_tail(), HOLD_POLL_INTERVAL);
    }

    #[test]
    fn a_delayed_first_read_across_a_handoff_charges_the_new_holder_only() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        // A holds for a fifth of a budget, then B takes over before the
        // stalled first read returns.
        let stalled = BUDGET / 5;
        let handoff_at = T0 + stalled;
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        let action = harness.observe_span(held("attempt-b"), T0, T0 + stalled * 2);
        assert_eq!(action, HoldAction::AwaitingRead);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-b"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let entry = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(entry.holder, "attempt-b");
        // The stalled first read's latency is never charged to B.
        assert!(entry.seconds <= admitted_at - handoff_at);
        // At most the post-handoff time was observed behind B, so its next
        // turn still waits the rest.
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-b"));
        assert!(
            second - admitted_at >= BUDGET / 4,
            "second wait was too short"
        );
        let (_, third) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-b"));
        assert_eq!(third - second, Duration::ZERO);
    }

    #[test]
    fn partial_observation_accumulates_across_turns_within_the_per_turn_cap() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        // Turn 1's first read stalls inside the read; the stalled time is
        // never charged to the holder it finally returns.
        let stall = BUDGET * 3 / 10;
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        let action = harness.observe_span(held("attempt-a"), T0, T0 + stall);
        assert_eq!(action, HoldAction::AwaitingRead);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-a"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let first = coordinator.observed_wait("k").expect("charged entry");
        let tail = first.pending_tail();
        assert!(tail > Duration::ZERO);
        assert_eq!(first.seconds + tail, BUDGET - stall);
        // Turn 2's first read proves the tail; it waits exactly the rest.
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(second - (T0 + BUDGET), BUDGET - first.seconds - tail);
        assert_eq!(
            charged(&coordinator).map(|(_, seconds)| seconds),
            Some(BUDGET)
        );
    }

    #[test]
    fn the_budget_edit_applies_to_the_observed_total() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        let (_, base) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        // Raised: the attempt owes the extra observed time, not a new budget.
        let (_, raised) = wait_once(&coordinator, &clock, BUDGET * 2, |_| held("attempt-a"));
        assert_eq!(raised, base + BUDGET);
        // Lowered: already observed past it, proceed at once.
        let (_, lowered) = wait_once(&coordinator, &clock, BUDGET / 2, |_| held("attempt-a"));
        assert_eq!(lowered, raised);
    }

    #[test]
    fn an_unknown_last_read_commits_no_pending_tail() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let last_sighting = harness.now;
        let _ = harness.observe(held("attempt-a"));
        let (decision, admitted_at) = harness.run_to_decision(|read| {
            if read < 3 {
                held("attempt-a")
            } else {
                unknown()
            }
        });
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let first = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(first.holder, "attempt-a");
        // The unobserved tail after A's last sighting is not pending.
        assert_eq!(first.pending_tail(), Duration::ZERO);
        assert_eq!(first.seconds, last_sighting - T0);
        // Turn 2 sees A again at once: that read must not prove the unknown
        // tail of turn 1, so it waits exactly the unobserved rest.
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(second - (T0 + BUDGET), BUDGET - first.seconds);
        let (_, third) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(third - second, Duration::ZERO);
    }

    #[test]
    fn an_unknown_read_keeps_the_same_holders_spans_without_the_gap() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        // Reads 1-2 land before the first poll, read 3 ends A's first span,
        // read 4 cannot name the holder, and read 5 sees A again.
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let last_sighting = harness.now;
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(unknown());
        let resighting = harness.now;
        let _ = harness.observe(held("attempt-a"));
        let gap = resighting - last_sighting;
        assert!(gap > Duration::ZERO);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-a"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let first = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(first.holder, "attempt-a");
        // A's proven spans plus its tail, minus the unobserved gap.
        assert_eq!(first.seconds + first.pending_tail(), BUDGET - gap);
        // Turn 2 waits only the unobserved gap, not again for A.
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(second - (T0 + BUDGET), gap);
        let (_, third) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert_eq!(third - second, Duration::ZERO);
    }

    #[test]
    fn an_unknown_read_then_a_new_holder_charges_only_the_new_holder() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
        // A proves spans, an unknown read breaks the run twice, and B takes
        // over well before the budget expires.
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(unknown());
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(held("attempt-a"));
        let _ = harness.observe(unknown());
        let b_since = harness.now;
        let action = harness.observe(held("attempt-b"));
        assert_eq!(action, HoldAction::AwaitingRead);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-b"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        let first = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(first.holder, "attempt-b");
        assert_eq!(first.seconds + first.pending_tail(), admitted_at - b_since);
        // B owes its full budget minus its own observed time; none of A's
        // proven spans is credited to B.
        let (_, second) = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-b"));
        assert_eq!(second - admitted_at, b_since - T0);
    }

    #[test]
    fn spent_credit_admits_only_while_the_holder_remains_attested() {
        let credit = BUDGET * 3 / 4;
        for withdrawn in [false, true] {
            let clock = ManualClock::new(T0);
            let coordinator = coordinator_on(&clock);
            attest_forever(&coordinator, "attempt-a");
            coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - credit, T0);
            let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), Some(BUDGET));
            // Wait out the credit's shortfall while A still holds.
            let _ = harness.observe(held("attempt-a"));
            let _ = harness.observe(held("attempt-a"));
            let _ = harness.observe(held("attempt-a"));
            if withdrawn {
                // A's release withdraws before its attestation before the
                // probe's decision can release the turn.
                coordinator.withdraw("attempt-a");
            }
            let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-a"));
            assert_eq!(decision, HoldDecision::Admit);
            if withdrawn {
                // Released on A's stale credit would lose the turn; the hold
                // keeps waiting to the original deadline, and the rotating
                // successor is never charged.
                assert_eq!(admitted_at, T0 + BUDGET);
                assert_eq!(
                    charged(&coordinator),
                    Some(("attempt-a".to_owned(), credit))
                );
            } else {
                assert_eq!(admitted_at, T0 + BUDGET - credit);
            }
        }
    }

    #[test]
    fn a_stale_lease_expiry_never_admits_on_unreleased_credit() {
        // A stays attested (never released, refresher dead) while its row's
        // first TTL may lapse before the credit could release the turn.
        let credit = BUDGET * 9 / 10;
        for ttl in [BUDGET, BUDGET / 10] {
            let clock = ManualClock::new(T0);
            let coordinator = coordinator_on(&clock);
            let bound = coordinator.lease_bound(ttl).expect("lease bound");
            coordinator.attest_in_place_fenced("attempt-a", bound);
            coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - credit, T0);
            let (decision, admitted_at) =
                wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
            assert_eq!(decision, HoldDecision::Admit);
            if ttl >= BUDGET {
                // The live lease's credit releases the turn early.
                assert_eq!(admitted_at, T0 + BUDGET - credit);
            } else {
                // The lapsed attestation authorizes nothing even though A
                // never withdrew: the turn waits out its whole budget.
                assert_eq!(admitted_at, T0 + BUDGET);
                assert_eq!(
                    charged(&coordinator),
                    Some(("attempt-a".to_owned(), credit))
                );
            }
        }
    }

    #[test]
    fn settings_arriving_after_an_observation_require_a_fresh_read() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        // Turn 1 spends A's budget so the next hold starts with credit.
        coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - BUDGET * 2, T0);
        let _ = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        let spent_at = clock.monotonic();
        // The next hold's first read observes the stale holder while the
        // budget is still loading; A hands off to B before the fresh read.
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), None);
        let action = harness.observe_raw(held("attempt-a"));
        // The hold parks waiting for settings, and must not decide on A's
        // stale observation.
        assert_eq!(
            action,
            HoldAction::Parking {
                until: harness.now + HOLD_POLL_INTERVAL
            }
        );
        harness.deliver_budget(BUDGET);
        // The budget interrupted the park: a fresh read rechecks the holder
        // and sees B, whose credit is its own alone.
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-b"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, spent_at + BUDGET);
        let entry = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(entry.holder, "attempt-b");
    }

    #[test]
    fn an_outstanding_handoff_read_is_not_bypassed_by_a_stale_holder() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - BUDGET * 2, T0);
        let _ = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        let spent_at = clock.monotonic();
        // The budget resolves while the read that will see B is outstanding.
        let mut harness = CoreHarness::begin(&coordinator, Arc::clone(&clock), None);
        harness.deliver_budget(BUDGET);
        let action = harness.observe(held("attempt-b"));
        assert_eq!(action, HoldAction::AwaitingRead);
        let (decision, admitted_at) = harness.run_to_decision(|_| held("attempt-b"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, spent_at + BUDGET);
        // Control: with no handoff, the spent attempt releases the turn on
        // the fresh read, at once.
        let control_clock = ManualClock::new(T0);
        let control_coordinator = coordinator_on(&control_clock);
        attest_forever(&control_coordinator, "attempt-a");
        control_coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - BUDGET * 2, T0);
        let _ = wait_once(&control_coordinator, &control_clock, BUDGET, |_| {
            held("attempt-a")
        });
        let control_spent_at = control_clock.monotonic();
        let mut control =
            CoreHarness::begin(&control_coordinator, Arc::clone(&control_clock), None);
        control.deliver_budget(BUDGET);
        let (decision, admitted_at) = control.run_to_decision(|_| held("attempt-a"));
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, control_spent_at);
    }

    #[test]
    fn a_cleared_lock_drops_the_ledger_entry() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        let _ = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert!(coordinator.observed_wait("k").is_some());
        let (decision, admitted_at) =
            wait_once(&coordinator, &clock, BUDGET, |_| CompressionLockRead::Clear);
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(admitted_at, T0 + BUDGET);
        assert_eq!(coordinator.observed_wait("k"), None);
    }

    #[test]
    fn the_attestation_lapses_at_the_first_lease_bound() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        let ttl = BUDGET / 2;
        let bound = coordinator.lease_bound(ttl).expect("lease bound");
        coordinator.attest_in_place_fenced("attempt-a", bound);
        assert!(coordinator.is_in_place_fenced(Some("attempt-a")));
        clock.set_monotonic(T0 + ttl / 2);
        assert!(coordinator.is_in_place_fenced(Some("attempt-a")));
        // Refreshing the durable row never extends the attestation.
        clock.set_monotonic(T0 + ttl);
        assert!(!coordinator.is_in_place_fenced(Some("attempt-a")));
        // A withdrawn attestation stops authorizing at once.
        attest_forever(&coordinator, "attempt-b");
        coordinator.withdraw("attempt-b");
        assert!(!coordinator.is_in_place_fenced(Some("attempt-b")));
        // Empty and unnamed holders are never fenced.
        assert!(!coordinator.is_in_place_fenced(None));
        assert!(!coordinator.is_in_place_fenced(Some("")));
    }

    #[test]
    fn a_wall_clock_step_back_does_not_revive_a_lapsed_attestation() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        let bound = coordinator.lease_bound(BUDGET).expect("lease bound");
        coordinator.attest_in_place_fenced("attempt-a", bound);
        clock.set_monotonic(T0 + BUDGET);
        assert!(!coordinator.is_in_place_fenced(Some("attempt-a")));
        // Once the lease has elapsed a successor may already have reclaimed
        // the row; a backward wall-clock step must not bring the credit back.
        clock.step_wall_back(BUDGET);
        assert!(!coordinator.is_in_place_fenced(Some("attempt-a")));
    }

    #[test]
    fn note_turn_hold_observed_charges_only_confirmed_forward_spans() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        coordinator.note_turn_hold_observed("k", Some("attempt-a"), T0 - BUDGET / 4, T0);
        assert_eq!(
            charged(&coordinator),
            Some(("attempt-a".to_owned(), BUDGET / 4))
        );
        // An unconfirmed holder charges nothing.
        coordinator.note_turn_hold_observed("k", Some("attempt-rotating"), T0 - BUDGET, T0);
        assert_eq!(
            charged(&coordinator),
            Some(("attempt-a".to_owned(), BUDGET / 4))
        );
        // An empty key, an unnamed holder, and empty or reversed spans each
        // charge nothing.
        coordinator.note_turn_hold_observed("", Some("attempt-a"), T0 - BUDGET, T0);
        coordinator.note_turn_hold_observed("x", None, T0 - BUDGET, T0);
        coordinator.note_turn_hold_observed("x", Some("attempt-a"), T0, T0);
        coordinator.note_turn_hold_observed("x", Some("attempt-a"), T0, T0 - BUDGET);
        assert_eq!(coordinator.observed_wait("x"), None);
    }

    #[test]
    fn the_ledger_is_bounded_on_every_write_path() {
        let clock = ManualClock::new(T0);
        let coordinator = coordinator_on(&clock);
        attest_forever(&coordinator, "attempt-a");
        for index in 0..(SPENT_LEDGER_MAX + 5) {
            let holder = format!("h{index}");
            attest_forever(&coordinator, holder.as_str());
            coordinator.note_turn_hold_observed(
                &format!("s{index}"),
                Some(holder.as_str()),
                T0 - HOLD_POLL_INTERVAL,
                T0,
            );
        }
        assert!(coordinator.observed_wait("s0").is_none());
        assert!(
            coordinator
                .observed_wait(&format!("s{}", SPENT_LEDGER_MAX + 4))
                .is_some()
        );
        // A hold's own commit of a new session evicts the oldest entry.
        let _ = wait_once(&coordinator, &clock, BUDGET, |_| held("attempt-a"));
        assert!(coordinator.observed_wait("s5").is_none());
        assert!(coordinator.observed_wait("k").is_some());
    }

    // ── driver, on a virtual timeline ────────────────────────────────────

    /// Removes one wait's sleeper registration when the wait is cancelled.
    struct SleeperGuard {
        state: Arc<StdMutex<VirtualState>>,
        until: Duration,
        notify: Arc<Notify>,
    }

    impl Drop for SleeperGuard {
        fn drop(&mut self) {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.sleepers.retain(|(until, notify)| {
                *until != self.until || !Arc::ptr_eq(notify, &self.notify)
            });
        }
    }

    struct VirtualState {
        monotonic: Duration,
        sleepers: Vec<(Duration, Arc<Notify>)>,
    }

    /// A clock the test advances: every hold-driven wait time-travels the
    /// clock to its own target, so driver tests never sleep for real.
    struct VirtualTimeline {
        state: Arc<StdMutex<VirtualState>>,
    }

    impl VirtualTimeline {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                state: Arc::new(StdMutex::new(VirtualState {
                    monotonic: T0,
                    sleepers: Vec::new(),
                })),
            })
        }

        fn lock(&self) -> MutexGuard<'_, VirtualState> {
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }

        fn now(&self) -> Duration {
            self.lock().monotonic
        }

        fn advance(&self, step: Duration) {
            let mut ready = Vec::new();
            {
                let mut state = self.lock();
                state.monotonic = state.monotonic.saturating_add(step);
                let now = state.monotonic;
                state.sleepers.retain(|(until, notify)| {
                    if *until <= now {
                        ready.push(Arc::clone(notify));
                        false
                    } else {
                        true
                    }
                });
            }
            for notify in ready {
                notify.notify_waiters();
            }
        }

        /// Wait until the timeline reaches `until` without advancing it:
        /// only other waits' time travel moves the clock.
        async fn wait_until(&self, until: Duration) {
            loop {
                let notify = {
                    let mut state = self.lock();
                    if state.monotonic >= until {
                        return;
                    }
                    let notify = Arc::new(Notify::new());
                    state.sleepers.push((until, Arc::clone(&notify)));
                    notify
                };
                // A cancelled wait must unregister, or a dropped sleep would
                // keep skewing the auto-advancer's earliest target.
                let _registration = SleeperGuard {
                    state: Arc::clone(&self.state),
                    until,
                    notify: Arc::clone(&notify),
                };
                let mut notified = std::pin::pin!(notify.notified());
                notified.as_mut().enable();
                // Re-check after enabling: an advance in between must not be
                // lost to a wakeup that fired before the wait started.
                if self.now() >= until {
                    return;
                }
                notified.await;
            }
        }

        /// Advance the clock to the earliest registered sleeper, the way the
        /// upstream virtual loop fires timers once nothing else can run.
        fn advance_to_earliest(&self) {
            let target = {
                let state = self.lock();
                state.sleepers.iter().map(|(until, _)| *until).min()
            };
            if let Some(target) = target {
                let now = self.now();
                if target > now {
                    self.advance(target - now);
                }
            }
        }
    }

    impl HoldClocks for VirtualTimeline {
        fn monotonic(&self) -> Duration {
            self.now()
        }

        fn wall(&self) -> OffsetDateTime {
            let nanos = i64::try_from(self.now().as_nanos()).unwrap_or(i64::MAX);
            OffsetDateTime::UNIX_EPOCH + time::Duration::nanoseconds(nanos)
        }
    }

    #[async_trait]
    impl HoldTimers for VirtualTimeline {
        async fn sleep_until(&self, until: Duration) {
            self.wait_until(until).await;
        }
    }

    /// Spawn the auto-advancer that moves the clock while the driven hold is
    /// parked: a current-thread runtime only runs it once the hold's task
    /// blocks, so timers never fire while a read can still resolve.
    fn spawn_advancer(timeline: &Arc<VirtualTimeline>) -> tokio::task::JoinHandle<()> {
        let timeline = Arc::clone(timeline);
        tokio::spawn(async move {
            loop {
                tokio::task::yield_now().await;
                timeline.advance_to_earliest();
            }
        })
    }

    /// A scripted lock reader: each read stalls the timeline by its first
    /// element, then returns the second.
    struct ScriptedLockReader {
        timeline: Arc<VirtualTimeline>,
        script: StdMutex<VecDeque<(Duration, CompressionLockRead)>>,
    }

    impl ScriptedLockReader {
        fn new(
            timeline: Arc<VirtualTimeline>,
            script: Vec<(Duration, CompressionLockRead)>,
        ) -> Arc<Self> {
            Arc::new(Self {
                timeline,
                script: StdMutex::new(script.into()),
            })
        }
    }

    #[async_trait]
    impl CompressionLockReader for ScriptedLockReader {
        async fn read(&self, _session_key: &str) -> CompressionLockRead {
            let next = self
                .script
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front();
            match next {
                Some((stall, read)) => {
                    if !stall.is_zero() {
                        self.timeline.advance(stall);
                    }
                    read
                }
                None => CompressionLockRead::Clear,
            }
        }
    }

    /// A budget source that resolves once the timeline reaches `release_at`,
    /// without moving the clock itself.
    struct GatedBudget {
        timeline: Arc<VirtualTimeline>,
        release_at: Option<Duration>,
        budget: Duration,
    }

    #[async_trait]
    impl HoldBudgetSource for GatedBudget {
        async fn budget(&self) -> Duration {
            if let Some(release_at) = self.release_at {
                self.timeline.wait_until(release_at).await;
            }
            self.budget
        }
    }

    struct FlagDisplacement(StdMutex<bool>);

    impl FlagDisplacement {
        fn live() -> Arc<Self> {
            Arc::new(Self(StdMutex::new(true)))
        }

        fn displace(&self) {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) = false;
        }
    }

    impl HoldDisplacement for FlagDisplacement {
        fn is_current(&self) -> bool {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    fn gate_on(
        coordinator: &Arc<CompressionHoldCoordinator>,
        reader: Arc<dyn CompressionLockReader>,
        budget: Arc<dyn HoldBudgetSource>,
        timers: Arc<dyn HoldTimers>,
    ) -> CompressionHoldGate {
        CompressionHoldGate::with_parts(Arc::clone(coordinator), reader, budget, timers)
    }

    fn instant_budget(timeline: &Arc<VirtualTimeline>, budget: Duration) -> Arc<GatedBudget> {
        Arc::new(GatedBudget {
            timeline: Arc::clone(timeline),
            release_at: None,
            budget,
        })
    }

    #[tokio::test]
    async fn the_driver_admits_a_clear_lock_at_once() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        let reader = ScriptedLockReader::new(Arc::clone(&timeline), Vec::new());
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let decision = gate.hold("k", FlagDisplacement::live().as_ref()).await;
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(timeline.now(), T0);
    }

    #[tokio::test]
    async fn the_driver_waits_the_budget_then_charges_the_ledger() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        attest_forever(&coordinator, "attempt-a");
        let reader = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![(Duration::ZERO, held("attempt-a")); 64],
        );
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let displacement = FlagDisplacement::live();
        let decision = gate.hold("k", displacement.as_ref()).await;
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(timeline.now(), T0 + BUDGET);
        let entry = coordinator.observed_wait("k").expect("charged entry");
        assert_eq!(entry.holder, "attempt-a");

        // The second turn proceeds at once on the same attempt's credit.
        let reader = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![(Duration::ZERO, held("attempt-a")); 64],
        );
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let decision = gate.hold("k", displacement.as_ref()).await;
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(timeline.now(), T0 + BUDGET);
    }

    #[tokio::test]
    async fn the_driver_drops_a_displaced_turn() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        attest_forever(&coordinator, "attempt-a");
        let displacement = FlagDisplacement::live();
        // Displace the turn as the first read resolves.
        let reader: Arc<dyn CompressionLockReader> = Arc::new(DisplacingReader {
            inner: ScriptedLockReader::new(
                Arc::clone(&timeline),
                vec![(Duration::ZERO, held("attempt-a")); 64],
            ),
            displacement: Arc::clone(&displacement),
        });
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let decision = gate.hold("k", displacement.as_ref()).await;
        assert_eq!(decision, HoldDecision::Displaced);
        assert_eq!(coordinator.observed_wait("k"), None);
    }

    /// Wraps a scripted reader and flips the displacement flag while its
    /// reads resolve.
    struct DisplacingReader {
        inner: Arc<ScriptedLockReader>,
        displacement: Arc<FlagDisplacement>,
    }

    #[async_trait]
    impl CompressionLockReader for DisplacingReader {
        async fn read(&self, session_key: &str) -> CompressionLockRead {
            let read = self.inner.read(session_key).await;
            self.displacement.displace();
            read
        }
    }

    #[tokio::test]
    async fn the_driver_holds_a_read_failure_as_an_unknown_attempt() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        let reader =
            ScriptedLockReader::new(Arc::clone(&timeline), vec![(Duration::ZERO, unknown()); 64]);
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let decision = gate.hold("k", FlagDisplacement::live().as_ref()).await;
        assert_eq!(decision, HoldDecision::Admit);
        assert_eq!(timeline.now(), T0 + BUDGET);
        assert_eq!(coordinator.observed_wait("k"), None);
    }

    #[tokio::test]
    async fn the_driver_waits_for_a_clear_reading_not_a_guessed_deadline() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        attest_forever(&coordinator, "attempt-a");
        // The settings stay loading far past any single budget; the lock
        // clears at a known later instant.
        let clear_at = T0 + BUDGET * 2;
        let reader: Arc<dyn CompressionLockReader> = Arc::new(ClearAfterReader {
            timeline: Arc::clone(&timeline),
            clear_at,
        });
        let gate = gate_on(
            &coordinator,
            reader,
            Arc::new(GatedBudget {
                timeline: Arc::clone(&timeline),
                release_at: Some(T0 + BUDGET * 10),
                budget: BUDGET,
            }),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let decision = gate.hold("k", FlagDisplacement::live().as_ref()).await;
        assert_eq!(decision, HoldDecision::Admit);
        // The hold waited for the clear reading, never a guessed deadline.
        assert_eq!(timeline.now(), clear_at);
        assert_eq!(coordinator.observed_wait("k"), None);
    }

    /// Reads held until the timeline passes `clear_at`, then clear.
    struct ClearAfterReader {
        timeline: Arc<VirtualTimeline>,
        clear_at: Duration,
    }

    #[async_trait]
    impl CompressionLockReader for ClearAfterReader {
        async fn read(&self, _session_key: &str) -> CompressionLockRead {
            if self.timeline.now() >= self.clear_at {
                CompressionLockRead::Clear
            } else {
                held("attempt-a")
            }
        }
    }

    #[tokio::test]
    async fn the_decision_probe_times_out_into_unknown() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let reader: Arc<dyn CompressionLockReader> = Arc::new(NeverReader);
        let decision = compression_active_for_decision(
            reader.as_ref(),
            timeline.as_ref(),
            timeline.as_ref(),
            "k",
        )
        .await;
        assert_eq!(decision, CompressionDecision::Unknown);
    }

    /// A reader that never completes one reading.
    struct NeverReader;

    #[async_trait]
    impl CompressionLockReader for NeverReader {
        async fn read(&self, _session_key: &str) -> CompressionLockRead {
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn the_decision_probe_answers_clear_and_active() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let clear = ScriptedLockReader::new(Arc::clone(&timeline), Vec::new());
        let decision = compression_active_for_decision(
            clear.as_ref(),
            timeline.as_ref(),
            timeline.as_ref(),
            "k",
        )
        .await;
        assert_eq!(decision, CompressionDecision::Clear);

        let active = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![(Duration::ZERO, held("attempt-a"))],
        );
        let decision = compression_active_for_decision(
            active.as_ref(),
            timeline.as_ref(),
            timeline.as_ref(),
            "k",
        )
        .await;
        assert_eq!(decision, CompressionDecision::Active);
    }

    #[tokio::test]
    async fn detached_admission_confirms_the_holder_and_keeps_replacement_ownership() {
        let timeline = VirtualTimeline::new();
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        attest_forever(&coordinator, "attempt-a");
        attest_forever(&coordinator, "attempt-b");
        let reader = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![
                (Duration::ZERO, held("attempt-a")),
                (Duration::ZERO, held("attempt-b")),
                (Duration::ZERO, held("attempt-b")),
            ],
        );
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let route_a = DeferredRoute::new("", None, "");
        let route_b = DeferredRoute::new("other", None, "");
        assert!(
            gate.register_detached_hygiene("k", "missing", route_a.clone())
                .is_err()
        );
        let first = gate
            .register_detached_hygiene("k", "attempt-a", route_a.clone())
            .expect("first registration");
        let marker = gate
            .defer_in_place_turn("k", &route_a)
            .await
            .expect("live first holder");
        assert_eq!(marker.holder(), "attempt-a");
        assert!(marker.is_active());
        assert!(gate.defer_in_place_turn("k", &route_b).await.is_none());

        let second = gate
            .register_detached_hygiene("k", "attempt-b", route_a.clone())
            .expect("replacement registration");
        drop(first);
        let replacement = gate
            .defer_in_place_turn("k", &route_a)
            .await
            .expect("stale owner cannot remove replacement");
        assert_eq!(replacement.holder(), "attempt-b");
        assert!(replacement.is_active());
        drop(second);
        assert!(!replacement.is_active());
        assert!(gate.defer_in_place_turn("k", &route_a).await.is_none());
        assert_eq!(timeline.now(), T0);
    }

    #[tokio::test]
    async fn a_live_fenced_turn_skips_only_the_ordinary_hold() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        attest_forever(&coordinator, "attempt-a");
        // Dispatch probes the holder to publish its hygiene hook before it
        // defers, so the script needs a reading for each probe.
        let reader = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![(Duration::ZERO, held("attempt-a")); 4],
        );
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let gate = Arc::new(gate);
        let agent = Arc::new(CountingAgent {
            calls: StdMutex::new(0),
        });
        let _owner = gate
            .register_detached_hygiene(
                "wiring-deferred",
                "attempt-a",
                DeferredRoute::new("", None, agent.current_model()),
            )
            .expect("live registration");
        let controls = Arc::new(TurnControls::default().with_compression_hold(Arc::clone(&gate)));
        let output = run_controlled_turn(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            controls,
            SessionId("wiring-deferred".to_owned()),
            "hello".to_owned(),
            None,
        )
        .await
        .expect("fitting turn runs beside its fenced holder");
        assert_eq!(output.content, "done");
        assert_eq!(
            *agent.calls.lock().unwrap_or_else(PoisonError::into_inner),
            1
        );
        assert_eq!(timeline.now(), T0);
    }

    // ── turn admission wiring ─────────────────────────────────────────────

    struct CountingAgent {
        calls: StdMutex<u32>,
    }

    #[async_trait]
    impl GatewayAgent for CountingAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<crate::server::EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            *self.calls.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            Ok(TurnOutput {
                content: "done".to_owned(),
                usage: TokenUsage::default(),
                served_model: None,
            })
        }
    }

    #[tokio::test]
    async fn turn_admission_waits_behind_a_held_compression() {
        let timeline = VirtualTimeline::new();
        let _advancer = spawn_advancer(&timeline);
        let coordinator = Arc::new(coordinator_on_timeline(&timeline));
        // The holder is not attested in this process - like another process's
        // attempt - so its turns cannot run beside it through the registered
        // detached hygiene path and every fresh turn waits the full budget.
        let reader = ScriptedLockReader::new(
            Arc::clone(&timeline),
            vec![(Duration::ZERO, held("attempt-a")); 64],
        );
        let gate = gate_on(
            &coordinator,
            reader,
            instant_budget(&timeline, BUDGET),
            Arc::clone(&timeline) as Arc<dyn HoldTimers>,
        );
        let controls = Arc::new(TurnControls::default().with_compression_hold(Arc::new(gate)));
        let agent = Arc::new(CountingAgent {
            calls: StdMutex::new(0),
        });
        let session_id = SessionId("wiring-hold".to_owned());
        let output = run_controlled_turn(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Arc::clone(&controls),
            session_id,
            "hello".to_owned(),
            None,
        )
        .await
        .expect("turn completes after the hold");
        assert_eq!(output.content, "done");
        assert_eq!(
            *agent.calls.lock().unwrap_or_else(PoisonError::into_inner),
            1
        );
        // The hold waited the full virtual budget, with no real time spent.
        assert_eq!(timeline.now(), T0 + BUDGET);

        // A gate left unset changes nothing: the turn runs at once.
        let plain = Arc::new(TurnControls::default());
        let session_id = SessionId("wiring-plain".to_owned());
        let output = run_controlled_turn(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            plain,
            session_id,
            "hello".to_owned(),
            None,
        )
        .await
        .expect("plain turn completes");
        assert_eq!(output.content, "done");
        assert_eq!(timeline.now(), T0 + BUDGET);
        assert_eq!(
            *agent.calls.lock().unwrap_or_else(PoisonError::into_inner),
            2
        );
    }

    /// Current for its first `remaining` verdicts, displaced after.
    struct CurrentFor {
        remaining: StdMutex<u32>,
    }

    impl CurrentFor {
        fn new(remaining: u32) -> Self {
            Self {
                remaining: StdMutex::new(remaining),
            }
        }
    }

    impl HoldDisplacement for CurrentFor {
        fn is_current(&self) -> bool {
            let mut remaining = self
                .remaining
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if *remaining == 0 {
                return false;
            }
            *remaining -= 1;
            true
        }
    }

    #[tokio::test]
    async fn the_production_turn_registry_holds_behind_the_store_lease() {
        let store = Arc::new(StateStore::open_in_memory().expect("in-memory store"));
        let session_id = SessionId("production-hold".to_owned());
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session_id.clone(),
                title: "production hold".to_owned(),
                platform: "gateway".to_owned(),
                provider: "mock".to_owned(),
                model: "mock-model".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .expect("create session");
        assert!(TurnControls::default().compression_hold_gate().is_none());
        let controls = TurnControls::with_store_compression_hold(Arc::clone(&store));
        let gate = controls
            .compression_hold_gate()
            .expect("the production registry arms the hold");

        // The first reading and the budget arrival take at most two verdicts,
        // so a clear lease admits before the displacement ever lands, while a
        // held lease is still waiting when the third verdict displaces it.
        assert_eq!(
            gate.hold(session_id.as_str(), &CurrentFor::new(2)).await,
            HoldDecision::Admit
        );
        let holder = "production-attempt";
        assert!(
            store
                .try_acquire_compression_lock(&session_id, holder, 60)
                .expect("acquire lease")
        );
        assert_eq!(
            gate.hold(session_id.as_str(), &CurrentFor::new(2)).await,
            HoldDecision::Displaced
        );
        assert!(
            store
                .release_compression_lock(&session_id, holder)
                .expect("release lease")
        );
        assert_eq!(
            gate.hold(session_id.as_str(), &CurrentFor::new(2)).await,
            HoldDecision::Admit
        );
    }

    /// The store-backed reader offloads its synchronous lookup, so a hold's
    /// deadline arms preempt even while the store's connection mutex is held
    /// by a stalled writer.
    #[tokio::test]
    async fn the_store_lock_reader_preempts_while_the_store_mutex_is_contended() {
        let store = Arc::new(StateStore::open_in_memory().expect("in-memory store"));
        let (locked_tx, locked_rx) = tokio::sync::oneshot::channel::<()>();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let holder_store = Arc::clone(&store);
        let holder = tokio::task::spawn_blocking(move || {
            holder_store.with_connection_lock_for_test(|| {
                let _signalled = locked_tx.send(());
                let _waited = release_rx.blocking_recv();
            });
        });
        // Resolved only after the blocking thread holds the connection mutex.
        locked_rx.await.expect("mutex held signal");

        let reader = StateStoreLockReader::new(Arc::clone(&store));
        tokio::select! {
            read = reader.read("contended") => {
                panic!("the read must not complete while the store mutex is held: {read:?}");
            }
            () = tokio::time::sleep(Duration::from_millis(200)) => {}
        }
        // Releasing the mutex lets the detached lookup finish.
        let _released = release_tx.send(());
        holder.await.expect("holder task finishes");
    }
}
