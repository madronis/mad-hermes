//! Ownership routing for session completion notifications.
//!
//! A process-wide completion queue is shared by independent session pollers.
//! Each poller judges queued events in place: events owned by another live
//! session, and already-reported events waiting for their own busy session,
//! stay ordered in the queue. Positive ownership checks prevent a poller from
//! adopting an orphan. Events whose owner is not live move to a bounded park
//! and can later be claimed through the same lineage resolver used for queued
//! events. A tab that is no longer live hands what it dequeued back to the
//! shared queue as long as some live session owns it.
//!
//! Lineage reads are scoped to one pass. Judging passes reuse one lazy store
//! handle per profile and cache both successful and failed lookups briefly.
//! Routing already-dequeued events keeps only successful lookups, closes each
//! store immediately, and retries a failed lookup at the next ownership gate.
//! No store handle survives a routing pass, so turn dispatch cannot hold one.
//!
//! A store that cannot answer leaves a key's lineage unknown, which is never
//! read as a confirmed absence of a continuation: answering with the raw key
//! would hand the results of a live continuation tab to a stale parent tab.
//! While a store cannot answer, the tabs' in-process rotation records decide
//! ownership first, then the raw key when no other live tab rotated away from
//! it. On a readable store, a tab never owns the raw key of a continuation
//! that another live tab holds.
//!
//! The gateway wires this router to real SQLite state stores through
//! [`GatewayNotificationService`]: live WS tabs, closings and compression
//! continuations reach the shared router through it, and each of its
//! poll-and-route passes resolves the queued and parked keys against the
//! profile stores before it takes the router lock, so no blocking store read
//! runs while that lock is held.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Source of notification identities that increase for the life of the
/// process, so an identity is never handed out twice.
static NEXT_EVENT_ID: AtomicU64 = AtomicU64::new(1);

/// Source of per-dequeue hold tokens that increase for the life of the
/// process, so a queue hold is only ever released by the exact dequeue that
/// took it.
static NEXT_HOLD_TOKEN: AtomicU64 = AtomicU64::new(1);

/// Delay between checks of an already-reported event owned by a busy session.
pub const BUSY_RECHECK: Duration = Duration::from_millis(250);

/// Normal cadence for a poller with nothing ready to route.
pub const POLL_INTERVAL: Duration = Duration::from_millis(500);

/// Lifetime of a remembered foreign or waiting verdict.
pub const RECHECK: Duration = Duration::from_secs(5);

/// Lifetime of a verdict based on an unavailable or unreadable store.
pub const RETRY: Duration = Duration::from_millis(500);

/// Retention window for a parked notification.
pub const RETENTION: Duration = Duration::from_secs(600);

/// Maximum number of events retained in the shared queue.
pub const MAX_QUEUED_EVENTS: usize = 256;

/// Maximum number of verdicts remembered by one verdict cache, and of status
/// rows remembered by one poller.
pub const MAX_VERDICT_CACHE_ENTRIES: usize = 512;

/// Maximum number of parked notifications for one park bucket.
pub const MAX_PARKED_PER_KEY: usize = 4;

/// Maximum total number of parked notifications.
pub const MAX_PARKED_EVENTS: usize = 16;

/// Maximum number of continuation edges read for one lineage resolution.
pub const MAX_LINEAGE_DEPTH: usize = 64;

/// Maximum number of superseded keys one live tab remembers.
///
/// The record is first-in first-out, so a tab that compresses any number of
/// times keeps only its most recent [`MAX_ROTATED_KEYS`] superseded keys.
pub const MAX_ROTATED_KEYS: usize = 64;

/// Profile name identifying the gateway's shared state store in a
/// [`GatewayNotificationService`] profile map.
///
/// It matches the default profile home that store persists, and every live
/// session the gateway opens judges lineage through it.
pub const GATEWAY_STORE_PROFILE: &str = hermes_core::DEFAULT_PROFILE;

/// The kind of work whose notification is being routed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum NotificationKind {
    /// A terminal background-process result.
    #[default]
    Completion,
    /// A result produced by an asynchronous delegation.
    AsyncDelegation,
    /// A liveness tick from a running process.
    Heartbeat,
    /// One match from a process watch pattern.
    WatchMatch,
    /// Notice that process watching was disabled.
    WatchDisabled,
    /// Notice that watch output overflowed its configured bound.
    WatchOverflow,
    /// Another notification kind carried through the same ownership gate.
    Other,
}

/// One notification and its routing identity.
///
/// Cloning this value preserves its logical object identity, just as moving a
/// Python event dictionary between a snapshot, queue and verdict cache does.
/// A cloned event therefore cannot acquire a second, conflicting verdict. The
/// identity comes from a process-wide counter, so it is also never reused by a
/// later event.
///
/// The private hold token is the one exception: cloning resets it, because it
/// names the single dequeue whose queue hold is still counting the event, and
/// only the exact event object that left the queue can release that hold.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug)]
pub struct NotificationEvent {
    id: u64,
    /// The notification category.
    pub kind: NotificationKind,
    /// Raw session key captured when the work started.
    pub session_key: String,
    /// Exact live UI tab that originated an asynchronous delegation.
    pub origin_ui_session_id: Option<String>,
    /// Raw spawning task identity used by process ownership tracking.
    pub owner_task_id: Option<String>,
    /// Profile home that started the process this event reports.
    ///
    /// `None` is the backwards-compatible legacy shape: an event that did not
    /// record a profile remains eligible for any live tab on its key. A present
    /// value is checked against the tab's profile before the raw key can grant
    /// ownership, so two profiles that name the same session cannot steal each
    /// other's notifications.
    pub owner_home: Option<String>,
    /// Background-process session identity, distinct from the chat key.
    pub process_session_id: Option<String>,
    /// Opaque event body supplied to the eventual turn dispatcher.
    pub payload: String,
    /// Whether this delegation result was restored after its owner died.
    pub restored: bool,
    /// Whether this delegation result was replayed during process startup.
    pub startup_replay: bool,
    /// Whether a running turn already consumed this process completion.
    pub consumed: bool,
    /// Exact dequeue hold this event still carries, if it left the queue.
    hold_token: Option<u64>,
}

impl Clone for NotificationEvent {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            kind: self.kind.clone(),
            session_key: self.session_key.clone(),
            origin_ui_session_id: self.origin_ui_session_id.clone(),
            owner_task_id: self.owner_task_id.clone(),
            owner_home: self.owner_home.clone(),
            process_session_id: self.process_session_id.clone(),
            payload: self.payload.clone(),
            restored: self.restored,
            startup_replay: self.startup_replay,
            consumed: self.consumed,
            hold_token: None,
        }
    }
}

impl NotificationEvent {
    /// Construct an unrouted notification with no optional routing metadata.
    pub fn new(kind: NotificationKind, session_key: impl Into<String>) -> Self {
        Self {
            id: NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed),
            kind,
            session_key: session_key.into(),
            origin_ui_session_id: None,
            owner_task_id: None,
            owner_home: None,
            process_session_id: None,
            payload: String::new(),
            restored: false,
            startup_replay: false,
            consumed: false,
            hold_token: None,
        }
    }

    fn is_progress(&self) -> bool {
        matches!(
            self.kind,
            NotificationKind::Heartbeat
                | NotificationKind::WatchMatch
                | NotificationKind::WatchDisabled
                | NotificationKind::WatchOverflow
        )
    }

    fn requires_owner(&self) -> bool {
        self.kind == NotificationKind::AsyncDelegation
            || self
                .origin_ui_session_id
                .as_deref()
                .is_some_and(|origin| !origin.is_empty())
            || self.owner_home.is_some()
            || !self.session_key.is_empty()
    }

    /// Named spawning owner that a hold or an in-flight count belongs to.
    fn owner(&self) -> Option<&str> {
        self.owner_task_id
            .as_deref()
            .filter(|owner| !owner.is_empty())
    }

    fn is_parkable(&self) -> bool {
        !(self.kind == NotificationKind::AsyncDelegation && self.restored)
    }

    /// Whether a busy session must still route this event: its status row is
    /// not out yet, or the running turn already read the result.
    fn needs_routing_while_busy(&self, waiting: bool, status_emitted: bool) -> bool {
        !waiting
            && (!status_emitted || (self.kind == NotificationKind::Completion && self.consumed))
    }
}

impl PartialEq for NotificationEvent {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.session_key == other.session_key
            && self.origin_ui_session_id == other.origin_ui_session_id
            && self.owner_task_id == other.owner_task_id
            && self.owner_home == other.owner_home
            && self.process_session_id == other.process_session_id
            && self.payload == other.payload
            && self.restored == other.restored
            && self.startup_replay == other.startup_replay
            && self.consumed == other.consumed
    }
}

impl Eq for NotificationEvent {}

/// A live tab's current ownership and admission state.
///
/// A tab that compresses remembers the keys it left behind, bounded by
/// [`MAX_ROTATED_KEYS`], so routing can attribute results still keyed on them
/// while the profile store cannot answer.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveSession {
    id: String,
    profile: String,
    session_key: String,
    lookup_key: Option<String>,
    rotated_from: VecDeque<String>,
    running: bool,
    turn_cancel_requested: bool,
    live_transport: bool,
    /// Whether a notification turn is currently admitted for this tab.
    ///
    /// The admission belongs to the turn claim that took it, so a settlement
    /// releases it exactly once and a stale notification from an earlier
    /// generation can never slip past the settlement guard.
    notification_admitted: bool,
}

impl LiveSession {
    /// Construct a live, idle session without a distinct lookup key.
    pub fn new(
        id: impl Into<String>,
        profile: impl Into<String>,
        session_key: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            profile: profile.into(),
            session_key: session_key.into(),
            lookup_key: None,
            rotated_from: VecDeque::new(),
            running: false,
            turn_cancel_requested: false,
            live_transport: false,
            notification_admitted: false,
        }
    }

    /// Set the secondary current key used by the agent runtime.
    pub fn with_lookup_key(mut self, lookup_key: impl Into<String>) -> Self {
        self.lookup_key = Some(lookup_key.into());
        self
    }

    /// Set whether a turn currently owns this session.
    pub fn with_running(mut self, running: bool) -> Self {
        self.running = running;
        self
    }

    /// Set whether a user stop prevents automatic notification turns.
    pub fn with_turn_cancel_requested(mut self, cancelled: bool) -> Self {
        self.turn_cancel_requested = cancelled;
        self
    }

    /// Set whether this tab has a live notification consumer transport.
    pub fn with_live_transport(mut self, live: bool) -> Self {
        self.live_transport = live;
        self
    }

    /// Set whether a notification turn is currently admitted for this tab.
    pub fn with_notification_admitted(mut self, admitted: bool) -> Self {
        self.notification_admitted = admitted;
        self
    }

    /// Admit one notification turn for this tab, returning whether it was
    /// admitted.
    ///
    /// Idempotent: a tab that already holds a notification admission refuses a
    /// second one, so a delayed notification from an earlier generation can
    /// never stack a second turn on the first.
    pub fn admit_notification_turn(&mut self) -> bool {
        if self.notification_admitted {
            return false;
        }
        self.notification_admitted = true;
        true
    }

    /// Release the notification turn admission, returning whether one was held.
    pub fn release_notification_turn(&mut self) -> bool {
        std::mem::replace(&mut self.notification_admitted, false)
    }

    /// Whether a notification turn is currently admitted for this tab.
    pub fn notification_turn_admitted(&self) -> bool {
        self.notification_admitted
    }

    /// Seed the superseded keys this tab compressed away from, oldest first.
    ///
    /// Empty, repeated and current keys are ignored, and only the most recent
    /// [`MAX_ROTATED_KEYS`] are kept.
    pub fn with_rotated_from<I, K>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = K>,
        K: Into<String>,
    {
        self.rotated_from.clear();
        for key in keys {
            self.remember_rotated_key(key.into());
        }
        self
    }

    /// Anchor this tab on its compression continuation `new_key`.
    ///
    /// The key the tab leaves behind joins its rotation record, so results
    /// still keyed on it stay with this tab even while the profile store
    /// cannot answer. A tab only ever compressed away from a key it no longer
    /// holds, so adopting a key removes it from that record. An empty key and
    /// the current key change nothing. Returns whether the tab's key changed.
    pub fn adopt_continuation_key(&mut self, new_key: impl Into<String>) -> bool {
        let new_key = new_key.into();
        if new_key.is_empty() || new_key == self.session_key {
            return false;
        }
        self.rotated_from.retain(|known| known != &new_key);
        let previous = std::mem::replace(&mut self.session_key, new_key);
        self.remember_rotated_key(previous);
        true
    }

    /// Whether this tab compressed away from `key` in this process.
    pub fn rotated_away_from(&self, key: &str) -> bool {
        self.rotated_from.iter().any(|known| known.as_str() == key)
    }

    /// Unique UI tab identity.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Profile whose store contains this session's compression lineage.
    ///
    /// It is also the store identity: every other tab on the same profile
    /// reads the same store.
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Current primary session key.
    pub fn session_key(&self) -> &str {
        &self.session_key
    }

    /// Current secondary lookup key, falling back to the session key.
    pub fn lookup_key(&self) -> &str {
        self.lookup_key.as_deref().unwrap_or(&self.session_key)
    }

    /// Whether an automatic notification turn cannot currently start.
    ///
    /// A tab that already holds a notification admission is busy too: the
    /// admitted turn owns the tab until its settlement releases the admission,
    /// so a stale notification from an earlier generation cannot stack a
    /// second turn on it.
    pub fn is_busy(&self) -> bool {
        self.running || self.turn_cancel_requested || self.notification_admitted
    }

    /// Whether a durable replay has a real consumer that can display its turn.
    pub fn has_live_transport(&self) -> bool {
        self.live_transport
    }

    fn matches_key(&self, key: &str) -> bool {
        self.session_key == key || self.lookup_key() == key
    }

    fn remember_rotated_key(&mut self, key: String) {
        if key.is_empty() || key == self.session_key || self.rotated_away_from(key.as_str()) {
            return;
        }
        self.rotated_from.push_back(key);
        while self.rotated_from.len() > MAX_ROTATED_KEYS {
            self.rotated_from.pop_front();
        }
    }

    fn current_keys(&self) -> BTreeSet<String> {
        std::iter::once(self.session_key.clone())
            .chain(self.lookup_key.clone())
            .collect()
    }
}

/// Error returned by a lineage provider or one of its store handles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineageStoreError {
    message: String,
}

impl LineageStoreError {
    /// Construct an error with a non-secret diagnostic message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for LineageStoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl Error for LineageStoreError {}

/// A profile store's bounded view of compression continuations.
///
/// `continuation_key` returns the next continuation for a key, or `None` at a
/// terminal or unknown key. An implementation may return an already-resolved
/// tip; the walker then performs one successful read. Returning direct edges
/// lets the shared walker enforce both cycle and depth limits.
///
/// A terminal or unknown key must answer `Ok(None)`, or `Ok(Some(""))`, which
/// also ends the walk with the queried key as its confirmed tip. It must never
/// answer `Ok(Some(key))` with the key it was asked about: the walker reports
/// such a self-edge as a cycle, an error that is never read as a confirmed
/// absence of continuation.
///
/// A store that cannot read must answer `Err`. A failed read reported as
/// `None` would pass for a confirmed absence of continuation and let a stale
/// parent tab take results meant for its live continuation.
pub trait LineageStore {
    /// Read one continuation edge without retaining the caller's key.
    fn continuation_key(&mut self, key: &str) -> Result<Option<String>, LineageStoreError>;
}

/// Lazy opener for the store belonging to a live session's profile.
pub trait LineageStoreProvider: Send + Sync {
    /// Open the profile store, returning `None` when it is unavailable.
    fn open(
        &self,
        session: &LiveSession,
    ) -> Result<Option<Box<dyn LineageStore>>, LineageStoreError>;
}

/// Resolve a session key to its continuation tip with cycle and depth guards.
///
/// Empty continuation values terminate the walk. Cycles and chains needing
/// more than [`MAX_LINEAGE_DEPTH`] reads are errors rather than ownership
/// evidence, as is any store that cannot answer: a failed read is never a
/// confirmed absence of continuation. The caller decides the short retry policy
/// for those failures.
pub fn resolve_resume_target(
    store: &mut dyn LineageStore,
    key: &str,
) -> Result<String, LineageStoreError> {
    let mut current = key.to_owned();
    let mut seen = BTreeSet::from([current.clone()]);
    for _ in 0..MAX_LINEAGE_DEPTH {
        let Some(next) = store.continuation_key(&current)? else {
            return Ok(current);
        };
        if next.is_empty() {
            return Ok(current);
        }
        if !seen.insert(next.clone()) {
            return Err(LineageStoreError::new(
                "session lineage contains a continuation cycle",
            ));
        }
        current = next;
    }
    Err(LineageStoreError::new(
        "session lineage exceeds the continuation depth limit",
    ))
}

/// A [`LineageStore`] backed by one profile's real SQLite state store.
///
/// One edge read walks that store's forward continuation chain from the
/// queried key to its terminal tip, so the shared walker confirms the answer
/// with one further read of the tip. A store that cannot answer fails closed:
/// its error is never read as a confirmed absence of continuation.
pub struct StateStoreLineageStore {
    store: Arc<hermes_storage::StateStore>,
}

impl StateStoreLineageStore {
    /// Wrap one open profile store.
    pub fn new(store: Arc<hermes_storage::StateStore>) -> Self {
        Self { store }
    }
}

impl LineageStore for StateStoreLineageStore {
    fn continuation_key(&mut self, key: &str) -> Result<Option<String>, LineageStoreError> {
        let tip = self.store.session_continuation_tip(key).map_err(|_| {
            LineageStoreError::new("state store could not read the session continuation tip")
        })?;
        if let Some(tip) = tip.filter(|tip| tip != key) {
            Ok(Some(tip))
        } else {
            Ok(None)
        }
    }
}

/// A [`LineageStoreProvider`] over a map of real per-profile state stores.
///
/// The map is the store identity a live session's profile selects. A session
/// whose profile has no registered store answers `Err` fail-closed, which the
/// router reads as an unknown lineage, never as a confirmed absence of
/// continuation.
#[derive(Default)]
pub struct StateStoreLineageProvider {
    stores: BTreeMap<String, Arc<hermes_storage::StateStore>>,
}

impl StateStoreLineageProvider {
    /// Construct the provider for a map of profile stores.
    pub fn new(stores: BTreeMap<String, Arc<hermes_storage::StateStore>>) -> Self {
        Self { stores }
    }

    /// Register the store that owns `profile`'s compression lineage.
    pub fn register(&mut self, profile: impl Into<String>, store: Arc<hermes_storage::StateStore>) {
        self.stores.insert(profile.into(), store);
    }
}

impl LineageStoreProvider for StateStoreLineageProvider {
    fn open(
        &self,
        session: &LiveSession,
    ) -> Result<Option<Box<dyn LineageStore>>, LineageStoreError> {
        let Some(store) = self.stores.get(session.profile()) else {
            return Err(LineageStoreError::new(
                "profile state store is not registered",
            ));
        };
        Ok(Some(Box::new(StateStoreLineageStore::new(Arc::clone(
            store,
        )))))
    }
}

/// Monotonic time source used by queue verdicts and parked retention.
pub trait NotificationClock: Send + Sync {
    /// Duration since this clock's arbitrary, immutable epoch.
    fn monotonic(&self) -> Duration;
}

/// Production monotonic clock whose epoch is process start.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemNotificationClock;

impl SystemNotificationClock {
    fn process_monotonic() -> Duration {
        static PROCESS_START: OnceLock<Instant> = OnceLock::new();
        PROCESS_START.get_or_init(Instant::now).elapsed()
    }
}

impl NotificationClock for SystemNotificationClock {
    fn monotonic(&self) -> Duration {
        Self::process_monotonic()
    }
}

/// Failure to admit a notification to the bounded shared queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueError {
    /// The queue already contains [`MAX_QUEUED_EVENTS`] events.
    Full {
        /// Configured hard queue capacity.
        limit: usize,
    },
}

impl fmt::Display for QueueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full { limit } => {
                write!(formatter, "notification queue is full at {limit} events")
            }
        }
    }
}

impl Error for QueueError {}

/// Per-poller remembered ownership and busy-waiting verdicts.
///
/// The status rows a live tab emitted belong to that tab alone: a second tab
/// that takes over its key emits its own rows for what it finds queued.
#[derive(Debug)]
pub struct NotificationPoller {
    session_id: String,
    foreign: PassedVerdicts,
    waiting: PassedVerdicts,
    emitted: EmittedStatus,
}

impl NotificationPoller {
    /// Create independent verdict caches for one live session poller.
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            foreign: PassedVerdicts::default(),
            waiting: PassedVerdicts::default(),
            emitted: EmittedStatus::default(),
        }
    }

    /// Live session identity judged by this poller.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Whether this poller already emitted the status row of `event`.
    pub fn status_emitted(&self, event: &NotificationEvent) -> bool {
        self.emitted.contains(event.id)
    }

    /// Number of verdicts currently retained by both verdict caches.
    pub fn cached_verdicts(&self) -> usize {
        self.foreign.len().saturating_add(self.waiting.len())
    }
}

/// The status rows one poller emitted, and the order it emitted them in.
///
/// The record is first-in first-out and bounded by
/// [`MAX_VERDICT_CACHE_ENTRIES`], so a tab that emitted more rows forgot its
/// oldest ones and may draw one of them again.
#[derive(Debug, Default)]
struct EmittedStatus {
    ids: BTreeSet<u64>,
    order: VecDeque<u64>,
}

impl EmittedStatus {
    fn contains(&self, id: u64) -> bool {
        self.ids.contains(&id)
    }

    fn insert(&mut self, id: u64) {
        if !self.ids.insert(id) {
            return;
        }
        self.order.push_back(id);
        while self.order.len() > MAX_VERDICT_CACHE_ENTRIES {
            if let Some(forgotten) = self.order.pop_front() {
                self.ids.remove(&forgotten);
            }
        }
    }
}

/// Result of one in-place park and queue judging pass.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PollOutcome {
    /// Owned events dequeued for routing, parked claims first, then queue order.
    pub ready: Vec<NotificationEvent>,
    /// Parked events whose retention window elapsed before this pass.
    pub expired_parked: Vec<NotificationEvent>,
    /// Delay before the next pass when no external queue wake arrives.
    pub next_poll_delay: Duration,
}

/// Disposition of one already-dequeued ready snapshot after routing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RoutingOutcome {
    /// Owned events admitted for turn dispatch after every store handle closed.
    pub routed: Vec<NotificationEvent>,
    /// Foreign, busy or ownerless events returned to the shared queue in order.
    pub requeued: Vec<NotificationEvent>,
    /// Addressed events newly admitted to the bounded park.
    pub parked: Vec<NotificationEvent>,
    /// Addressed events the park refused, consumed results, or queue overflow drops.
    pub dropped: Vec<NotificationEvent>,
    /// Oldest progress notices displaced by newly parked result notifications.
    pub displaced: Vec<NotificationEvent>,
    /// Parked events that expired while admitting this ready snapshot.
    pub expired_parked: Vec<NotificationEvent>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OwnershipScope {
    epoch: u64,
    caller_keys: BTreeSet<String>,
}

/// Verdicts one poller passed over, each remembered until its deadline.
///
/// An identity is never reused, so a verdict cannot outlive its event and
/// attach to a later one.
#[derive(Debug, Default)]
struct PassedVerdicts {
    scope: Option<OwnershipScope>,
    verdicts: BTreeMap<u64, Duration>,
}

impl PassedVerdicts {
    fn refresh(&mut self, scope: &OwnershipScope) {
        if self.scope.as_ref() != Some(scope) {
            self.scope = Some(scope.clone());
            self.verdicts.clear();
        }
    }

    fn prune(&mut self, now: Duration) {
        self.verdicts.retain(|_, deadline| *deadline > now);
    }

    fn add(&mut self, id: u64, now: Duration, retry: bool) -> bool {
        self.prune(now);
        if !self.verdicts.contains_key(&id) && self.len() >= MAX_VERDICT_CACHE_ENTRIES {
            return false;
        }
        let lifetime = if retry { RETRY } else { RECHECK };
        self.verdicts.insert(id, now.saturating_add(lifetime));
        true
    }

    fn contains(&self, id: u64, now: Duration) -> bool {
        self.verdicts
            .get(&id)
            .is_some_and(|deadline| *deadline > now)
    }

    fn has_unexpired(&self, now: Duration) -> bool {
        self.verdicts.values().any(|deadline| *deadline > now)
    }

    fn len(&self) -> usize {
        self.verdicts.len()
    }
}

/// Outcome of one lineage lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LineageResolution {
    /// The continuation tip confirmed by a successful read.
    ///
    /// A tip equal to the looked-up key is a confirmed absence of continuation.
    Tip(String),
    /// The store could not answer. Unknown is never read as "no continuation".
    Unreadable,
}

/// Lineage lookups for one judging or routing pass.
///
/// One lazy store per profile and one lookup per profile and key serve however
/// many queued or parked events share them. `failed` turns true once a lookup
/// this pass used could not read its store, so the caller does not
/// remember a verdict that rests on it. A judging pass keeps its handles and
/// caches unreadable lookups too; a routing pass holds none and never caches an
/// unreadable lookup, because its events are already off the queue and one
/// unreadable store must not leave every one of them unowned.
struct LineagePass<'a> {
    provider: &'a dyn LineageStoreProvider,
    stores: BTreeMap<String, Option<Box<dyn LineageStore>>>,
    tips: BTreeMap<(String, String), LineageResolution>,
    retain_handles: bool,
    failed: bool,
}

impl<'a> LineagePass<'a> {
    fn judging(provider: &'a dyn LineageStoreProvider) -> Self {
        Self {
            provider,
            stores: BTreeMap::new(),
            tips: BTreeMap::new(),
            retain_handles: true,
            failed: false,
        }
    }

    fn routing(provider: &'a dyn LineageStoreProvider) -> Self {
        Self {
            retain_handles: false,
            ..Self::judging(provider)
        }
    }

    fn resolve(&mut self, session: &LiveSession, key: &str) -> LineageResolution {
        let cache_key = (session.profile.clone(), key.to_owned());
        if let Some(cached) = self.tips.get(&cache_key).cloned() {
            self.failed |= matches!(cached, LineageResolution::Unreadable);
            return cached;
        }

        let resolved = if self.retain_handles {
            self.resolve_with_retained_handle(session, key)
        } else {
            self.resolve_with_temporary_handle(session, key)
        };
        let resolved = match resolved {
            Ok(tip) => LineageResolution::Tip(tip),
            Err(_) => LineageResolution::Unreadable,
        };
        if self.retain_handles || matches!(resolved, LineageResolution::Tip(_)) {
            self.tips.insert(cache_key, resolved.clone());
        }
        self.failed |= matches!(resolved, LineageResolution::Unreadable);
        resolved
    }

    fn resolve_with_retained_handle(
        &mut self,
        session: &LiveSession,
        key: &str,
    ) -> Result<String, LineageStoreError> {
        if !self.stores.contains_key(&session.profile) {
            let opened = match self.provider.open(session) {
                Ok(opened) => opened,
                Err(error) => {
                    // One failed open answers for the whole pass, whatever key is asked about.
                    self.stores.insert(session.profile.clone(), None);
                    return Err(error);
                }
            };
            self.stores.insert(session.profile.clone(), opened);
        }
        let Some(store) = self.stores.get_mut(&session.profile) else {
            return Err(LineageStoreError::new(
                "lineage store handle is unavailable",
            ));
        };
        match store {
            Some(store) => resolve_resume_target(store.as_mut(), key),
            None => Err(LineageStoreError::new("lineage store is unavailable")),
        }
    }

    fn resolve_with_temporary_handle(
        &self,
        session: &LiveSession,
        key: &str,
    ) -> Result<String, LineageStoreError> {
        let opened = self.provider.open(session)?;
        let Some(mut store) = opened else {
            return Err(LineageStoreError::new("lineage store is unavailable"));
        };
        resolve_resume_target(store.as_mut(), key)
    }
}

#[derive(Debug)]
struct ParkedEntry {
    deadline: Duration,
    event: NotificationEvent,
}

impl ParkedEntry {
    fn bucket(&self) -> &str {
        park_bucket(&self.event)
    }
}

#[derive(Debug, Default)]
struct ParkChange {
    admitted: bool,
    displaced: Vec<NotificationEvent>,
    expired: Vec<NotificationEvent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RouteAction {
    Deliver,
    Requeue,
    Park,
    Drop,
}

/// Shared live-session registry, ordered queue, bounded park and lineage router.
pub struct NotificationRouter {
    provider: Arc<dyn LineageStoreProvider>,
    clock: Arc<dyn NotificationClock>,
    sessions: BTreeMap<String, LiveSession>,
    ownership_epoch: u64,
    queue: VecDeque<NotificationEvent>,
    parked: Vec<ParkedEntry>,
    in_flight: BTreeMap<String, usize>,
    // Holds per dequeue, each kept for the owner it was taken for.
    queue_holds: HashMap<u64, String>,
}

impl NotificationRouter {
    /// Construct an empty router with injectable storage and monotonic time.
    pub fn new<P, C>(provider: P, clock: C) -> Self
    where
        P: LineageStoreProvider + 'static,
        C: NotificationClock + 'static,
    {
        Self {
            provider: Arc::new(provider),
            clock: Arc::new(clock),
            sessions: BTreeMap::new(),
            ownership_epoch: 0,
            queue: VecDeque::new(),
            parked: Vec::new(),
            in_flight: BTreeMap::new(),
            queue_holds: HashMap::new(),
        }
    }

    /// Open or replace a live tab and invalidate every remembered verdict.
    pub fn open_session(&mut self, session: LiveSession) {
        self.sessions.insert(session.id.clone(), session);
        self.bump_ownership_epoch();
    }

    /// Close a live tab, returning whether it was present.
    pub fn close_session(&mut self, session_id: &str) -> bool {
        let closed = self.sessions.remove(session_id).is_some();
        if closed {
            self.bump_ownership_epoch();
        }
        closed
    }

    /// Rotate a tab's primary key and invalidate every remembered verdict.
    ///
    /// A compression continuation must arrive through
    /// [`Self::adopt_continuation_key`] instead: this rotation moves a tab
    /// without recording the key it left behind.
    pub fn rotate_session_key(&mut self, session_id: &str, key: impl Into<String>) -> bool {
        let key = key.into();
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        if session.session_key == key {
            return false;
        }
        session.session_key = key;
        self.bump_ownership_epoch();
        true
    }

    /// Anchor a live tab on its compression continuation.
    ///
    /// The key the tab leaves behind joins its rotation record (see
    /// [`LiveSession::adopt_continuation_key`]), so results still keyed on it
    /// stay with the tab while its profile store cannot answer, and every
    /// remembered verdict is invalidated. Returns whether the tab's key
    /// changed; an empty key changes nothing.
    pub fn adopt_continuation_key(&mut self, session_id: &str, new_key: impl Into<String>) -> bool {
        let new_key = new_key.into();
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        if !session.adopt_continuation_key(new_key) {
            return false;
        }
        self.bump_ownership_epoch();
        true
    }

    /// Rotate a tab's secondary lookup key and invalidate cached ownership.
    pub fn rotate_lookup_key(&mut self, session_id: &str, key: impl Into<String>) -> bool {
        let key = key.into();
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        if session.lookup_key() == key {
            return false;
        }
        session.lookup_key = Some(key);
        self.bump_ownership_epoch();
        true
    }

    /// Change whether a live turn currently owns the tab.
    ///
    /// Admission changes do not alter ownership scope, so they do not cause a
    /// foreign verdict cache flush or an unrelated store read.
    pub fn set_session_running(&mut self, session_id: &str, running: bool) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        session.running = running;
        true
    }

    /// Change the user-stop latch that holds automatic notification turns.
    pub fn set_turn_cancel_requested(&mut self, session_id: &str, cancelled: bool) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        session.turn_cancel_requested = cancelled;
        true
    }

    /// Change whether durable startup replays have a live display consumer.
    pub fn set_live_transport(&mut self, session_id: &str, live: bool) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        session.live_transport = live;
        true
    }

    /// Admit one notification turn for a live tab, returning whether it was
    /// admitted.
    ///
    /// The admission is what a turn claim owns while its notification turn
    /// runs: a settled or already-admitted tab refuses, so a stale
    /// notification from an earlier generation is rejected at admission
    /// instead of slipping past the settlement guard.
    pub fn admit_notification_turn(&mut self, session_id: &str) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        session.admit_notification_turn()
    }

    /// Release a live tab's notification turn admission, returning whether one
    /// was held.
    ///
    /// Called by the turn's settlement, exactly once, so the admission never
    /// outlives the turn that took it.
    pub fn release_notification_turn(&mut self, session_id: &str) -> bool {
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        session.release_notification_turn()
    }

    /// Whether a live tab currently holds a notification turn admission.
    pub fn notification_turn_admitted(&self, session_id: &str) -> bool {
        self.sessions
            .get(session_id)
            .is_some_and(LiveSession::notification_turn_admitted)
    }

    /// Read one live session's immutable snapshot.
    pub fn session(&self, session_id: &str) -> Option<&LiveSession> {
        self.sessions.get(session_id)
    }

    /// Current global open, close and key-rotation epoch.
    pub fn ownership_epoch(&self) -> u64 {
        self.ownership_epoch
    }

    /// Append one event, failing instead of exceeding the hard queue bound.
    pub fn enqueue(&mut self, event: NotificationEvent) -> Result<(), QueueError> {
        if self.queue.len() >= MAX_QUEUED_EVENTS {
            return Err(QueueError::Full {
                limit: MAX_QUEUED_EVENTS,
            });
        }
        self.queue.push_back(event);
        Ok(())
    }

    /// Number of events currently in the shared queue.
    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    /// Whether the shared queue has no events.
    pub fn queued_is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Ordered snapshot of events currently retained in the queue.
    pub fn queued_events(&self) -> Vec<NotificationEvent> {
        self.queue.iter().cloned().collect()
    }

    /// Number of events currently retained in the park.
    pub fn parked_len(&self) -> usize {
        self.parked.len()
    }

    /// Number of distinct park buckets, each a raw session key or the UI
    /// origin of an event without one, currently retained in the park.
    pub fn parked_key_count(&self) -> usize {
        self.parked_key_set().len()
    }

    /// Arrival-ordered snapshot of the current park.
    pub fn parked_events(&self) -> Vec<NotificationEvent> {
        self.parked
            .iter()
            .map(|entry| entry.event.clone())
            .collect()
    }

    /// Drop every parked event and return the released arrival-ordered copies.
    pub fn clear_parked(&mut self) -> Vec<NotificationEvent> {
        self.parked.drain(..).map(|entry| entry.event).collect()
    }

    /// Expire all parked entries whose retention deadline has arrived.
    pub fn expire_parked(&mut self) -> Vec<NotificationEvent> {
        self.expire_parked_at(self.clock.monotonic())
    }

    /// Judge this poller's parked and queued snapshots without real sleeping.
    ///
    /// Foreign live-owned events and already-reported events waiting for a
    /// busy owner remain in place and in order. Only returned queue events
    /// acquire an in-flight owner hold. Store handles from both judging passes
    /// are closed before this method returns.
    pub fn poll(&mut self, poller: &mut NotificationPoller) -> PollOutcome {
        let now = self.clock.monotonic();
        let Some(session) = self.sessions.get(&poller.session_id).cloned() else {
            return PollOutcome {
                next_poll_delay: POLL_INTERVAL,
                ..PollOutcome::default()
            };
        };

        if self.queue.is_empty() && self.parked.is_empty() {
            poller.foreign.prune(now);
            poller.waiting.prune(now);
        } else {
            let scope = OwnershipScope {
                epoch: self.ownership_epoch,
                caller_keys: session.current_keys(),
            };
            poller.foreign.refresh(&scope);
            poller.waiting.refresh(&scope);
        }

        let expired_parked = self.expire_parked_at(now);
        let park_snapshot = self.parked_events();
        let mut claimed = BTreeSet::new();
        {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::judging(self.provider.as_ref());
            for event in &park_snapshot {
                if poller.foreign.contains(event.id, now) {
                    continue;
                }
                resolve.failed = false;
                if session_owns_notification(sessions, &session, event, &mut resolve) {
                    claimed.insert(event.id);
                } else {
                    let retry = resolve.failed;
                    let _cached = poller.foreign.add(event.id, now, retry);
                }
            }
        }
        self.parked
            .retain(|entry| !claimed.contains(&entry.event.id));
        let mut ready: Vec<_> = park_snapshot
            .into_iter()
            .filter(|event| claimed.contains(&event.id))
            .collect();

        let mut mine = BTreeSet::new();
        {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::judging(self.provider.as_ref());
            for event in &self.queue {
                if poller.foreign.contains(event.id, now) {
                    continue;
                }
                if poller.waiting.contains(event.id, now) {
                    mine.insert(event.id);
                    continue;
                }
                resolve.failed = false;
                if notification_belongs_elsewhere(sessions, &session, event, &mut resolve) {
                    let retry = resolve.failed;
                    let _cached = poller.foreign.add(event.id, now, retry);
                } else {
                    mine.insert(event.id);
                }
            }
        }

        let needs_routing = self.queue.iter().any(|event| {
            mine.contains(&event.id)
                && event.needs_routing_while_busy(
                    poller.waiting.contains(event.id, now),
                    poller.status_emitted(event),
                )
        });
        if !session.is_busy() || needs_routing {
            let queued = self.take_queued(&mine);
            ready.extend(queued);
        } else {
            for event in &self.queue {
                // A remembered verdict keeps its deadline, so it expires and the
                // event is judged again even while the session stays busy.
                if mine.contains(&event.id) && !poller.waiting.contains(event.id, now) {
                    let _cached = poller.waiting.add(event.id, now, false);
                }
            }
        }

        let next_poll_delay = if !ready.is_empty() {
            Duration::ZERO
        } else if session.is_busy() && poller.waiting.has_unexpired(now) {
            BUSY_RECHECK
        } else {
            POLL_INTERVAL
        };
        PollOutcome {
            ready,
            expired_parked,
            next_poll_delay,
        }
    }

    /// Route an already-dequeued ready snapshot through both ownership gates.
    ///
    /// Only successful lineage resolutions are reused across this pass. A lookup
    /// whose store cannot answer is never cached and is read again at the next
    /// gate, where the tab's rotation record decides ownership before the raw
    /// key. `routed` events in the returned [`RoutingOutcome`] can be dispatched
    /// immediately because all temporary store handles closed before their
    /// dispositions were applied.
    ///
    /// The poller records the status row of every event that passes the gates
    /// for its live tab. A poller whose tab is no longer live records nothing:
    /// what it hands back returns to the shared queue while a live session
    /// owns it, and only an addressed event that no live session owns is parked.
    pub fn route_ready(
        &mut self,
        poller: &mut NotificationPoller,
        events: Vec<NotificationEvent>,
    ) -> RoutingOutcome {
        let now = self.clock.monotonic();
        let mut actions = Vec::with_capacity(events.len());
        if let Some(session) = self.sessions.get(&poller.session_id).cloned() {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::routing(self.provider.as_ref());
            for event in events {
                let action =
                    if notification_belongs_elsewhere(sessions, &session, &event, &mut resolve) {
                        RouteAction::Requeue
                    } else if event.requires_owner()
                        && !session_owns_notification(sessions, &session, &event, &mut resolve)
                    {
                        RouteAction::Park
                    } else if event.kind == NotificationKind::Completion && event.consumed {
                        RouteAction::Drop
                    } else {
                        poller.emitted.insert(event.id);
                        if session.is_busy() {
                            RouteAction::Requeue
                        } else {
                            RouteAction::Deliver
                        }
                    };
                actions.push((event, action));
            }
        } else {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::routing(self.provider.as_ref());
            for event in events {
                let orphaned = event.requires_owner()
                    && !live_session_owns_event(sessions, &event, &mut resolve);
                let action = if orphaned {
                    RouteAction::Park
                } else {
                    RouteAction::Requeue
                };
                actions.push((event, action));
            }
        }

        let mut outcome = RoutingOutcome::default();
        for (mut event, action) in actions {
            match action {
                RouteAction::Deliver => outcome.routed.push(event.clone()),
                RouteAction::Requeue => {
                    if self.queue.len() < MAX_QUEUED_EVENTS {
                        self.queue.push_back(event.clone());
                        outcome.requeued.push(event.clone());
                    } else {
                        outcome.dropped.push(event.clone());
                    }
                }
                RouteAction::Park => {
                    let change = self.park_at(event.clone(), now);
                    if change.admitted {
                        outcome.parked.push(event.clone());
                    } else {
                        outcome.dropped.push(event.clone());
                    }
                    outcome.displaced.extend(change.displaced);
                    outcome.expired_parked.extend(change.expired);
                }
                RouteAction::Drop => outcome.dropped.push(event.clone()),
            }
            self.release_queue_hold(&mut event);
        }
        outcome
    }

    /// Whether the live tab `session_id` provably owns `event`.
    ///
    /// This is the fail-closed ownership gate for addressed notifications,
    /// without the orphan-adoption fallback, for callers that drain queued
    /// results into a running turn. A tab never owns the raw key of a
    /// continuation that another live tab holds. No store handle survives the
    /// call.
    pub fn session_owns_notification_event(
        &self,
        session_id: &str,
        event: &NotificationEvent,
    ) -> bool {
        let Some(session) = self.sessions.get(session_id) else {
            return false;
        };
        let mut resolve = LineagePass::routing(self.provider.as_ref());
        session_owns_notification(&self.sessions, session, event, &mut resolve)
    }

    /// Whether any named spawning owner has a queued or dequeued-unrouted event.
    ///
    /// The in-flight count moves with queue removal, and is released only after
    /// routing has requeued, parked, delivered or dropped the corresponding
    /// event, so a reaper cannot observe a delivery coverage gap.
    pub fn awaits_notification<I, S>(&self, owner_task_ids: I) -> bool
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let owners: BTreeSet<String> = owner_task_ids
            .into_iter()
            .map(|owner| owner.as_ref().to_owned())
            .filter(|owner| !owner.is_empty())
            .collect();
        if owners.is_empty() {
            return false;
        }
        if owners.iter().any(|owner| {
            self.in_flight
                .get(owner.as_str())
                .is_some_and(|count| *count > 0)
        }) {
            return true;
        }
        self.queue.iter().any(|event| {
            event
                .owner_task_id
                .as_deref()
                .is_some_and(|owner| owners.contains(owner))
        })
    }

    fn bump_ownership_epoch(&mut self) {
        self.ownership_epoch = self.ownership_epoch.wrapping_add(1);
    }

    fn take_queued(&mut self, wanted: &BTreeSet<u64>) -> Vec<NotificationEvent> {
        let mut events = Vec::new();
        for index in (0..self.queue.len()).rev() {
            let selected = self
                .queue
                .get(index)
                .is_some_and(|event| wanted.contains(&event.id));
            if selected && let Some(mut event) = self.queue.remove(index) {
                self.hold_queue_event(&mut event);
                events.push(event);
            }
        }
        events.reverse();
        events
    }

    /// Take one dequeue hold for `event`'s current owner.
    ///
    /// The hold is keyed by a fresh token stored on the event itself, so the
    /// exact dequeue that took it is the only one that can end it. A stale
    /// token from an earlier dequeue of the same object is released first, so
    /// no hold outlives the dequeue it belonged to.
    fn hold_queue_event(&mut self, event: &mut NotificationEvent) {
        self.release_queue_hold(event);
        let Some(owner) = event.owner().map(str::to_owned) else {
            return;
        };
        let token = NEXT_HOLD_TOKEN.fetch_add(1, Ordering::Relaxed);
        event.hold_token = Some(token);
        self.queue_holds.insert(token, owner.clone());
        let count = self.in_flight.entry(owner).or_insert(0);
        *count = count.saturating_add(1);
    }

    /// End the dequeue hold `event` carries, counting down the exact owner
    /// that hold was taken for.
    ///
    /// The hold token is private and per dequeue: a clone of the event
    /// cannot release it, and a clone whose owner was mutated after the hold
    /// was taken still ends only the hold of its own dequeue, never another
    /// owner's.
    fn release_queue_hold(&mut self, event: &mut NotificationEvent) {
        let Some(token) = event.hold_token.take() else {
            return;
        };
        let Some(owner) = self.queue_holds.remove(&token) else {
            return;
        };
        let remove_owner = self.in_flight.get_mut(&owner).is_some_and(|count| {
            *count = count.saturating_sub(1);
            *count == 0
        });
        if remove_owner {
            self.in_flight.remove(&owner);
        }
    }

    fn parked_key_set(&self) -> BTreeSet<&str> {
        self.parked.iter().map(ParkedEntry::bucket).collect()
    }

    fn expire_parked_at(&mut self, now: Duration) -> Vec<NotificationEvent> {
        let mut expired = Vec::new();
        let mut retained = Vec::with_capacity(self.parked.len());
        for entry in self.parked.drain(..) {
            if entry.deadline <= now {
                expired.push(entry.event);
            } else {
                retained.push(entry);
            }
        }
        self.parked = retained;
        expired
    }

    fn park_at(&mut self, event: NotificationEvent, now: Duration) -> ParkChange {
        let mut change = ParkChange {
            expired: self.expire_parked_at(now),
            ..ParkChange::default()
        };
        if !event.is_parkable() {
            return change;
        }

        let bucket = park_bucket(&event);
        let key_full = self
            .parked
            .iter()
            .filter(|entry| entry.bucket() == bucket)
            .count()
            >= MAX_PARKED_PER_KEY;
        let total_full = self.parked.len() >= MAX_PARKED_EVENTS;
        if key_full || total_full {
            if event.is_progress() {
                return change;
            }
            let own_notice = self
                .parked
                .iter()
                .position(|entry| entry.event.is_progress() && entry.bucket() == bucket);
            let victim = if key_full || own_notice.is_some() {
                own_notice
            } else {
                self.parked
                    .iter()
                    .position(|entry| entry.event.is_progress())
            };
            let Some(victim) = victim else {
                return change;
            };
            if let Some(displaced) = self.parked.get(victim) {
                change.displaced.push(displaced.event.clone());
            }
            if victim < self.parked.len() {
                self.parked.remove(victim);
            }
        }

        self.parked.push(ParkedEntry {
            deadline: now.saturating_add(RETENTION),
            event,
        });
        change.admitted = true;
        change
    }
}

/// One pass of continuation tips resolved against the real profile stores.
///
/// The service installs a freshly resolved map before each poll-and-route
/// pass, and the router's lineage reads answer from it, so no blocking
/// SQLite read runs while the router lock is held. A key the pass did not
/// resolve answers `Err`, which the router reads as an unknown lineage,
/// never as a confirmed absence of continuation.
#[derive(Debug, Default)]
struct LineageSnapshot {
    tips: BTreeMap<(String, String), Result<Option<String>, LineageStoreError>>,
}

impl LineageSnapshot {
    /// Replace every resolved tip for the next pass.
    fn install(
        &mut self,
        tips: BTreeMap<(String, String), Result<Option<String>, LineageStoreError>>,
    ) {
        self.tips = tips;
    }

    /// Read one resolved tip answer for `profile` and `key`.
    fn tip(&self, profile: &str, key: &str) -> Result<Option<String>, LineageStoreError> {
        match self.tips.get(&(profile.to_owned(), key.to_owned())) {
            Some(Ok(Some(tip))) if tip != key => Ok(Some(tip.clone())),
            Some(Ok(_)) => Ok(None),
            Some(Err(error)) => Err(error.clone()),
            None => Err(LineageStoreError::new(
                "session lineage was not resolved for this pass",
            )),
        }
    }
}

/// Lock the shared snapshot, recovering a poisoned lock.
fn lock_snapshot(snapshot: &Arc<Mutex<LineageSnapshot>>) -> MutexGuard<'_, LineageSnapshot> {
    match snapshot.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// A [`LineageStore`] handle reading one profile's slice of a
/// [`LineageSnapshot`].
struct SnapshotLineageStore {
    snapshot: Arc<Mutex<LineageSnapshot>>,
    profile: String,
}

impl LineageStore for SnapshotLineageStore {
    fn continuation_key(&mut self, key: &str) -> Result<Option<String>, LineageStoreError> {
        lock_snapshot(&self.snapshot).tip(&self.profile, key)
    }
}

/// A [`LineageStoreProvider`] answering from the shared [`LineageSnapshot`].
#[derive(Debug, Default)]
struct SnapshotLineageProvider {
    snapshot: Arc<Mutex<LineageSnapshot>>,
}

impl LineageStoreProvider for SnapshotLineageProvider {
    fn open(
        &self,
        session: &LiveSession,
    ) -> Result<Option<Box<dyn LineageStore>>, LineageStoreError> {
        Ok(Some(Box::new(SnapshotLineageStore {
            snapshot: Arc::clone(&self.snapshot),
            profile: session.profile().to_owned(),
        })))
    }
}

/// Result of one service-level poll-and-route pass.
///
/// `expired_parked` merges the entries whose retention elapsed before
/// judging with those that elapsed while the routed events were admitted to
/// the park.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PollAndRouteOutcome {
    /// Owned events admitted for turn dispatch after every store handle closed.
    pub routed: Vec<NotificationEvent>,
    /// Foreign, busy or ownerless events returned to the shared queue in order.
    pub requeued: Vec<NotificationEvent>,
    /// Addressed events newly admitted to the bounded park.
    pub parked: Vec<NotificationEvent>,
    /// Addressed events the park refused, consumed results, or queue overflow drops.
    pub dropped: Vec<NotificationEvent>,
    /// Oldest progress notices displaced by newly parked result notifications.
    pub displaced: Vec<NotificationEvent>,
    /// Parked events whose retention window elapsed during this pass.
    pub expired_parked: Vec<NotificationEvent>,
    /// Delay before the next pass when no external queue wake arrives.
    ///
    /// A pass that dequeued anything already routed it, so the next pass
    /// waits the normal poll interval instead of the immediate routing
    /// delay a bare judging pass reports.
    pub next_poll_delay: Duration,
}

/// Gateway facade over one shared [`NotificationRouter`].
///
/// Every gateway surface mutates live sessions, the queue and rotation
/// records through this service. Its cheap methods take the router lock only
/// for in-memory work. [`GatewayNotificationService::poll_and_route`] never
/// holds that lock across blocking SQLite lineage reads: it snapshots the
/// queued and parked keys under the lock, resolves their continuation tips
/// against the real profile stores outside the lock, installs the answers as
/// the router's lineage snapshot, and only then judges and routes against
/// that snapshot. Callers run it off the async runtime, like any other
/// blocking storage read.
pub struct GatewayNotificationService {
    router: Arc<Mutex<NotificationRouter>>,
    snapshot: Arc<Mutex<LineageSnapshot>>,
    stores: BTreeMap<String, Arc<hermes_storage::StateStore>>,
}

impl GatewayNotificationService {
    /// Build the service for the gateway's one shared store.
    ///
    /// The store is registered under [`GATEWAY_STORE_PROFILE`], the profile
    /// every gateway-opened live session judges lineage through.
    pub fn for_store(store: Arc<hermes_storage::StateStore>) -> Self {
        Self::new(BTreeMap::from([(GATEWAY_STORE_PROFILE.to_owned(), store)]))
    }

    /// Build the service for a map of profile stores.
    pub fn new(stores: BTreeMap<String, Arc<hermes_storage::StateStore>>) -> Self {
        let snapshot = Arc::new(Mutex::new(LineageSnapshot::default()));
        let provider = SnapshotLineageProvider {
            snapshot: Arc::clone(&snapshot),
        };
        Self {
            router: Arc::new(Mutex::new(NotificationRouter::new(
                provider,
                SystemNotificationClock,
            ))),
            snapshot,
            stores,
        }
    }

    /// Open or replace a live tab and invalidate every remembered verdict.
    pub fn open_session(&self, session: LiveSession) {
        self.lock_router().open_session(session);
    }

    /// Close a live tab, returning whether it was present.
    pub fn close_session(&self, session_id: &str) -> bool {
        self.lock_router().close_session(session_id)
    }

    /// Admit one notification turn for a live tab, returning whether it was
    /// admitted.
    ///
    /// The admission belongs to the turn claim that took it: a settled or
    /// already-admitted tab refuses, so a stale notification from an earlier
    /// generation is rejected at admission instead of slipping past the
    /// settlement guard.
    pub fn admit_notification_turn(&self, session_id: &str) -> bool {
        self.lock_router().admit_notification_turn(session_id)
    }

    /// Release a live tab's notification turn admission, returning whether one
    /// was held.
    ///
    /// Called by the turn's settlement, exactly once, so the admission never
    /// outlives the turn that took it.
    pub fn release_notification_turn(&self, session_id: &str) -> bool {
        self.lock_router().release_notification_turn(session_id)
    }

    /// Whether a live tab currently holds a notification turn admission.
    pub fn notification_turn_admitted(&self, session_id: &str) -> bool {
        self.lock_router().notification_turn_admitted(session_id)
    }

    /// Anchor a live tab on its compression continuation `new_key`.
    ///
    /// The key the tab leaves behind joins its rotation record, so results
    /// still keyed on it stay with the tab while its profile store cannot
    /// answer. Returns whether the tab's key changed.
    pub fn adopt_continuation_key(&self, session_id: &str, new_key: impl Into<String>) -> bool {
        self.lock_router()
            .adopt_continuation_key(session_id, new_key)
    }

    /// Append one event, failing instead of exceeding the hard queue bound.
    pub fn enqueue(&self, event: NotificationEvent) -> Result<(), QueueError> {
        self.lock_router().enqueue(event)
    }

    /// Read one live session's immutable snapshot.
    pub fn session(&self, session_id: &str) -> Option<LiveSession> {
        self.lock_router().session(session_id).cloned()
    }

    /// Whether any named spawning owner has a queued or dequeued-unrouted
    /// event.
    pub fn awaits_notification<I, S>(&self, owner_task_ids: I) -> bool
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.lock_router().awaits_notification(owner_task_ids)
    }

    /// Run one full poll-and-route pass for `poller`.
    ///
    /// Blocking SQLite lineage reads happen before the router lock is taken
    /// for judging, and the resolved tips then serve the whole pass. A key
    /// that entered the queue after the snapshot answers unknown for this
    /// pass and is resolved on the next one.
    pub fn poll_and_route(&self, poller: &mut NotificationPoller) -> PollAndRouteOutcome {
        let keys = {
            let router = self.lock_router();
            let mut keys = BTreeSet::new();
            for event in router
                .queued_events()
                .into_iter()
                .chain(router.parked_events())
            {
                if !event.session_key.is_empty() {
                    keys.insert(event.session_key);
                }
            }
            keys
        };

        let mut resolved = BTreeMap::new();
        for (profile, store) in &self.stores {
            let mut handle = StateStoreLineageStore::new(Arc::clone(store));
            for key in &keys {
                let answer = handle.continuation_key(key);
                resolved.insert((profile.clone(), key.clone()), answer);
            }
        }
        // The walker confirms each resolved tip with one further read of it.
        let confirmations: Vec<_> = resolved
            .iter()
            .filter_map(|((profile, _key), answer)| {
                if let Ok(Some(tip)) = answer
                    && !resolved.contains_key(&(profile.clone(), tip.clone()))
                {
                    Some(((profile.clone(), tip.clone()), Ok(None)))
                } else {
                    None
                }
            })
            .collect();
        resolved.extend(confirmations);

        lock_snapshot(&self.snapshot).install(resolved);

        let mut router = self.lock_router();
        let poll = router.poll(poller);
        let PollOutcome {
            ready,
            expired_parked,
            next_poll_delay,
        } = poll;
        let had_ready = !ready.is_empty();
        let routing = router.route_ready(poller, ready);
        drop(router);
        let mut expired_parked = expired_parked;
        expired_parked.extend(routing.expired_parked);
        PollAndRouteOutcome {
            routed: routing.routed,
            requeued: routing.requeued,
            parked: routing.parked,
            dropped: routing.dropped,
            displaced: routing.displaced,
            expired_parked,
            next_poll_delay: if had_ready {
                POLL_INTERVAL
            } else {
                next_poll_delay
            },
        }
    }

    /// Lock the shared router, recovering a poisoned lock.
    fn lock_router(&self) -> MutexGuard<'_, NotificationRouter> {
        match self.router.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// The park bucket of `event`: its raw session key, or else the UI origin of
/// an event that carries no key. The per-bucket caps count events per bucket.
fn park_bucket(event: &NotificationEvent) -> &str {
    if event.session_key.is_empty() {
        event.origin_ui_session_id.as_deref().unwrap_or("")
    } else {
        event.session_key.as_str()
    }
}

fn notification_belongs_elsewhere(
    sessions: &BTreeMap<String, LiveSession>,
    session: &LiveSession,
    event: &NotificationEvent,
    resolve: &mut LineagePass<'_>,
) -> bool {
    if let Some(origin) = event
        .origin_ui_session_id
        .as_deref()
        .filter(|origin| !origin.is_empty())
    {
        if origin == session.id {
            return false;
        }
        if sessions.contains_key(origin) {
            return true;
        }
    }

    let event_key = event.session_key.as_str();
    if event_key.is_empty() {
        return false;
    }
    match resolve.resolve(session, event_key) {
        LineageResolution::Tip(tip) => {
            resolved_key_belongs_elsewhere(sessions, session, event, Some(tip), resolve)
        }
        LineageResolution::Unreadable => {
            if owns_while_unreadable(sessions, session, event_key) {
                return false;
            }
            if rotated_elsewhere(sessions, session, event_key) {
                return true;
            }
            resolved_key_belongs_elsewhere(sessions, session, event, None, resolve)
        }
    }
}

/// Whether a live session owns `event` that a tab no longer live hands back.
///
/// Such an event keeps its place in the shared queue for its owner. The
/// bounded park would keep at most [`MAX_PARKED_PER_KEY`] events of one
/// bucket, so a longer burst parked there would lose results. A live UI
/// origin owns the event, as does a live tab that compressed away from its
/// key, or one that proves ownership through the lineage gate.
fn live_session_owns_event(
    sessions: &BTreeMap<String, LiveSession>,
    event: &NotificationEvent,
    resolve: &mut LineagePass<'_>,
) -> bool {
    if event
        .origin_ui_session_id
        .as_deref()
        .filter(|origin| !origin.is_empty())
        .is_some_and(|origin| sessions.contains_key(origin))
    {
        return true;
    }
    let event_key = event.session_key.as_str();
    !event_key.is_empty()
        && (sessions
            .values()
            .any(|candidate| candidate.rotated_away_from(event_key))
            || sessions
                .values()
                .any(|candidate| session_owns_notification(sessions, candidate, event, resolve)))
}

/// Whether `event` belongs to a live tab other than `session` once its key is
/// resolved: `tip` is the continuation a store confirmed for the key, and
/// `None` means no continuation was confirmed.
fn resolved_key_belongs_elsewhere(
    sessions: &BTreeMap<String, LiveSession>,
    session: &LiveSession,
    event: &NotificationEvent,
    tip: Option<String>,
    resolve: &mut LineagePass<'_>,
) -> bool {
    let event_key = event.session_key.as_str();
    let continuation = tip.filter(|tip| tip.as_str() != event_key);
    if let Some(tip) = continuation.as_deref() {
        if session.matches_key(tip) {
            return false;
        }
        if live_session_matches(sessions, tip, None) {
            return true;
        }
    }
    if session.matches_key(event_key) {
        return false;
    }
    if live_session_matches(sessions, event_key, Some(&session.id))
        || continuation
            .as_deref()
            .is_some_and(|tip| live_session_matches(sessions, tip, Some(&session.id)))
    {
        return true;
    }
    continuation.is_none()
        && sessions.values().any(|candidate| {
            candidate.id != session.id
                && candidate.profile != session.profile
                && session_owns_notification(sessions, candidate, event, resolve)
        })
}

fn live_session_matches(
    sessions: &BTreeMap<String, LiveSession>,
    key: &str,
    exclude: Option<&str>,
) -> bool {
    sessions
        .values()
        .any(|candidate| exclude != Some(candidate.id.as_str()) && candidate.matches_key(key))
}

/// Whether another live tab reads the same profile store as `session`.
///
/// A continuation never leaves its store, so a tab sharing it could hold the
/// continuation of `session`'s own key.
fn shares_store(sessions: &BTreeMap<String, LiveSession>, session: &LiveSession) -> bool {
    sessions
        .values()
        .any(|candidate| candidate.id != session.id && candidate.profile == session.profile)
}

/// Whether another live tab compressed away from `key` in this process.
///
/// Such a tab holds the key's continuation whatever the store answers or
/// cannot answer.
fn rotated_elsewhere(
    sessions: &BTreeMap<String, LiveSession>,
    session: &LiveSession,
    key: &str,
) -> bool {
    sessions
        .values()
        .any(|candidate| candidate.id != session.id && candidate.rotated_away_from(key))
}

/// Ownership of `key` while `session`'s store cannot answer.
///
/// The in-process rotation record decides first, then the raw key unless
/// another live tab rotated away from it: a continuation compressed in another
/// process stays invisible until the store reads again.
fn owns_while_unreadable(
    sessions: &BTreeMap<String, LiveSession>,
    session: &LiveSession,
    key: &str,
) -> bool {
    session.rotated_away_from(key)
        || (session.matches_key(key) && !rotated_elsewhere(sessions, session, key))
}

/// Whether a recorded event owner names `profile`.
///
/// Process ownership records use either the profile name or its home path.
/// Legacy events record no owner and remain eligible, so upgrading a queue does
/// not strand them.
fn same_profile_home(owner_home: Option<&str>, profile: &str) -> bool {
    let Some(owner_home) = owner_home.map(str::trim).filter(|home| !home.is_empty()) else {
        return true;
    };
    if owner_home == profile {
        return true;
    }
    let owner_path = Path::new(owner_home);
    let profile_path = Path::new(profile);
    let owner_is_path = owner_path.is_absolute() || owner_path.components().count() > 1;
    let profile_is_path = profile_path.is_absolute() || profile_path.components().count() > 1;
    if owner_is_path && profile_is_path {
        // Two distinct home paths are distinct profiles even when their leaf
        // names happen to match.
        return false;
    }
    let owner_leaf = owner_path.file_name().and_then(|name| name.to_str());
    let profile_leaf = profile_path.file_name().and_then(|name| name.to_str());
    if owner_is_path {
        owner_leaf == Some(profile)
    } else if profile_is_path {
        profile_leaf == Some(owner_home)
    } else {
        false
    }
}

/// Whether `session` provably owns `event`: through its UI origin, through the
/// continuation tip of the event's key, or through its own raw key when no
/// other live tab holds that key's continuation. The sole live tab on its store
/// keeps its own key without a store read.
fn session_owns_notification(
    sessions: &BTreeMap<String, LiveSession>,
    session: &LiveSession,
    event: &NotificationEvent,
    resolve: &mut LineagePass<'_>,
) -> bool {
    if event.kind == NotificationKind::AsyncDelegation
        && event.startup_replay
        && !session.live_transport
    {
        return false;
    }
    if event
        .origin_ui_session_id
        .as_deref()
        .filter(|origin| !origin.is_empty())
        == Some(session.id.as_str())
    {
        return true;
    }
    if !same_profile_home(event.owner_home.as_deref(), session.profile()) {
        return false;
    }
    let event_key = event.session_key.as_str();
    if event_key.is_empty() {
        return false;
    }
    let holds_raw_key = session.matches_key(event_key);
    if holds_raw_key && !shares_store(sessions, session) {
        return true;
    }
    match resolve.resolve(session, event_key) {
        LineageResolution::Unreadable => owns_while_unreadable(sessions, session, event_key),
        LineageResolution::Tip(tip) => {
            session.matches_key(&tip)
                || (holds_raw_key
                    && (tip.as_str() == event_key
                        || !live_session_matches(sessions, &tip, Some(&session.id))))
        }
    }
}

/// Revision cookie carried by one side of a session-row watcher read.
///
/// The cookie exists only while the store keeps a complete change journal with
/// all of its revision triggers, so its presence is the proof that a revision
/// span can be trusted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SessionRevisionCookie(u64);

impl SessionRevisionCookie {
    /// Wrap one journal revision.
    #[must_use]
    pub const fn new(revision: u64) -> Self {
        Self(revision)
    }

    /// The wrapped revision.
    #[must_use]
    pub const fn revision(self) -> u64 {
        self.0
    }
}

/// How one watcher broadcast reads session rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionRowReadPlan {
    /// Read the whole store, or its bounded most-recent window, and diff it.
    Full,
    /// Read only the rows the change journal names for `(from, to]`.
    Journal {
        /// Inclusive revision the caller's baseline was taken at.
        from: u64,
        /// Inclusive revision the store is at now.
        to: u64,
    },
}

/// Choose whether one broadcast may read only journaled session rows.
///
/// A journal-only read needs a revision cookie from both sides: a trigger
/// replaced between its `DROP` and its `CREATE` lets a write commit unjournaled,
/// and a reader that saw the trigger back would then answer with no rows at all
/// for a write that really happened. A missing cookie or a revision that moved
/// backwards therefore falls back to [`SessionRowReadPlan::Full`].
#[must_use]
pub const fn session_row_read_plan(
    before: Option<SessionRevisionCookie>,
    after: Option<SessionRevisionCookie>,
) -> SessionRowReadPlan {
    match (before, after) {
        (Some(before), Some(after)) => {
            if after.0 >= before.0 {
                SessionRowReadPlan::Journal {
                    from: before.0,
                    to: after.0,
                }
            } else {
                SessionRowReadPlan::Full
            }
        }
        _ => SessionRowReadPlan::Full,
    }
}

/// One session row the journal named, with the fingerprint a store read produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournaledSessionRow {
    /// Session id the journal named.
    pub id: String,
    /// Store fingerprint read for that exact row.
    pub fingerprint: String,
}

/// Rows one journaled watcher read touched.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JournaledSessionRows {
    /// Rows the journal named that the store read returned.
    pub written: Vec<JournaledSessionRow>,
    /// Every id the journal named, including rows that no longer exist.
    pub named: Vec<String>,
}

/// Baseline fingerprints the watcher carries from broadcast to broadcast.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionRowBaseline {
    rows: BTreeMap<String, String>,
}

impl SessionRowBaseline {
    /// Build a baseline from known row fingerprints.
    #[must_use]
    pub fn new(rows: impl IntoIterator<Item = (String, String)>) -> Self {
        Self {
            rows: rows.into_iter().collect(),
        }
    }

    /// Number of rows retained in the baseline.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Whether the baseline holds no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Read one retained row fingerprint.
    #[must_use]
    pub fn fingerprint(&self, id: &str) -> Option<&str> {
        self.rows.get(id).map(String::as_str)
    }

    /// Diff one journal-only read and carry its written rows into the baseline.
    ///
    /// Only the rows the journal named are examined, so the work scales with
    /// the write span rather than the store size. A named row that is absent
    /// from `written` was deleted; every row the journal did not name stands as
    /// the baseline recorded it.
    pub fn apply(&mut self, journal: JournaledSessionRows) -> SessionChangeSet {
        let JournaledSessionRows { written, named } = journal;
        let written_ids: BTreeSet<String> = written.iter().map(|row| row.id.clone()).collect();
        let mut changed = Vec::new();
        for row in written {
            if self.rows.get(&row.id) != Some(&row.fingerprint) {
                changed.push(row.id.clone());
            }
            self.rows.insert(row.id, row.fingerprint);
        }
        let mut deleted: Vec<String> = named
            .into_iter()
            .filter(|id| !written_ids.contains(id) && self.rows.remove(id).is_some())
            .collect();
        changed.sort();
        deleted.sort();
        SessionChangeSet { changed, deleted }
    }
}

/// Session ids one watcher broadcast changed and deleted.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionChangeSet {
    /// Rows whose fingerprint differs from the baseline, sorted.
    pub changed: Vec<String>,
    /// Journal-named rows that no longer exist, sorted.
    pub deleted: Vec<String>,
}

/// One read a session watcher broadcast may issue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionWatchRead {
    /// The chat-list projection, which has its own broadcast floor.
    ChatList,
    /// The session-row fingerprints behind one broadcast.
    SessionRows,
}

/// Holds back only the chat-list read during its cooldown.
///
/// A chat-list read is at most one per configured interval. Recording any other
/// read never arms that interval, so session-row notices keep flowing while the
/// chat list waits.
#[derive(Debug, Clone)]
pub struct SessionWatchCooldown {
    interval: Duration,
    chat_list_due_at: Option<Duration>,
}

impl SessionWatchCooldown {
    /// Build a cooldown with the given chat-list interval.
    #[must_use]
    pub const fn new(interval: Duration) -> Self {
        Self {
            interval,
            chat_list_due_at: None,
        }
    }

    /// Whether `read` may run at `now`.
    ///
    /// Session-row reads are always due; only the chat-list read waits for its
    /// interval to open.
    #[must_use]
    pub fn is_due(&self, read: SessionWatchRead, now: Duration) -> bool {
        match read {
            SessionWatchRead::SessionRows => true,
            SessionWatchRead::ChatList => self.chat_list_due_at.is_none_or(|due_at| now >= due_at),
        }
    }

    /// Record that `read` ran at `now`, arming the chat-list interval when it is
    /// the chat list and leaving every other read's schedule untouched.
    pub fn record(&mut self, read: SessionWatchRead, now: Duration) {
        if read == SessionWatchRead::ChatList {
            self.chat_list_due_at = Some(now.saturating_add(self.interval));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::too_many_lines)]
mod tests {
    use std::sync::Mutex;

    use hermes_core::{SessionId, SessionMetadata, TokenUsage};

    use super::*;

    #[derive(Clone, Debug, Default)]
    struct ManualClock {
        now: Arc<Mutex<Duration>>,
    }

    impl ManualClock {
        fn advance(&self, duration: Duration) {
            let mut now = self.now.lock().unwrap();
            *now = now.saturating_add(duration);
        }
    }

    impl NotificationClock for ManualClock {
        fn monotonic(&self) -> Duration {
            *self.now.lock().unwrap()
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum OpenFailure {
        Unavailable,
        Error,
    }

    #[derive(Clone, Copy, Debug)]
    enum StoreOutage {
        OpenRaises,
        ReadIsLocked,
    }

    #[derive(Debug, Default)]
    struct StoreState {
        lineages: BTreeMap<(String, String), String>,
        broken_sessions: BTreeSet<String>,
        broken_reads: BTreeSet<String>,
        open_plan: VecDeque<OpenFailure>,
        opens: Vec<String>,
        reads: Vec<(String, String)>,
        active: usize,
        closed: usize,
    }

    #[derive(Clone, Debug, Default)]
    struct TestStores {
        state: Arc<Mutex<StoreState>>,
    }

    impl TestStores {
        fn set_lineage(&self, profile: &str, parent: &str, continuation: &str) {
            self.state.lock().unwrap().lineages.insert(
                (profile.to_owned(), parent.to_owned()),
                continuation.to_owned(),
            );
        }

        fn break_session(&self, session_id: &str, broken: bool) {
            let mut state = self.state.lock().unwrap();
            if broken {
                state.broken_sessions.insert(session_id.to_owned());
            } else {
                state.broken_sessions.remove(session_id);
            }
        }

        fn break_reads(&self, profile: &str, broken: bool) {
            let mut state = self.state.lock().unwrap();
            if broken {
                state.broken_reads.insert(profile.to_owned());
            } else {
                state.broken_reads.remove(profile);
            }
        }

        fn fail_next_open(&self, failure: OpenFailure) {
            self.state.lock().unwrap().open_plan.push_back(failure);
        }

        fn clear_work(&self) {
            let mut state = self.state.lock().unwrap();
            state.opens.clear();
            state.reads.clear();
            state.closed = 0;
        }

        fn open_count(&self, profile: &str) -> usize {
            self.state
                .lock()
                .unwrap()
                .opens
                .iter()
                .filter(|opened| opened.as_str() == profile)
                .count()
        }

        fn read_count(&self, profile: &str, key: &str) -> usize {
            self.state
                .lock()
                .unwrap()
                .reads
                .iter()
                .filter(|(read_profile, read_key)| read_profile == profile && read_key == key)
                .count()
        }

        fn opened_profiles(&self) -> Vec<String> {
            self.state.lock().unwrap().opens.clone()
        }

        fn active_handles(&self) -> usize {
            self.state.lock().unwrap().active
        }

        fn closed_handles(&self) -> usize {
            self.state.lock().unwrap().closed
        }
    }

    struct TestStore {
        state: Arc<Mutex<StoreState>>,
        profile: String,
    }

    impl Drop for TestStore {
        fn drop(&mut self) {
            let mut state = self.state.lock().unwrap();
            state.active = state.active.saturating_sub(1);
            state.closed = state.closed.saturating_add(1);
        }
    }

    impl LineageStore for TestStore {
        fn continuation_key(&mut self, key: &str) -> Result<Option<String>, LineageStoreError> {
            let mut state = self.state.lock().unwrap();
            state.reads.push((self.profile.clone(), key.to_owned()));
            if state.broken_reads.contains(&self.profile) {
                return Err(LineageStoreError::new("lineage read failed"));
            }
            Ok(state
                .lineages
                .get(&(self.profile.clone(), key.to_owned()))
                .cloned())
        }
    }

    impl LineageStoreProvider for TestStores {
        fn open(
            &self,
            session: &LiveSession,
        ) -> Result<Option<Box<dyn LineageStore>>, LineageStoreError> {
            let mut state = self.state.lock().unwrap();
            state.opens.push(session.profile.clone());
            if state.broken_sessions.contains(&session.id) {
                return Err(LineageStoreError::new("store open failed"));
            }
            if let Some(failure) = state.open_plan.pop_front() {
                return match failure {
                    OpenFailure::Unavailable => Ok(None),
                    OpenFailure::Error => Err(LineageStoreError::new("store open failed")),
                };
            }
            state.active = state.active.saturating_add(1);
            drop(state);
            Ok(Some(Box::new(TestStore {
                state: Arc::clone(&self.state),
                profile: session.profile.clone(),
            })))
        }
    }

    fn fixture() -> (NotificationRouter, TestStores, ManualClock) {
        let stores = TestStores::default();
        let clock = ManualClock::default();
        (
            NotificationRouter::new(stores.clone(), clock.clone()),
            stores,
            clock,
        )
    }

    fn completion(key: &str, payload: usize) -> NotificationEvent {
        let mut event = NotificationEvent::new(NotificationKind::Completion, key);
        event.process_session_id = Some(format!("proc-{payload}"));
        event.owner_task_id = Some(key.to_owned());
        event.payload = payload.to_string();
        event
    }

    fn completions(key: &str, count: usize) -> Vec<NotificationEvent> {
        (0..count).map(|index| completion(key, index)).collect()
    }

    fn payloads(events: &[NotificationEvent]) -> Vec<&str> {
        events.iter().map(|event| event.payload.as_str()).collect()
    }

    #[test]
    fn live_continuation_beats_a_compressed_parent_tab() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("stale", "mine", "parent"));
        router.open_session(LiveSession::new("owner", "mine", "tip"));
        let mut stale = NotificationPoller::new("stale");
        let mut owner = NotificationPoller::new("owner");
        let events = completions("parent", 1);
        router.enqueue(events[0].clone()).unwrap();

        assert_eq!(router.poll(&mut stale).ready.len(), 0);
        assert_eq!(router.queued_len(), 1);
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready, events);
        let outcome = router.route_ready(&mut owner, ready);
        assert_eq!(outcome.routed, events);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(stores.active_handles(), 0);
    }

    #[test]
    fn direct_live_key_skips_unrelated_profile_stores() {
        let (mut router, stores, _clock) = fixture();
        for sid in ["reader", "unrelated", "owner"] {
            router.open_session(LiveSession::new(sid, sid, sid));
        }
        router.enqueue(completion("owner", 1)).unwrap();
        let mut reader = NotificationPoller::new("reader");

        assert_eq!(router.poll(&mut reader).ready.len(), 0);
        assert_eq!(stores.opened_profiles(), ["reader"]);
        assert_eq!(stores.open_count("unrelated"), 0);
        router.poll(&mut reader);
        assert_eq!(stores.opened_profiles(), ["reader"]);

        assert!(router.close_session("owner"));
        let ready = router.poll(&mut reader).ready;
        assert_eq!(ready.len(), 1);
        assert_eq!(stores.opened_profiles(), ["reader", "reader", "unrelated"]);
    }

    #[test]
    fn judging_reuses_and_closes_one_handle_per_profile() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("a", "parent-a", "tip-a");
        stores.set_lineage("b", "parent-b", "tip-b");
        router.open_session(LiveSession::new("reader", "reader", "reader"));
        router.open_session(LiveSession::new("a-owner", "a", "tip-a"));
        router.open_session(LiveSession::new("b-owner", "b", "tip-b"));
        for event in [
            completion("parent-a", 0),
            completion("parent-b", 1),
            completion("parent-a", 2),
            completion("parent-b", 3),
        ] {
            router.enqueue(event).unwrap();
        }
        let mut reader = NotificationPoller::new("reader");

        assert_eq!(router.poll(&mut reader).ready.len(), 0);
        assert_eq!(stores.opened_profiles(), ["reader", "a", "b"]);
        assert_eq!(stores.read_count("reader", "parent-a"), 1);
        assert_eq!(stores.read_count("reader", "parent-b"), 1);
        assert_eq!(stores.read_count("a", "parent-a"), 1);
        assert_eq!(stores.read_count("a", "parent-b"), 1);
        assert_eq!(stores.read_count("b", "parent-b"), 1);
        assert_eq!(stores.active_handles(), 0);
        assert_eq!(stores.closed_handles(), 3);
        assert_eq!(router.queued_len(), 4);
    }

    #[test]
    fn parked_claim_shares_one_handle_and_preserves_arrival_order() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("reader", "mine", "reader"));
        let events = completions("parent", 3);
        let mut reader = NotificationPoller::new("reader");
        let parked = router.route_ready(&mut reader, events.clone());
        assert_eq!(parked.parked.len(), 3);
        assert_eq!(router.parked_len(), 3);
        stores.clear_work();

        router.open_session(LiveSession::new("owner", "mine", "tip"));
        let mut owner = NotificationPoller::new("owner");
        let ready = router.poll(&mut owner).ready;
        assert_eq!(payloads(&ready), ["0", "1", "2"]);
        assert_eq!(router.parked_len(), 0);
        assert_eq!(stores.opened_profiles(), ["mine"]);
        assert_eq!(stores.read_count("mine", "parent"), 1);
        assert_eq!(stores.active_handles(), 0);
        assert_eq!(stores.closed_handles(), 1);
    }

    #[test]
    fn foreign_verdicts_expire_on_recheck_and_key_rotation_epoch() {
        let (mut router, stores, clock) = fixture();
        router.open_session(LiveSession::new("reader", "reader", "reader"));
        router.open_session(LiveSession::new("owner", "owner", "owner"));
        router.enqueue(completion("owner", 1)).unwrap();
        let mut reader = NotificationPoller::new("reader");

        router.poll(&mut reader);
        assert_eq!(reader.cached_verdicts(), 1);
        assert_eq!(stores.open_count("reader"), 1);
        router.poll(&mut reader);
        assert_eq!(stores.open_count("reader"), 1);
        clock.advance(RECHECK.saturating_sub(Duration::from_millis(1)));
        router.poll(&mut reader);
        assert_eq!(stores.open_count("reader"), 1);
        clock.advance(Duration::from_millis(2));
        router.poll(&mut reader);
        assert_eq!(stores.open_count("reader"), 2);

        router.open_session(LiveSession::new("new-tab", "new-profile", "new"));
        router.poll(&mut reader);
        assert_eq!(stores.open_count("reader"), 3);
        assert_eq!(stores.open_count("new-profile"), 0);
        assert!(router.rotate_session_key("owner", "rotated"));
        let ready = router.poll(&mut reader).ready;
        assert_eq!(ready.len(), 1);
        assert_eq!(reader.cached_verdicts(), 0);
    }

    #[test]
    fn busy_owner_stays_queued_and_uses_quarter_second_recheck() {
        let (mut router, stores, clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip").with_running(true));
        let event = completion("parent", 7);
        router.enqueue(event.clone()).unwrap();
        let mut owner = NotificationPoller::new("owner");

        let first = router.poll(&mut owner).ready;
        assert_eq!(first.len(), 1);
        let outcome = router.route_ready(&mut owner, first);
        assert_eq!(outcome.requeued.len(), 1);
        assert!(owner.status_emitted(&event));
        assert_eq!(router.queued_len(), 1);

        let waiting = router.poll(&mut owner);
        assert_eq!(waiting.ready.len(), 0);
        assert_eq!(waiting.next_poll_delay, BUSY_RECHECK);
        assert_eq!(owner.cached_verdicts(), 1);
        assert_eq!(router.queued_len(), 1);
        stores.clear_work();
        clock.advance(BUSY_RECHECK);
        assert_eq!(router.poll(&mut owner).ready.len(), 0);
        assert_eq!(stores.open_count("mine"), 0);

        assert!(router.set_session_running("owner", false));
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 1);
        assert_eq!(router.route_ready(&mut owner, ready).routed.len(), 1);
        assert_eq!(router.queued_len(), 0);
    }

    #[test]
    fn notification_admission_is_released_exactly_once() {
        let mut session = LiveSession::new("tab", "work", "chat");
        assert!(!session.notification_turn_admitted());
        assert!(!session.is_busy());
        assert!(session.admit_notification_turn());
        assert!(session.notification_turn_admitted());
        assert!(session.is_busy());
        // A second admission is refused while the first is held.
        assert!(!session.admit_notification_turn());
        assert!(session.release_notification_turn());
        assert!(!session.notification_turn_admitted());
        assert!(!session.is_busy());
        assert!(!session.release_notification_turn());
    }

    #[test]
    fn an_admitted_notification_turn_requeues_until_settlement_releases_it() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip"));
        let mut owner = NotificationPoller::new("owner");

        // Without an admission the notification is delivered.
        let first = completion("parent", 7);
        router.enqueue(first).unwrap();
        let ready = router.poll(&mut owner).ready;
        assert_eq!(router.route_ready(&mut owner, ready).routed.len(), 1);

        // Admitting a notification turn makes the tab busy: a later
        // notification is requeued instead of stacking a second turn.
        assert!(router.admit_notification_turn("owner"));
        let second = completion("parent", 8);
        router.enqueue(second).unwrap();
        let waiting = router.poll(&mut owner);
        assert_eq!(waiting.ready.len(), 1);
        let routing = router.route_ready(&mut owner, waiting.ready);
        assert_eq!(routing.requeued.len(), 1);
        assert_eq!(router.queued_len(), 1);

        // Settlement releases the admission and the waiting notification runs.
        assert!(router.release_notification_turn("owner"));
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 1);
        assert_eq!(router.route_ready(&mut owner, ready).routed.len(), 1);
        assert_eq!(router.queued_len(), 0);
    }

    #[test]
    fn a_missing_tab_refuses_notification_admission() {
        let (mut router, _stores, _clock) = fixture();
        assert!(!router.admit_notification_turn("missing"));
        assert!(!router.notification_turn_admitted("missing"));
        assert!(!router.release_notification_turn("missing"));
    }

    #[test]
    fn two_hundred_event_burst_reads_one_lineage_per_poller() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("stale", "mine", "parent").with_running(true));
        router.open_session(LiveSession::new("owner", "mine", "tip").with_running(true));
        let events = completions("parent", 200);
        for event in events.iter().cloned() {
            router.enqueue(event).unwrap();
        }
        let mut stale = NotificationPoller::new("stale");
        let mut owner = NotificationPoller::new("owner");

        assert_eq!(router.poll(&mut stale).ready.len(), 0);
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready, events);
        assert_eq!(stores.open_count("mine"), 2);
        assert_eq!(stores.read_count("mine", "parent"), 2);
        assert_eq!(stores.active_handles(), 0);
    }

    #[test]
    fn unreadable_store_uses_retry_and_idle_prunes_delivered_verdicts() {
        let (mut router, stores, clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("stale", "mine", "parent"));
        router.open_session(LiveSession::new("owner", "mine", "tip"));
        for event in completions("parent", 30) {
            router.enqueue(event).unwrap();
        }
        let mut stale = NotificationPoller::new("stale");
        let mut owner = NotificationPoller::new("owner");
        assert_eq!(router.poll(&mut stale).ready.len(), 0);
        assert_eq!(stale.cached_verdicts(), 30);

        stores.break_session("owner", true);
        assert_eq!(router.poll(&mut owner).ready.len(), 0);
        assert_eq!(owner.cached_verdicts(), 30);
        assert!(
            owner
                .foreign
                .verdicts
                .values()
                .all(|deadline| *deadline == RETRY)
        );
        stores.break_session("owner", false);
        clock.advance(RETRY);
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 30);
        assert_eq!(stores.open_count("mine"), 3);
        assert_eq!(router.route_ready(&mut owner, ready).routed.len(), 30);

        clock.advance(RECHECK);
        assert_eq!(router.poll(&mut stale).ready.len(), 0);
        assert_eq!(stale.cached_verdicts(), 0);
        assert_eq!(stale.foreign.verdicts.len(), 0);
    }

    #[test]
    fn routing_retries_only_failed_lookups_and_reuses_successes() {
        for failure in [OpenFailure::Unavailable, OpenFailure::Error] {
            let (mut router, stores, _clock) = fixture();
            stores.set_lineage("mine", "parent", "tip");
            router.open_session(LiveSession::new("owner", "mine", "tip"));
            let events = completions("parent", MAX_PARKED_PER_KEY + 2);
            for event in events.iter().cloned() {
                router.enqueue(event).unwrap();
            }
            let mut owner = NotificationPoller::new("owner");
            let ready = router.poll(&mut owner).ready;
            assert_eq!(ready, events);
            stores.clear_work();
            stores.fail_next_open(failure);

            let outcome = router.route_ready(&mut owner, ready);
            assert_eq!(outcome.routed, events);
            assert_eq!(outcome.parked.len(), 0);
            assert_eq!(outcome.dropped.len(), 0);
            assert_eq!(stores.open_count("mine"), 2);
            assert_eq!(stores.active_handles(), 0);
            assert_eq!(stores.closed_handles(), 1);
        }
    }

    #[test]
    fn routing_requeues_an_event_that_becomes_foreign_after_selection() {
        let (mut router, _stores, _clock) = fixture();
        router.open_session(LiveSession::new("reader", "reader", "reader"));
        router.enqueue(completion("owner", 1)).unwrap();
        let mut reader = NotificationPoller::new("reader");
        let ready = router.poll(&mut reader).ready;
        assert_eq!(ready.len(), 1);
        router.open_session(LiveSession::new("owner", "owner", "owner"));

        let outcome = router.route_ready(&mut reader, ready);
        assert_eq!(outcome.requeued.len(), 1);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(router.parked_len(), 0);
        assert_eq!(router.queued_len(), 1);
    }

    #[test]
    fn parked_per_key_cap_and_retention_are_fail_closed() {
        let (mut router, _stores, clock) = fixture();
        for (index, event) in completions("gone", MAX_PARKED_PER_KEY + 2)
            .into_iter()
            .enumerate()
        {
            let change = router.park_at(event, Duration::ZERO);
            assert_eq!(change.admitted, index < MAX_PARKED_PER_KEY);
        }
        assert_eq!(router.parked_len(), MAX_PARKED_PER_KEY);
        assert_eq!(payloads(&router.parked_events()), ["0", "1", "2", "3"]);

        clock.advance(RETENTION);
        assert_eq!(router.expire_parked().len(), MAX_PARKED_PER_KEY);
        assert_eq!(router.parked_len(), 0);
    }

    #[test]
    fn results_displace_progress_without_exceeding_park_caps() {
        let (mut router, _stores, _clock) = fixture();
        for index in 0..MAX_PARKED_PER_KEY {
            let mut event = NotificationEvent::new(NotificationKind::Heartbeat, "same");
            event.payload = index.to_string();
            assert!(router.park_at(event, Duration::ZERO).admitted);
        }
        let result = router.park_at(completion("same", 99), Duration::ZERO);
        assert!(result.admitted);
        assert_eq!(result.displaced.len(), 1);
        assert_eq!(result.displaced[0].payload, "0");
        assert_eq!(router.parked_len(), MAX_PARKED_PER_KEY);

        let (mut router, _stores, _clock) = fixture();
        for key in 0..MAX_PARKED_EVENTS {
            let mut event = NotificationEvent::new(NotificationKind::Heartbeat, key.to_string());
            event.payload = key.to_string();
            assert!(router.park_at(event, Duration::ZERO).admitted);
        }
        let result = router.park_at(completion("new-result-key", 100), Duration::ZERO);
        assert!(result.admitted);
        assert_eq!(result.displaced.len(), 1);
        assert_eq!(result.displaced[0].payload, "0");
        assert_eq!(router.parked_len(), MAX_PARKED_EVENTS);
        assert_eq!(router.parked_key_count(), MAX_PARKED_EVENTS);
        let progress = NotificationEvent::new(NotificationKind::Heartbeat, "another-new-key");
        assert!(!router.park_at(progress, Duration::ZERO).admitted);
    }

    #[test]
    fn parked_total_key_and_entry_caps_reject_excess_results() {
        let full_keys = MAX_PARKED_EVENTS / MAX_PARKED_PER_KEY;
        let (mut router, _stores, _clock) = fixture();
        for key in 0..full_keys {
            for event in completions(&key.to_string(), MAX_PARKED_PER_KEY) {
                assert!(router.park_at(event, Duration::ZERO).admitted);
            }
        }
        assert_eq!(router.parked_len(), MAX_PARKED_EVENTS);
        assert_eq!(router.parked_key_count(), full_keys);
        assert!(
            !router
                .park_at(completion("existing-is-missing", 1), Duration::ZERO)
                .admitted
        );
        assert!(
            !router
                .park_at(completion("0", MAX_PARKED_PER_KEY + 1), Duration::ZERO)
                .admitted
        );
        assert_eq!(router.parked_len(), MAX_PARKED_EVENTS);
    }

    #[test]
    fn shared_queue_and_verdict_caches_never_exceed_their_caps() {
        let (mut router, _stores, _clock) = fixture();
        for event in completions("key", MAX_QUEUED_EVENTS) {
            router.enqueue(event).unwrap();
        }
        assert_eq!(
            router.enqueue(completion("key", MAX_QUEUED_EVENTS + 1)),
            Err(QueueError::Full {
                limit: MAX_QUEUED_EVENTS,
            })
        );
        assert_eq!(router.queued_len(), MAX_QUEUED_EVENTS);

        let mut verdicts = PassedVerdicts::default();
        for event in completions("key", MAX_VERDICT_CACHE_ENTRIES) {
            assert!(verdicts.add(event.id, Duration::ZERO, false));
        }
        assert!(!verdicts.add(
            completion("key", MAX_VERDICT_CACHE_ENTRIES + 1).id,
            Duration::ZERO,
            false,
        ));
        assert_eq!(verdicts.len(), MAX_VERDICT_CACHE_ENTRIES);
        verdicts.prune(RECHECK);
        assert_eq!(verdicts.len(), 0);
    }

    #[derive(Default)]
    struct MapStore {
        edges: BTreeMap<String, String>,
        reads: usize,
    }

    impl LineageStore for MapStore {
        fn continuation_key(&mut self, key: &str) -> Result<Option<String>, LineageStoreError> {
            self.reads = self.reads.saturating_add(1);
            Ok(self.edges.get(key).cloned())
        }
    }

    #[test]
    fn lineage_cycles_and_excessive_depth_stop_at_explicit_bounds() {
        let mut cyclic = MapStore::default();
        cyclic.edges.insert("a".to_owned(), "b".to_owned());
        cyclic.edges.insert("b".to_owned(), "a".to_owned());
        assert!(resolve_resume_target(&mut cyclic, "a").is_err());
        assert_eq!(cyclic.reads, 2);

        let mut deep = MapStore::default();
        for depth in 0..MAX_LINEAGE_DEPTH {
            deep.edges
                .insert(depth.to_string(), (depth + 1).to_string());
        }
        assert!(resolve_resume_target(&mut deep, "0").is_err());
        assert_eq!(deep.reads, MAX_LINEAGE_DEPTH);
    }

    #[test]
    fn startup_replay_requires_a_consumer_and_restored_results_are_not_parked() {
        let (mut router, _stores, _clock) = fixture();
        router.open_session(LiveSession::new("owner", "mine", "chat"));
        let mut owner = NotificationPoller::new("owner");
        let mut replay = NotificationEvent::new(NotificationKind::AsyncDelegation, "chat");
        replay.origin_ui_session_id = Some("owner".to_owned());
        replay.startup_replay = true;
        replay.restored = true;
        let outcome = router.route_ready(&mut owner, vec![replay]);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(outcome.dropped.len(), 1);
        assert_eq!(router.parked_len(), 0);

        assert!(router.set_live_transport("owner", true));
        let mut live = NotificationEvent::new(NotificationKind::AsyncDelegation, "chat");
        live.origin_ui_session_id = Some("owner".to_owned());
        live.startup_replay = true;
        let outcome = router.route_ready(&mut owner, vec![live]);
        assert_eq!(outcome.routed.len(), 1);
        assert_eq!(outcome.dropped.len(), 0);
    }

    #[test]
    fn dequeue_and_release_keep_owner_awaiting_coverage_continuous() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip"));
        router.enqueue(completion("parent", 1)).unwrap();
        let mut owner = NotificationPoller::new("owner");
        assert!(router.awaits_notification(["parent"]));

        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 1);
        assert_eq!(router.queued_len(), 0);
        assert!(router.awaits_notification(["parent"]));
        assert_eq!(router.route_ready(&mut owner, ready).routed.len(), 1);
        assert!(!router.awaits_notification(["parent"]));
        assert!(!router.awaits_notification([""]));
    }

    #[test]
    fn unreadable_store_routes_the_burst_to_the_tab_that_compressed_away_from_its_key() {
        for outage in [StoreOutage::OpenRaises, StoreOutage::ReadIsLocked] {
            let (mut router, stores, _clock) = fixture();
            // A readable store would confirm the lineage the tip adopted in this process.
            stores.set_lineage("work", "parent", "tip");
            for (sid, key) in [("stale", "parent"), ("owner", "parent"), ("chat", "other")] {
                router.open_session(LiveSession::new(sid, "work", key));
            }
            assert!(router.adopt_continuation_key("owner", "tip"));
            match outage {
                StoreOutage::OpenRaises => {
                    for sid in ["stale", "owner", "chat"] {
                        stores.break_session(sid, true);
                    }
                }
                StoreOutage::ReadIsLocked => stores.break_reads("work", true),
            }

            let burst = completions("parent", MAX_PARKED_PER_KEY + 2);
            let chat = completion("other", 0);
            let mut queued = burst.clone();
            queued.push(chat.clone());
            for event in &queued {
                router.enqueue(event.clone()).unwrap();
            }
            let mut stale = NotificationPoller::new("stale");
            let mut owner = NotificationPoller::new("owner");
            let mut chatter = NotificationPoller::new("chat");

            assert_eq!(router.poll(&mut stale).ready.len(), 0);
            assert_eq!(router.poll(&mut owner).ready, burst);
            assert_eq!(router.poll(&mut chatter).ready, std::slice::from_ref(&chat));

            // A pass that took the burst before the store failed hands every event back.
            let handed_back = router.route_ready(&mut stale, burst.clone());
            assert_eq!(handed_back.routed.len(), 0);
            assert_eq!(handed_back.requeued, burst);
            assert_eq!(handed_back.parked.len(), 0);
            assert_eq!(handed_back.dropped.len(), 0);

            assert_eq!(router.route_ready(&mut owner, burst.clone()).routed, burst);
            assert_eq!(
                router.route_ready(&mut chatter, vec![chat.clone()]).routed,
                [chat]
            );
            assert_eq!(router.parked_len(), 0);
        }
    }

    #[test]
    fn stale_parent_never_folds_the_tips_result_into_its_queued_prompt() {
        // The queued-prompt drain gates on ownership alone: the raw parent key is not the stale tab's while the tip
        // is live, even with a healthy store.
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("work", "parent", "tip");
        router.open_session(LiveSession::new("stale", "work", "parent"));
        router.open_session(LiveSession::new("owner", "work", "tip"));
        let event = completion("parent", 0);
        router.enqueue(event.clone()).unwrap();
        let mut stale = NotificationPoller::new("stale");

        assert_eq!(router.poll(&mut stale).ready.len(), 0);
        assert_eq!(router.queued_events(), std::slice::from_ref(&event));
        assert!(!router.session_owns_notification_event("stale", &event));
        assert!(router.session_owns_notification_event("owner", &event));

        let outcome = router.route_ready(&mut stale, vec![event.clone()]);
        assert_eq!(outcome.routed.len(), 0);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(outcome.requeued, [event]);
        assert_eq!(router.parked_len(), 0);
    }

    #[test]
    fn sole_live_tab_keeps_its_own_key_without_reading_the_store() {
        let (mut router, stores, _clock) = fixture();
        router.open_session(LiveSession::new("solo", "work", "chat"));
        let event = completion("chat", 0);

        // Nothing else could hold a continuation of the key, so the store is never consulted.
        assert!(router.session_owns_notification_event("solo", &event));
        assert_eq!(stores.opened_profiles().len(), 0);

        // A tab on the same store could hold the continuation, so the store is read.
        router.open_session(LiveSession::new("neighbour", "work", "other"));
        assert!(router.session_owns_notification_event("solo", &event));
        assert_eq!(stores.opened_profiles(), ["work"]);
        assert_eq!(stores.read_count("work", "chat"), 1);

        // A continuation that no live tab holds leaves the key with its own tab.
        stores.set_lineage("work", "chat", "tip");
        assert!(router.session_owns_notification_event("solo", &event));
    }

    #[test]
    fn same_raw_key_notifications_stay_with_their_profile_home() {
        let (mut router, _stores, _clock) = fixture();
        router.open_session(LiveSession::new("tab-a", "profile-a", "shared-chat"));
        router.open_session(LiveSession::new("tab-b", "profile-b", "shared-chat"));

        let mut for_a = completion("shared-chat", 0);
        for_a.owner_home = Some("/profiles/profile-a".to_owned());
        assert!(router.session_owns_notification_event("tab-a", &for_a));
        assert!(!router.session_owns_notification_event("tab-b", &for_a));

        let mut for_b = completion("shared-chat", 1);
        for_b.owner_home = Some("/profiles/profile-b".to_owned());
        assert!(!router.session_owns_notification_event("tab-a", &for_b));
        assert!(router.session_owns_notification_event("tab-b", &for_b));

        // Distinct full home paths with the same leaf are still distinct.
        router.open_session(LiveSession::new("tab-c", "/tenants/a/work", "shared-other"));
        router.open_session(LiveSession::new("tab-d", "/tenants/b/work", "shared-other"));
        let mut for_d = completion("shared-other", 3);
        for_d.owner_home = Some("/tenants/b/work".to_owned());
        assert!(!router.session_owns_notification_event("tab-c", &for_d));
        assert!(router.session_owns_notification_event("tab-d", &for_d));

        // A legacy event records no owner and keeps the old eligibility.
        let legacy = completion("shared-chat", 2);
        assert!(router.session_owns_notification_event("tab-a", &legacy));
    }

    #[test]
    fn unrelated_chat_keeps_delivering_while_its_store_is_unreadable() {
        let (mut router, stores, _clock) = fixture();
        stores.break_reads("work", true);
        router.open_session(LiveSession::new("chat", "work", "chat"));
        router.open_session(LiveSession::new("stale", "work", "parent"));
        let event = completion("chat", 0);
        router.enqueue(event.clone()).unwrap();
        let mut chatter = NotificationPoller::new("chat");

        let ready = router.poll(&mut chatter).ready;
        assert_eq!(ready, std::slice::from_ref(&event));
        assert_eq!(router.route_ready(&mut chatter, ready).routed, [event]);
        assert_eq!(router.parked_len(), 0);
    }

    #[test]
    fn tip_claims_parked_results_of_its_rotated_key_while_the_store_is_unreadable() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("work", "parent", "tip");
        router.open_session(LiveSession::new("stranger", "work", "stranger"));
        let mut stranger = NotificationPoller::new("stranger");
        let parked = completions("parent", MAX_PARKED_PER_KEY);
        let outcome = router.route_ready(&mut stranger, parked.clone());
        assert_eq!(outcome.parked.len(), MAX_PARKED_PER_KEY);

        stores.break_reads("work", true);
        router.open_session(LiveSession::new("tab", "work", "parent"));
        assert!(router.adopt_continuation_key("tab", "tip"));
        let mut tab = NotificationPoller::new("tab");

        let outcome = router.poll(&mut tab);
        assert_eq!(outcome.ready, parked);
        assert_eq!(router.parked_len(), 0);
    }

    #[test]
    fn rotation_record_keeps_only_the_most_recent_superseded_keys() {
        let mut session = LiveSession::new("tab", "work", "key-0");
        for index in 1..=(MAX_ROTATED_KEYS + 2) {
            session.adopt_continuation_key(format!("key-{index}"));
        }
        assert_eq!(session.session_key(), "key-66");
        assert_eq!(session.rotated_from.len(), MAX_ROTATED_KEYS);
        assert!(!session.rotated_away_from("key-1"));
        assert!(session.rotated_away_from("key-2"));
        assert!(session.rotated_away_from("key-65"));
        assert!(!session.rotated_away_from("key-66"));

        let current = session.session_key().to_owned();
        session.adopt_continuation_key(current);
        assert_eq!(session.rotated_from.len(), MAX_ROTATED_KEYS);

        let seeded = LiveSession::new("tab", "work", "tip")
            .with_rotated_from(["", "parent", "parent", "tip", "older"]);
        assert_eq!(seeded.rotated_from.len(), 2);
        assert!(!seeded.rotated_away_from("tip"));
        assert!(seeded.rotated_away_from("parent"));
        assert!(seeded.rotated_away_from("older"));
    }

    #[test]
    fn router_adoption_reanchors_the_tab_and_records_the_key_it_left() {
        let (mut router, _stores, _clock) = fixture();
        assert!(!router.adopt_continuation_key("missing", "tip"));
        router.open_session(LiveSession::new("tab", "work", "parent"));
        let epoch = router.ownership_epoch();

        assert!(router.adopt_continuation_key("tab", "tip"));
        assert_eq!(router.ownership_epoch(), epoch + 1);
        assert!(router.session("tab").is_some_and(|tab| {
            tab.session_key() == "tip"
                && tab.rotated_away_from("parent")
                && !tab.rotated_away_from("tip")
        }));
        assert!(!router.adopt_continuation_key("tab", "tip"));
        assert_eq!(router.ownership_epoch(), epoch + 1);
    }

    #[test]
    fn parent_tab_regains_its_raw_key_once_no_live_tab_holds_the_continuation() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("work", "parent", "tip");
        router.open_session(LiveSession::new("stale", "work", "parent"));
        router.open_session(LiveSession::new("tip", "work", "tip"));
        let event = completion("parent", 0);

        assert!(!router.session_owns_notification_event("stale", &event));
        assert_eq!(stores.read_count("work", "parent"), 1);
        assert!(router.close_session("tip"));
        assert!(router.session_owns_notification_event("stale", &event));
        assert_eq!(stores.read_count("work", "parent"), 1);
    }

    /// Number of [`BUSY_RECHECK`] steps in one [`RECHECK`] window.
    const RECHECK_STEPS: u128 = RECHECK.as_millis() / BUSY_RECHECK.as_millis();

    /// Leave one completion of a busy owner on the tip of `parent` waiting in
    /// the queue, and reset the store counters.
    fn busy_owner_with_waiting_result() -> (
        NotificationRouter,
        TestStores,
        ManualClock,
        NotificationPoller,
        NotificationEvent,
    ) {
        let (mut router, stores, clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip").with_running(true));
        let event = completion("parent", 7);
        router.enqueue(event.clone()).unwrap();
        let mut owner = NotificationPoller::new("owner");
        let ready = router.poll(&mut owner).ready;
        assert_eq!(router.route_ready(&mut owner, ready).requeued.len(), 1);
        assert_eq!(router.poll(&mut owner).ready.len(), 0);
        assert!(owner.status_emitted(&event));
        stores.clear_work();
        (router, stores, clock, owner, event)
    }

    #[test]
    fn waiting_verdict_expires_at_its_deadline_while_the_owner_stays_busy() {
        let (mut router, stores, clock, mut owner, _) = busy_owner_with_waiting_result();

        // Every pass before the deadline keeps the remembered verdict and reads no store.
        for _ in 1..RECHECK_STEPS {
            clock.advance(BUSY_RECHECK);
            let outcome = router.poll(&mut owner);
            assert_eq!(outcome.ready.len(), 0);
            assert_eq!(outcome.next_poll_delay, BUSY_RECHECK);
            assert!(router.session("owner").is_some_and(LiveSession::is_busy));
        }
        assert_eq!(stores.open_count("mine"), 0);

        // The verdict expired at its deadline instead of sliding forward, so the
        // event is judged against the store again while the owner is still busy.
        clock.advance(BUSY_RECHECK);
        let outcome = router.poll(&mut owner);
        assert_eq!(outcome.ready.len(), 0);
        assert_eq!(stores.open_count("mine"), 1);
        assert_eq!(stores.read_count("mine", "parent"), 1);
        assert_eq!(owner.cached_verdicts(), 1);
        assert_eq!(router.queued_len(), 1);

        // The verdict judged again starts a window of its own.
        stores.clear_work();
        for _ in 0..RECHECK_STEPS {
            clock.advance(BUSY_RECHECK);
            assert_eq!(router.poll(&mut owner).ready.len(), 0);
        }
        assert_eq!(stores.open_count("mine"), 1);
    }

    #[test]
    fn consumed_result_is_dropped_once_its_waiting_verdict_expires() {
        let (mut router, _stores, clock, mut owner, event) = busy_owner_with_waiting_result();

        // The running turn read the result while the event waited for it.
        router.queue[0].consumed = true;
        for _ in 1..RECHECK_STEPS {
            clock.advance(BUSY_RECHECK);
            assert_eq!(router.poll(&mut owner).ready.len(), 0);
        }
        assert_eq!(router.queued_len(), 1);

        clock.advance(BUSY_RECHECK);
        let outcome = router.poll(&mut owner);
        assert_eq!(outcome.ready.len(), 1);
        assert_eq!(outcome.ready[0].id, event.id);
        assert_eq!(outcome.next_poll_delay, Duration::ZERO);
        let routing = router.route_ready(&mut owner, outcome.ready);
        assert_eq!(routing.dropped.len(), 1);
        assert_eq!(routing.routed.len(), 0);
        assert_eq!(routing.requeued.len(), 0);
        assert_eq!(router.queued_len(), 0);
    }

    #[test]
    fn busy_bystander_parks_the_orphan_of_a_closed_busy_tab() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip").with_running(true));
        router.open_session(LiveSession::new("bystander", "other", "chat").with_running(true));
        let events = completions("parent", 1);
        router.enqueue(events[0].clone()).unwrap();
        let mut owner = NotificationPoller::new("owner");
        let ready = router.poll(&mut owner).ready;
        assert_eq!(router.route_ready(&mut owner, ready).requeued, events);
        assert!(owner.status_emitted(&events[0]));

        // The row the closed tab emitted is not the bystander's, so it does not wait for that tab.
        assert!(router.close_session("owner"));
        let mut bystander = NotificationPoller::new("bystander");
        let outcome = router.poll(&mut bystander);
        assert_eq!(outcome.ready, events);
        assert_eq!(bystander.cached_verdicts(), 0);
        let routing = router.route_ready(&mut bystander, outcome.ready);
        assert_eq!(routing.parked, events);
        assert_eq!(routing.requeued.len(), 0);
        assert_eq!(routing.routed.len(), 0);
        assert!(!bystander.status_emitted(&events[0]));
        assert_eq!(router.parked_len(), 1);
        assert_eq!(router.queued_len(), 0);
    }

    #[test]
    fn busy_tab_taking_over_the_key_emits_its_own_status_row() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip").with_running(true));
        let events = completions("parent", 1);
        router.enqueue(events[0].clone()).unwrap();
        let mut owner = NotificationPoller::new("owner");
        let ready = router.poll(&mut owner).ready;
        assert_eq!(router.route_ready(&mut owner, ready).requeued, events);
        assert!(owner.status_emitted(&events[0]));

        // The tab that takes over the key is busy too, and still shows the row to its own user.
        assert!(router.close_session("owner"));
        router.open_session(LiveSession::new("successor", "mine", "tip").with_running(true));
        let mut successor = NotificationPoller::new("successor");
        let outcome = router.poll(&mut successor);
        assert_eq!(outcome.ready, events);
        assert_eq!(outcome.next_poll_delay, Duration::ZERO);
        let routing = router.route_ready(&mut successor, outcome.ready);
        assert_eq!(routing.requeued, events);
        assert!(successor.status_emitted(&events[0]));
        assert_eq!(router.queued_len(), 1);
    }

    #[test]
    fn closing_tab_hands_its_ready_burst_back_to_the_live_owner() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("tab_a", "mine", "tip"));
        router.open_session(LiveSession::new("tab_b", "mine", "tip"));
        let events = completions("parent", MAX_PARKED_PER_KEY + 2);
        for event in events.iter().cloned() {
            router.enqueue(event).unwrap();
        }
        let mut closing_tab = NotificationPoller::new("tab_a");
        let mut live_tab = NotificationPoller::new("tab_b");
        let ready = router.poll(&mut closing_tab).ready;
        assert_eq!(ready, events);
        assert!(router.close_session("tab_a"));

        let outcome = router.route_ready(&mut closing_tab, ready);
        assert_eq!(outcome.requeued, events);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(outcome.dropped.len(), 0);
        assert_eq!(router.parked_len(), 0);
        assert_eq!(router.queued_len(), events.len());
        assert_eq!(router.queue_holds.len(), 0);
        assert_eq!(router.in_flight.len(), 0);
        assert_eq!(router.poll(&mut live_tab).ready, events);
    }

    #[test]
    fn closing_tab_parks_what_no_live_session_owns() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("tab_a", "mine", "tip"));
        let events = completions("parent", 2);
        let mut tab_a = NotificationPoller::new("tab_a");
        assert!(router.close_session("tab_a"));

        let outcome = router.route_ready(&mut tab_a, events.clone());
        assert_eq!(outcome.parked, events);
        assert_eq!(outcome.requeued.len(), 0);
        assert_eq!(router.queued_len(), 0);
    }

    #[test]
    fn empty_continuation_key_changes_nothing() {
        let mut session = LiveSession::new("tab", "work", "parent");
        assert!(!session.adopt_continuation_key(""));
        assert_eq!(session.session_key(), "parent");
        assert_eq!(session.rotated_from.len(), 0);

        let (mut router, _stores, _clock) = fixture();
        router.open_session(LiveSession::new("tab", "work", "parent"));
        let epoch = router.ownership_epoch();
        assert!(!router.adopt_continuation_key("tab", ""));
        assert_eq!(router.ownership_epoch(), epoch);
        assert!(
            router.session("tab").is_some_and(|tab| {
                tab.session_key() == "parent" && tab.rotated_from.is_empty()
            })
        );
    }

    #[test]
    fn re_adopting_a_rotated_key_drops_it_from_the_rotation_record() {
        let mut session = LiveSession::new("tab", "work", "parent");
        assert!(session.adopt_continuation_key("tip"));
        assert!(session.rotated_away_from("parent"));
        assert!(session.adopt_continuation_key("parent"));
        assert_eq!(session.session_key(), "parent");
        assert!(!session.rotated_away_from("parent"));
        assert!(session.rotated_away_from("tip"));
        assert_eq!(session.rotated_from.len(), 1);

        let (mut router, _stores, _clock) = fixture();
        router.open_session(LiveSession::new("tab", "work", "parent"));
        assert!(router.adopt_continuation_key("tab", "tip"));
        assert!(router.adopt_continuation_key("tab", "parent"));
        assert!(router.session("tab").is_some_and(|tab| {
            tab.session_key() == "parent"
                && !tab.rotated_away_from("parent")
                && tab.rotated_away_from("tip")
        }));
    }

    #[test]
    fn event_identities_survive_cloning_and_are_never_reused() {
        let first = completion("key", 1);
        assert_eq!(first.clone().id, first.id);
        let second = completion("key", 1);
        assert_eq!(second, first);
        assert_ne!(second.id, first.id);

        let mut verdicts = PassedVerdicts::default();
        assert!(verdicts.add(first.id, Duration::ZERO, false));
        assert!(verdicts.contains(first.id, Duration::ZERO));
        assert!(!verdicts.contains(second.id, Duration::ZERO));
    }

    #[test]
    fn queue_holds_stay_with_the_owner_they_were_taken_for() {
        let (mut router, _stores, _clock) = fixture();
        let mut event = completion("key", 1);
        let mut renamed = event.clone();
        renamed.owner_task_id = Some("renamed".to_owned());
        router.hold_queue_event(&mut event);
        router.hold_queue_event(&mut renamed);
        assert!(router.awaits_notification(["key"]));
        assert!(router.awaits_notification(["renamed"]));

        router.release_queue_hold(&mut event);
        assert!(!router.awaits_notification(["key"]));
        assert!(router.awaits_notification(["renamed"]));

        // A clone whose owner changed again still ends the hold left for its event.
        let mut cleared = renamed;
        cleared.owner_task_id = None;
        router.release_queue_hold(&mut cleared);
        assert!(!router.awaits_notification(["renamed"]));
        assert_eq!(router.queue_holds.len(), 0);
        assert_eq!(router.in_flight.len(), 0);
    }

    #[test]
    fn a_mutated_clone_releases_only_its_own_dequeue_hold() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("mine", "parent", "tip");
        router.open_session(LiveSession::new("owner", "mine", "tip"));
        let event = completion("parent", 1);
        let mut z_clone = event.clone();
        z_clone.owner_task_id = Some("z".to_owned());
        let mut a_clone = event.clone();
        a_clone.owner_task_id = Some("a".to_owned());
        router.enqueue(z_clone).unwrap();
        router.enqueue(a_clone).unwrap();
        let mut owner = NotificationPoller::new("owner");

        let mut ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 2);
        assert!(router.awaits_notification(["z"]));
        assert!(router.awaits_notification(["a"]));

        // The first dequeued clone's owner is cleared after the poll, and
        // routing it must end only the hold taken for "z".
        let mut first = ready.remove(0);
        first.owner_task_id = None;
        let outcome = router.route_ready(&mut owner, vec![first]);
        assert_eq!(outcome.routed.len(), 1);
        assert!(!router.awaits_notification(["z"]));
        // The still-unrouted "a" clone keeps its dequeue hold: the release of
        // the mutated clone must not clear another owner's in-flight count.
        assert!(router.awaits_notification(["a"]));

        let second = ready.remove(0);
        let outcome = router.route_ready(&mut owner, vec![second]);
        assert_eq!(outcome.routed.len(), 1);
        assert!(!router.awaits_notification(["a"]));
        assert_eq!(router.queue_holds.len(), 0);
        assert_eq!(router.in_flight.len(), 0);
    }

    #[test]
    fn status_record_forgets_its_oldest_rows_past_the_cap() {
        let events = completions("key", MAX_VERDICT_CACHE_ENTRIES + 1);
        let mut emitted = EmittedStatus::default();
        for event in &events {
            emitted.insert(event.id);
        }
        assert_eq!(emitted.ids.len(), MAX_VERDICT_CACHE_ENTRIES);
        assert!(!emitted.contains(events[0].id));
        assert!(emitted.contains(events[MAX_VERDICT_CACHE_ENTRIES].id));

        // A row emitted again counts once and is the newest again.
        emitted.insert(events[0].id);
        assert_eq!(emitted.ids.len(), MAX_VERDICT_CACHE_ENTRIES);
        assert!(emitted.contains(events[0].id));
        assert!(!emitted.contains(events[1].id));
    }

    #[test]
    fn results_without_a_session_key_park_under_their_ui_origin() {
        let (mut router, _stores, _clock) = fixture();
        for index in 0..MAX_PARKED_PER_KEY {
            let mut event = NotificationEvent::new(NotificationKind::AsyncDelegation, "");
            event.origin_ui_session_id = Some("tab-a".to_owned());
            event.payload = index.to_string();
            assert!(router.park_at(event, Duration::ZERO).admitted);
        }
        let mut fifth = NotificationEvent::new(NotificationKind::AsyncDelegation, "");
        fifth.origin_ui_session_id = Some("tab-a".to_owned());
        assert!(!router.park_at(fifth, Duration::ZERO).admitted);

        // Such an event shares its slots with the events of its own origin only.
        let mut other = NotificationEvent::new(NotificationKind::AsyncDelegation, "");
        other.origin_ui_session_id = Some("tab-b".to_owned());
        assert!(router.park_at(other, Duration::ZERO).admitted);
        assert_eq!(router.parked_len(), MAX_PARKED_PER_KEY + 1);
        assert_eq!(router.parked_key_count(), 2);
    }

    #[test]
    fn judging_pass_opens_a_store_that_cannot_open_once() {
        let (mut router, stores, _clock) = fixture();
        router.open_session(LiveSession::new("reader", "reader", "reader"));
        stores.break_session("reader", true);
        for key in ["first", "second", "third"] {
            router.enqueue(completion(key, 1)).unwrap();
        }
        let mut reader = NotificationPoller::new("reader");

        let outcome = router.poll(&mut reader);
        assert_eq!(outcome.ready.len(), 3);
        assert_eq!(stores.open_count("reader"), 1);
        assert_eq!(router.queued_len(), 0);
    }

    /// One session row of a real-SQLite continuation fixture.
    fn seed_state_session(store: &hermes_storage::StateStore, id: &str, parent: Option<&str>) {
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("session {id}"),
                platform: "fixture".to_owned(),
                provider: "fixture".to_owned(),
                model: "fixture".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: time::OffsetDateTime::UNIX_EPOCH,
                updated_at: time::OffsetDateTime::UNIX_EPOCH,
                turn_started_at: None,
            })
            .unwrap();
    }

    #[test]
    fn state_store_lineage_reads_real_sqlite_continuations() {
        let directory = tempfile::tempdir().unwrap();
        let store = Arc::new(
            hermes_storage::StateStore::open(&directory.path().join("lineage.db")).unwrap(),
        );
        seed_state_session(&store, "root", None);
        seed_state_session(&store, "first", Some("root"));
        seed_state_session(&store, "second", Some("root"));
        seed_state_session(&store, "leaf", Some("second"));

        let provider = StateStoreLineageProvider::new(BTreeMap::from([(
            GATEWAY_STORE_PROFILE.to_owned(),
            Arc::clone(&store),
        )]));
        let tab = LiveSession::new("tab", GATEWAY_STORE_PROFILE, "leaf");
        let mut handle = provider.open(&tab).unwrap().unwrap();
        // The whole chain resolves to its terminal tip.
        assert_eq!(
            handle.continuation_key("root").unwrap().as_deref(),
            Some("leaf")
        );
        assert_eq!(
            handle.continuation_key("second").unwrap().as_deref(),
            Some("leaf")
        );
        // Terminal and unknown keys answer a confirmed absence.
        assert_eq!(handle.continuation_key("leaf").unwrap(), None);
        assert_eq!(handle.continuation_key("unknown").unwrap(), None);

        // A profile with no registered store fails closed at open.
        let unregistered = LiveSession::new("tab", "gone", "key");
        assert!(
            StateStoreLineageProvider::default()
                .open(&unregistered)
                .is_err()
        );
    }

    #[test]
    fn service_routes_continuation_chains_from_real_sqlite() {
        let directory = tempfile::tempdir().unwrap();
        let store = Arc::new(
            hermes_storage::StateStore::open(&directory.path().join("notifications.db")).unwrap(),
        );
        seed_state_session(&store, "parent", None);
        seed_state_session(&store, "tip", Some("parent"));
        let service = GatewayNotificationService::for_store(Arc::clone(&store));
        service.open_session(LiveSession::new("stale", GATEWAY_STORE_PROFILE, "parent"));
        service.open_session(LiveSession::new("owner", GATEWAY_STORE_PROFILE, "tip"));

        let mut event = NotificationEvent::new(NotificationKind::Completion, "parent");
        event.owner_task_id = Some("bg-task".to_owned());
        service.enqueue(event.clone()).unwrap();
        let mut stale = NotificationPoller::new("stale");
        let mut owner = NotificationPoller::new("owner");
        assert!(service.awaits_notification(["bg-task"]));

        // The stale parent tab cannot take the live continuation tab's result.
        let bystander_pass = service.poll_and_route(&mut stale);
        assert_eq!(bystander_pass.routed.len(), 0);
        assert_eq!(bystander_pass.requeued.len(), 0);
        assert_eq!(bystander_pass.parked.len(), 0);
        assert_eq!(bystander_pass.dropped.len(), 0);
        assert!(service.awaits_notification(["bg-task"]));

        // The live continuation tab routes it.
        let owner_pass = service.poll_and_route(&mut owner);
        assert_eq!(owner_pass.routed, vec![event]);
        assert!(!service.awaits_notification(["bg-task"]));
    }

    #[test]
    fn service_fails_closed_while_a_profile_store_cannot_answer() {
        let directory = tempfile::tempdir().unwrap();
        let store = Arc::new(
            hermes_storage::StateStore::open(&directory.path().join("notifications.db")).unwrap(),
        );
        seed_state_session(&store, "parent", None);
        seed_state_session(&store, "tip", Some("parent"));
        // The "work" profile has no registered store: its lineage is unknown,
        // never a confirmed absence of continuation.
        let service = GatewayNotificationService::for_store(Arc::clone(&store));
        service.open_session(LiveSession::new("stale", "work", "parent"));
        service.open_session(LiveSession::new("mover", "work", "parent"));
        assert!(service.adopt_continuation_key("mover", "tip"));

        let mut event = NotificationEvent::new(NotificationKind::Completion, "parent");
        event.owner_task_id = Some("bg-task".to_owned());
        service.enqueue(event.clone()).unwrap();
        let mut stale = NotificationPoller::new("stale");
        let mut mover = NotificationPoller::new("mover");

        // The raw-key tab cannot take what the in-process rotation record
        // still owns while the store cannot answer.
        let stale_pass = service.poll_and_route(&mut stale);
        assert_eq!(stale_pass.routed.len(), 0);
        assert_eq!(stale_pass.requeued.len(), 0);

        let mover_pass = service.poll_and_route(&mut mover);
        assert_eq!(mover_pass.routed, vec![event]);
        assert!(!service.awaits_notification(["bg-task"]));
    }

    #[test]
    fn journal_only_reads_need_a_cookie_from_both_sides() {
        let before = SessionRevisionCookie::new(7);
        let after = SessionRevisionCookie::new(9);
        assert_eq!(
            session_row_read_plan(Some(before), Some(after)),
            SessionRowReadPlan::Journal { from: 7, to: 9 }
        );
        assert_eq!(
            session_row_read_plan(Some(after), Some(after)),
            SessionRowReadPlan::Journal { from: 9, to: 9 }
        );

        for (before, after) in [
            (None, Some(after)),
            (Some(before), None),
            (None, None),
            (Some(after), Some(before)),
        ] {
            assert_eq!(
                session_row_read_plan(before, after),
                SessionRowReadPlan::Full
            );
        }
    }

    #[test]
    fn journaled_reads_touch_only_the_rows_the_journal_named() {
        let mut baseline = SessionRowBaseline::new([
            ("unchanged".to_owned(), "fp-unchanged".to_owned()),
            ("updated".to_owned(), "fp-old".to_owned()),
            ("deleted".to_owned(), "fp-deleted".to_owned()),
        ]);

        let changes = baseline.apply(JournaledSessionRows {
            written: vec![
                JournaledSessionRow {
                    id: "unchanged".to_owned(),
                    fingerprint: "fp-unchanged".to_owned(),
                },
                JournaledSessionRow {
                    id: "updated".to_owned(),
                    fingerprint: "fp-new".to_owned(),
                },
                JournaledSessionRow {
                    id: "created".to_owned(),
                    fingerprint: "fp-created".to_owned(),
                },
            ],
            named: vec![
                "unchanged".to_owned(),
                "updated".to_owned(),
                "created".to_owned(),
                "deleted".to_owned(),
            ],
        });

        assert_eq!(
            changes.changed,
            vec!["created".to_owned(), "updated".to_owned()]
        );
        assert_eq!(changes.deleted, vec!["deleted".to_owned()]);
        assert_eq!(baseline.len(), 3);
        assert_eq!(baseline.fingerprint("unchanged"), Some("fp-unchanged"));
        assert_eq!(baseline.fingerprint("updated"), Some("fp-new"));
        assert_eq!(baseline.fingerprint("created"), Some("fp-created"));
        assert_eq!(baseline.fingerprint("deleted"), None);
    }

    #[test]
    fn a_journaled_read_that_changes_nothing_reports_nothing() {
        let mut baseline = SessionRowBaseline::new([("row".to_owned(), "fp".to_owned())]);
        let changes = baseline.apply(JournaledSessionRows {
            written: vec![JournaledSessionRow {
                id: "row".to_owned(),
                fingerprint: "fp".to_owned(),
            }],
            named: vec!["row".to_owned()],
        });
        assert_eq!(changes.changed.len(), 0);
        assert_eq!(changes.deleted.len(), 0);
        assert_eq!(baseline.fingerprint("row"), Some("fp"));
    }

    #[test]
    fn chat_list_cooldown_never_suppresses_session_row_reads() {
        let mut cooldown = SessionWatchCooldown::new(Duration::from_secs(10));
        let start = Duration::from_secs(1_000);

        assert!(cooldown.is_due(SessionWatchRead::ChatList, start));
        assert!(cooldown.is_due(SessionWatchRead::SessionRows, start));
        cooldown.record(SessionWatchRead::ChatList, start);

        let halfway = start.saturating_add(Duration::from_secs(5));
        assert!(!cooldown.is_due(SessionWatchRead::ChatList, halfway));
        assert!(cooldown.is_due(SessionWatchRead::SessionRows, halfway));

        // A session-row notice in the middle of the window arms nothing.
        cooldown.record(SessionWatchRead::SessionRows, halfway);
        assert!(!cooldown.is_due(SessionWatchRead::ChatList, halfway));
        assert!(cooldown.is_due(SessionWatchRead::SessionRows, halfway));

        let reopened = start.saturating_add(Duration::from_secs(10));
        assert!(cooldown.is_due(SessionWatchRead::ChatList, reopened));
        cooldown.record(SessionWatchRead::ChatList, reopened);
        assert!(!cooldown.is_due(
            SessionWatchRead::ChatList,
            reopened.saturating_add(Duration::from_secs(9))
        ));
        assert!(cooldown.is_due(
            SessionWatchRead::SessionRows,
            reopened.saturating_add(Duration::from_secs(9))
        ));
    }
}
