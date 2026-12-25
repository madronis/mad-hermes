//! Ownership routing for session completion notifications.
//!
//! A process-wide completion queue is shared by independent session pollers.
//! Each poller judges queued events in place: events owned by another live
//! session, and already-reported events waiting for their own busy session,
//! stay ordered in the queue. Positive ownership checks prevent a poller from
//! adopting an orphan. Events whose owner is not live move to a bounded park
//! and can later be claimed through the same lineage resolver used for queued
//! events.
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

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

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

/// Maximum number of events retained by one verdict cache.
pub const MAX_VERDICT_CACHE_ENTRIES: usize = 512;

/// Maximum number of parked notifications for one raw session key.
pub const MAX_PARKED_PER_KEY: usize = 4;

/// Maximum number of distinct raw session keys in the park.
pub const MAX_PARKED_KEYS: usize = 64;

/// Maximum total number of parked notifications.
pub const MAX_PARKED_EVENTS: usize = MAX_PARKED_KEYS * MAX_PARKED_PER_KEY;

/// Maximum number of continuation edges read for one lineage resolution.
pub const MAX_LINEAGE_DEPTH: usize = 64;

/// Maximum number of superseded keys one live tab remembers.
///
/// The record is first-in first-out, so a tab that compresses any number of
/// times keeps only its most recent [`MAX_ROTATED_KEYS`] superseded keys.
pub const MAX_ROTATED_KEYS: usize = 64;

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
/// A cloned event therefore cannot acquire a second, conflicting verdict.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct NotificationEvent {
    identity: Arc<()>,
    /// The notification category.
    pub kind: NotificationKind,
    /// Raw session key captured when the work started.
    pub session_key: String,
    /// Exact live UI tab that originated an asynchronous delegation.
    pub origin_ui_session_id: Option<String>,
    /// Raw spawning task identity used by process ownership tracking.
    pub owner_task_id: Option<String>,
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
    status_emitted: bool,
}

impl NotificationEvent {
    /// Construct an unrouted notification with no optional routing metadata.
    pub fn new(kind: NotificationKind, session_key: impl Into<String>) -> Self {
        Self {
            identity: Arc::new(()),
            kind,
            session_key: session_key.into(),
            origin_ui_session_id: None,
            owner_task_id: None,
            process_session_id: None,
            payload: String::new(),
            restored: false,
            startup_replay: false,
            consumed: false,
            status_emitted: false,
        }
    }

    /// Whether the status representation of this event was already emitted.
    pub fn status_emitted(&self) -> bool {
        self.status_emitted
    }

    fn identity_id(&self) -> usize {
        Arc::as_ptr(&self.identity) as usize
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
            || !self.session_key.is_empty()
    }

    fn is_parkable(&self) -> bool {
        !(self.kind == NotificationKind::AsyncDelegation && self.restored)
    }

    fn needs_routing_while_busy(&self, waiting: bool) -> bool {
        !waiting
            && (!self.status_emitted
                || (self.kind == NotificationKind::Completion && self.consumed))
    }
}

impl PartialEq for NotificationEvent {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.session_key == other.session_key
            && self.origin_ui_session_id == other.origin_ui_session_id
            && self.owner_task_id == other.owner_task_id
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

    /// Seed the superseded keys this tab compressed away from, oldest first.
    ///
    /// Empty and repeated keys are ignored, and only the most recent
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
    /// cannot answer. Adopting the current key again changes nothing.
    pub fn adopt_continuation_key(&mut self, new_key: impl Into<String>) {
        let new_key = new_key.into();
        if new_key == self.session_key {
            return;
        }
        let previous = std::mem::replace(&mut self.session_key, new_key);
        self.remember_rotated_key(previous);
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
    pub fn is_busy(&self) -> bool {
        self.running || self.turn_cancel_requested
    }

    /// Whether a durable replay has a real consumer that can display its turn.
    pub fn has_live_transport(&self) -> bool {
        self.live_transport
    }

    fn matches_key(&self, key: &str) -> bool {
        self.session_key == key || self.lookup_key() == key
    }

    fn remember_rotated_key(&mut self, key: String) {
        if key.is_empty() || self.rotated_away_from(key.as_str()) {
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
#[derive(Debug)]
pub struct NotificationPoller {
    session_id: String,
    foreign: PassedVerdicts,
    waiting: PassedVerdicts,
}

impl NotificationPoller {
    /// Create independent verdict caches for one live session poller.
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            foreign: PassedVerdicts::default(),
            waiting: PassedVerdicts::default(),
        }
    }

    /// Live session identity judged by this poller.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Number of event objects currently retained by both verdict caches.
    pub fn cached_verdicts(&self) -> usize {
        self.foreign.len().saturating_add(self.waiting.len())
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

#[derive(Clone, Debug)]
struct Verdict {
    event: NotificationEvent,
    deadline: Duration,
}

#[derive(Debug, Default)]
struct PassedVerdicts {
    scope: Option<OwnershipScope>,
    verdicts: BTreeMap<usize, Verdict>,
}

impl PassedVerdicts {
    fn refresh(&mut self, scope: &OwnershipScope) {
        if self.scope.as_ref() != Some(scope) {
            self.scope = Some(scope.clone());
            self.verdicts.clear();
        }
    }

    fn prune(&mut self, now: Duration) {
        self.verdicts.retain(|_, verdict| verdict.deadline > now);
    }

    fn add(&mut self, event: &NotificationEvent, now: Duration, retry: bool) -> bool {
        self.prune(now);
        let identity = event.identity_id();
        if !self.verdicts.contains_key(&identity) && self.len() >= MAX_VERDICT_CACHE_ENTRIES {
            return false;
        }
        let lifetime = if retry { RETRY } else { RECHECK };
        self.verdicts.insert(
            identity,
            Verdict {
                event: event.clone(),
                deadline: now.saturating_add(lifetime),
            },
        );
        true
    }

    fn contains(&self, event: &NotificationEvent, now: Duration) -> bool {
        self.verdicts
            .get(&event.identity_id())
            .is_some_and(|verdict| {
                verdict.event.identity_id() == event.identity_id() && verdict.deadline > now
            })
    }

    fn has_unexpired(&self, now: Duration) -> bool {
        self.verdicts.values().any(|verdict| verdict.deadline > now)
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
            let opened = self.provider.open(session)?;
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

#[derive(Debug, Default)]
struct ParkChange {
    admitted: bool,
    displaced: Vec<NotificationEvent>,
    expired: Vec<NotificationEvent>,
}

#[derive(Debug)]
struct HeldEvent {
    owner: String,
    count: usize,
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
    queue_holds: BTreeMap<usize, HeldEvent>,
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
            queue_holds: BTreeMap::new(),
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
    /// changed.
    pub fn adopt_continuation_key(&mut self, session_id: &str, new_key: impl Into<String>) -> bool {
        let new_key = new_key.into();
        let Some(session) = self.sessions.get_mut(session_id) else {
            return false;
        };
        if session.session_key == new_key {
            return false;
        }
        session.adopt_continuation_key(new_key);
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

    /// Number of distinct raw session keys currently retained in the park.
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
                if poller.foreign.contains(event, now) {
                    continue;
                }
                resolve.failed = false;
                if session_owns_notification(sessions, &session, event, &mut resolve) {
                    claimed.insert(event.identity_id());
                } else {
                    let retry = resolve.failed;
                    let _cached = poller.foreign.add(event, now, retry);
                }
            }
        }
        self.parked
            .retain(|entry| !claimed.contains(&entry.event.identity_id()));
        let mut ready: Vec<_> = park_snapshot
            .into_iter()
            .filter(|event| claimed.contains(&event.identity_id()))
            .collect();

        let mut mine = BTreeSet::new();
        {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::judging(self.provider.as_ref());
            for event in &self.queue {
                if poller.foreign.contains(event, now) {
                    continue;
                }
                if poller.waiting.contains(event, now) {
                    mine.insert(event.identity_id());
                    continue;
                }
                resolve.failed = false;
                if notification_belongs_elsewhere(sessions, &session, event, &mut resolve) {
                    let retry = resolve.failed;
                    let _cached = poller.foreign.add(event, now, retry);
                } else {
                    mine.insert(event.identity_id());
                }
            }
        }

        let needs_routing = self.queue.iter().any(|event| {
            mine.contains(&event.identity_id())
                && event.needs_routing_while_busy(poller.waiting.contains(event, now))
        });
        if !session.is_busy() || needs_routing {
            let queued = self.take_queued(&mine);
            ready.extend(queued);
        } else {
            for event in &self.queue {
                if mine.contains(&event.identity_id()) {
                    let _cached = poller.waiting.add(event, now, false);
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
    pub fn route_ready(
        &mut self,
        session_id: &str,
        events: Vec<NotificationEvent>,
    ) -> RoutingOutcome {
        let now = self.clock.monotonic();
        let mut actions = Vec::with_capacity(events.len());
        if let Some(session) = self.sessions.get(session_id).cloned() {
            let sessions = &self.sessions;
            let mut resolve = LineagePass::routing(self.provider.as_ref());
            for mut event in events {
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
                        event.status_emitted = true;
                        if session.is_busy() {
                            RouteAction::Requeue
                        } else {
                            RouteAction::Deliver
                        }
                    };
                actions.push((event, action));
            }
        } else {
            actions.extend(events.into_iter().map(|event| {
                let action = if event.requires_owner() {
                    RouteAction::Park
                } else {
                    RouteAction::Requeue
                };
                (event, action)
            }));
        }

        let mut outcome = RoutingOutcome::default();
        for (event, action) in actions {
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
            self.release_queue_hold(&event);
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

    fn take_queued(&mut self, wanted: &BTreeSet<usize>) -> Vec<NotificationEvent> {
        let mut events = Vec::new();
        for index in (0..self.queue.len()).rev() {
            let selected = self
                .queue
                .get(index)
                .is_some_and(|event| wanted.contains(&event.identity_id()));
            if selected && let Some(event) = self.queue.remove(index) {
                self.hold_queue_event(&event);
                events.push(event);
            }
        }
        events.reverse();
        events
    }

    fn hold_queue_event(&mut self, event: &NotificationEvent) {
        let Some(owner) = event
            .owner_task_id
            .as_deref()
            .filter(|owner| !owner.is_empty())
        else {
            return;
        };
        let identity = event.identity_id();
        let hold = self
            .queue_holds
            .entry(identity)
            .or_insert_with(|| HeldEvent {
                owner: owner.to_owned(),
                count: 0,
            });
        hold.count = hold.count.saturating_add(1);
        let count = self.in_flight.entry(owner.to_owned()).or_insert(0);
        *count = count.saturating_add(1);
    }

    fn release_queue_hold(&mut self, event: &NotificationEvent) {
        let identity = event.identity_id();
        let Some(owner) = self
            .queue_holds
            .get(&identity)
            .map(|hold| hold.owner.clone())
        else {
            return;
        };
        let remove = self.queue_holds.get_mut(&identity).is_some_and(|hold| {
            hold.count = hold.count.saturating_sub(1);
            hold.count == 0
        });
        if remove {
            self.queue_holds.remove(&identity);
        }
        let remove_owner = self.in_flight.get_mut(&owner).is_some_and(|count| {
            *count = count.saturating_sub(1);
            *count == 0
        });
        if remove_owner {
            self.in_flight.remove(&owner);
        }
    }

    fn parked_key_set(&self) -> BTreeSet<&str> {
        self.parked
            .iter()
            .map(|entry| entry.event.session_key.as_str())
            .collect()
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

        let key = event.session_key.as_str();
        let key_full = self
            .parked
            .iter()
            .filter(|entry| entry.event.session_key == key)
            .count()
            >= MAX_PARKED_PER_KEY;
        let keys = self.parked_key_set();
        let distinct_keys_at_cap = !keys.contains(key) && keys.len() >= MAX_PARKED_KEYS;
        let total_full = self.parked.len() >= MAX_PARKED_EVENTS;
        if key_full || distinct_keys_at_cap || total_full {
            if event.is_progress() {
                return change;
            }
            let same_owner: Vec<usize> = self
                .parked
                .iter()
                .enumerate()
                .filter(|(_, entry)| entry.event.is_progress() && entry.event.session_key == key)
                .map(|(index, _)| index)
                .collect();
            let candidates = if key_full || !same_owner.is_empty() {
                same_owner
            } else {
                self.parked
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| entry.event.is_progress())
                    .map(|(index, _)| index)
                    .collect()
            };
            let victim = candidates.into_iter().find(|index| {
                if !distinct_keys_at_cap {
                    return true;
                }
                self.parked.get(*index).is_some_and(|entry| {
                    let victim_key = entry.event.session_key.as_str();
                    self.parked
                        .iter()
                        .filter(|other| other.event.session_key == victim_key)
                        .count()
                        == 1
                })
            });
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
    if event.origin_ui_session_id.as_deref() == Some(session.id.as_str()) {
        return true;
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::too_many_lines)]
mod tests {
    use std::sync::Mutex;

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
        let outcome = router.route_ready("owner", ready);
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
        let parked = router.route_ready("reader", events.clone());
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
        router.enqueue(completion("parent", 7)).unwrap();
        let mut owner = NotificationPoller::new("owner");

        let first = router.poll(&mut owner).ready;
        assert_eq!(first.len(), 1);
        let outcome = router.route_ready("owner", first);
        assert_eq!(outcome.requeued.len(), 1);
        assert!(outcome.requeued[0].status_emitted());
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
        assert_eq!(router.route_ready("owner", ready).routed.len(), 1);
        assert_eq!(router.queued_len(), 0);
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
                .all(|verdict| verdict.deadline == RETRY)
        );
        stores.break_session("owner", false);
        clock.advance(RETRY);
        let ready = router.poll(&mut owner).ready;
        assert_eq!(ready.len(), 30);
        assert_eq!(stores.open_count("mine"), 3);
        assert_eq!(router.route_ready("owner", ready).routed.len(), 30);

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

            let outcome = router.route_ready("owner", ready);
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

        let outcome = router.route_ready("reader", ready);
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
        for key in 0..MAX_PARKED_KEYS {
            let mut event = NotificationEvent::new(NotificationKind::Heartbeat, key.to_string());
            event.payload = key.to_string();
            assert!(router.park_at(event, Duration::ZERO).admitted);
        }
        let result = router.park_at(completion("new-result-key", 100), Duration::ZERO);
        assert!(result.admitted);
        assert_eq!(result.displaced.len(), 1);
        assert_eq!(router.parked_key_count(), MAX_PARKED_KEYS);
        assert_eq!(router.parked_len(), MAX_PARKED_KEYS);
        let progress = NotificationEvent::new(NotificationKind::Heartbeat, "another-new-key");
        assert!(!router.park_at(progress, Duration::ZERO).admitted);
    }

    #[test]
    fn parked_total_key_and_entry_caps_reject_excess_results() {
        let (mut router, _stores, _clock) = fixture();
        for key in 0..MAX_PARKED_KEYS {
            for event in completions(&key.to_string(), MAX_PARKED_PER_KEY) {
                assert!(router.park_at(event, Duration::ZERO).admitted);
            }
        }
        assert_eq!(router.parked_len(), MAX_PARKED_EVENTS);
        assert_eq!(router.parked_key_count(), MAX_PARKED_KEYS);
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
            assert!(verdicts.add(&event, Duration::ZERO, false));
        }
        assert!(!verdicts.add(
            &completion("key", MAX_VERDICT_CACHE_ENTRIES + 1),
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
        let mut replay = NotificationEvent::new(NotificationKind::AsyncDelegation, "chat");
        replay.origin_ui_session_id = Some("owner".to_owned());
        replay.startup_replay = true;
        replay.restored = true;
        let outcome = router.route_ready("owner", vec![replay]);
        assert_eq!(outcome.parked.len(), 0);
        assert_eq!(outcome.dropped.len(), 1);
        assert_eq!(router.parked_len(), 0);

        assert!(router.set_live_transport("owner", true));
        let mut live = NotificationEvent::new(NotificationKind::AsyncDelegation, "chat");
        live.origin_ui_session_id = Some("owner".to_owned());
        live.startup_replay = true;
        let outcome = router.route_ready("owner", vec![live]);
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
        assert_eq!(router.route_ready("owner", ready).routed.len(), 1);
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
            let handed_back = router.route_ready("stale", burst.clone());
            assert_eq!(handed_back.routed.len(), 0);
            assert_eq!(handed_back.requeued, burst);
            assert_eq!(handed_back.parked.len(), 0);
            assert_eq!(handed_back.dropped.len(), 0);

            assert_eq!(router.route_ready("owner", burst.clone()).routed, burst);
            assert_eq!(
                router.route_ready("chat", vec![chat.clone()]).routed,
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

        let outcome = router.route_ready("stale", vec![event.clone()]);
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
        assert_eq!(router.route_ready("chat", ready).routed, [event]);
        assert_eq!(router.parked_len(), 0);
    }

    #[test]
    fn tip_claims_parked_results_of_its_rotated_key_while_the_store_is_unreadable() {
        let (mut router, stores, _clock) = fixture();
        stores.set_lineage("work", "parent", "tip");
        router.open_session(LiveSession::new("stranger", "work", "stranger"));
        let parked = completions("parent", MAX_PARKED_PER_KEY);
        let outcome = router.route_ready("stranger", parked.clone());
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
            .with_rotated_from(["", "parent", "parent", "older"]);
        assert_eq!(seeded.rotated_from.len(), 2);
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
}
