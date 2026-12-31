//! Bounded per-session ring of sequenced live gateway events.
//!
//! The gateway records every per-session live event it dispatches on a
//! WebSocket (`message.delta`, `turn.finishing`, `message.complete`, ...) in
//! one bounded ring keyed by session id. The recorded sequence uses a
//! generationed `live-{session_id}-{generation}` replay epoch, distinct from
//! transcript `e-{session_id}` cursors, so a client that misses a frame can
//! replay exactly what the live stream carried:
//!
//! - `record` assigns the next per-session sequence and keeps the ring bounded
//!   per session and across sessions.
//! - `events_since` answers a replay read from memory, reporting cleanly when
//!   the requested cursor predates the ring floor (ring overflow) instead of
//!   silently skipping the hole.
//! - The open-socket catch-up reads the same ring: a hole the ring still
//!   covers is filled from it, and only a genuinely unfillable hole (ring
//!   overflow or an epoch the ring does not name) falls back to the
//!   `session.replay_gap` full-refresh notice.

#![forbid(unsafe_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use serde_json::Value;

/// Events one session's ring retains behind its latest sequence.
pub const MAX_SESSION_RING_EVENTS: usize = 512;

/// Sessions whose rings the gateway retains at once.
const MAX_TRACKED_SESSIONS: usize = 512;

/// The live replay epoch for one session generation.
///
/// Transcript cursors keep their `e-{session_id}` namespace. Live cursors use
/// this distinct generationed namespace, which changes after ring eviction.
#[must_use]
pub fn replay_epoch_for(session_id: &str, generation: u64) -> String {
    format!("live-{session_id}-{generation}")
}

/// One sequenced live event recorded for a session.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedEvent {
    /// Wire event type (`message.delta`, `turn.finishing`, ...).
    pub event_type: String,
    /// Per-session canonical sequence number.
    pub seq: i64,
    /// Replay epoch the sequence belongs to.
    pub replay_epoch: String,
    /// Event payload.
    pub payload: Value,
}

/// Answer to one replay read against the ring.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionRingPage {
    /// Recorded events after the requested cursor, in sequence order.
    pub events: Vec<RecordedEvent>,
    /// The ring's latest sequence, when the session has recorded any event.
    pub latest_seq: Option<i64>,
    /// Replay epoch the sequences belong to.
    pub replay_epoch: String,
    /// The requested cursor predates the ring floor: the hole between the
    /// cursor and the retained window cannot be filled from memory.
    pub truncated: bool,
}

#[derive(Debug, Default)]
struct SessionRing {
    generation: u64,
    next_seq: i64,
    events: VecDeque<RecordedEvent>,
}

impl SessionRing {
    fn replay_epoch(&self, session_id: &str) -> String {
        replay_epoch_for(session_id, self.generation)
    }

    fn record(&mut self, event_type: &str, payload: Value, replay_epoch: &str) -> i64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.events.push_back(RecordedEvent {
            event_type: event_type.to_owned(),
            seq,
            replay_epoch: replay_epoch.to_owned(),
            payload,
        });
        while self.events.len() > MAX_SESSION_RING_EVENTS {
            self.events.pop_front();
        }
        seq
    }

    fn floor(&self) -> Option<i64> {
        self.events.front().map(|event| event.seq)
    }
}

/// Bounded per-session ring of sequenced live events.
///
/// One gateway process owns one ring: every live WebSocket notification and
/// every `session.events.since` read resolves against the same sequences.
#[derive(Debug, Default)]
pub struct SessionEventRing {
    sessions: Mutex<HashMap<String, SessionRing>>,
    /// Insertion order of the tracked sessions, so the oldest ring is evicted
    /// when the tracker cap is exceeded.
    order: Mutex<VecDeque<String>>,
    next_generation: AtomicU64,
}

impl SessionEventRing {
    /// Construct an empty ring.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock_sessions(&self) -> MutexGuard<'_, HashMap<String, SessionRing>> {
        match self.sessions.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn lock_order(&self) -> MutexGuard<'_, VecDeque<String>> {
        match self.order.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record one live event, assigning its per-session sequence.
    ///
    /// Returns the assigned sequence and the replay epoch it belongs to. The
    /// per-session ring stays bounded to [`MAX_SESSION_RING_EVENTS`], and the
    /// number of tracked sessions stays bounded by evicting the oldest ring.
    pub fn record(&self, session_id: &str, event_type: &str, payload: Value) -> (i64, String) {
        let mut sessions = self.lock_sessions();
        if !sessions.contains_key(session_id) {
            let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
            let mut order = self.lock_order();
            while sessions.len() >= MAX_TRACKED_SESSIONS {
                let Some(victim) = order.pop_front() else {
                    break;
                };
                sessions.remove(&victim);
            }
            sessions.insert(
                session_id.to_owned(),
                SessionRing {
                    generation,
                    next_seq: 1,
                    events: VecDeque::new(),
                },
            );
            order.push_back(session_id.to_owned());
        }
        let ring = sessions.entry(session_id.to_owned()).or_default();
        let epoch = ring.replay_epoch(session_id);
        let seq = ring.record(event_type, payload, &epoch);
        (seq, epoch)
    }

    /// Read the ring after `after_seq`.
    ///
    /// `None` reads the whole retained window. `truncated` reports that the
    /// requested cursor predates the ring floor or runs ahead of the latest
    /// recorded sequence: the events between the cursor and the window were
    /// dropped by the bound, or the cursor names a sequence this ring never
    /// issued, so the hole cannot be filled from memory. An unknown session
    /// reads as an empty page with no latest sequence.
    #[must_use]
    pub fn events_since(&self, session_id: &str, after_seq: Option<i64>) -> SessionRingPage {
        let sessions = self.lock_sessions();
        let Some(ring) = sessions.get(session_id) else {
            return SessionRingPage {
                events: Vec::new(),
                latest_seq: None,
                replay_epoch: replay_epoch_for(session_id, 0),
                truncated: false,
            };
        };
        let floor = ring.floor();
        let latest_seq = ring.events.back().map(|event| event.seq);
        let truncated = matches!(
            (after_seq, floor),
            (Some(cursor), Some(floor)) if cursor < floor.saturating_sub(1)
        ) || matches!(
            (after_seq, latest_seq),
            (Some(cursor), Some(latest)) if cursor > latest
        );
        // A truncated read has an unfillable hole between the cursor and the
        // retained window, so no partial window is offered: the client
        // refreshes instead of adopting a broken cursor.
        let events = if truncated {
            Vec::new()
        } else {
            ring.events
                .iter()
                .filter(|event| after_seq.is_none_or(|cursor| event.seq > cursor))
                .cloned()
                .collect()
        };
        SessionRingPage {
            events,
            latest_seq,
            replay_epoch: ring.replay_epoch(session_id),
            truncated,
        }
    }
}

static SHARED_RING: LazyLock<Arc<SessionEventRing>> =
    LazyLock::new(|| Arc::new(SessionEventRing::new()));

/// The gateway process's shared ring.
///
/// Every runtime handle, live WebSocket notification, and replay read in this
/// process resolves against this one instance, so the sequences a client
/// tracks on the live stream are the sequences a replay read returns.
#[must_use]
pub fn shared() -> Arc<SessionEventRing> {
    Arc::clone(&SHARED_RING)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn record_assigns_one_sequence_namespace_across_sessions() {
        let ring = SessionEventRing::new();
        let (first, epoch) = ring.record("s1", "message.delta", json!({"text": "a"}));
        let (second, _) = ring.record("s1", "message.delta", json!({"text": "b"}));
        let (other, other_epoch) = ring.record("s2", "turn.finishing", json!({}));
        assert_eq!((first, second), (1, 2));
        assert_eq!(other, 1, "each session counts its own stream");
        assert!(epoch.starts_with("live-s1-"), "{epoch}");
        assert!(other_epoch.starts_with("live-s2-"), "{other_epoch}");
        assert_ne!(epoch, other_epoch);
    }

    #[test]
    fn events_since_reads_the_retained_window_and_reports_truncation() {
        let ring = SessionEventRing::new();
        let (_, epoch) = ring.record("s1", "message.delta", json!({"n": 1}));
        for index in 2..=4 {
            ring.record("s1", "message.delta", json!({"n": index}));
        }
        let page = ring.events_since("s1", Some(2));
        assert_eq!(
            page.events
                .iter()
                .map(|event| event.seq)
                .collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert_eq!(page.latest_seq, Some(4));
        assert_eq!(page.replay_epoch, epoch);
        assert!(!page.truncated);

        let page = ring.events_since("s1", Some(0));
        assert_eq!(page.events.len(), 4);
        assert!(!page.truncated, "the floor itself still covers the hole");

        let bounded = SessionEventRing::new();
        for index in 1..=(i64::try_from(MAX_SESSION_RING_EVENTS).unwrap() + 2) {
            bounded.record("s1", "message.delta", json!({"n": index}));
        }
        let page = bounded.events_since("s1", Some(1));
        assert!(page.truncated, "sequence 2 was dropped by the bound");
        assert!(page.events.is_empty());

        let unknown = ring.events_since("missing", Some(3));
        assert!(unknown.events.is_empty());
        assert_eq!(unknown.latest_seq, None);
        assert_eq!(unknown.replay_epoch, "live-missing-0");
        assert!(!unknown.truncated);
    }

    #[test]
    fn a_cursor_ahead_of_the_latest_sequence_reads_an_empty_truncated_page() {
        let ring = SessionEventRing::new();
        ring.record("s1", "message.delta", json!({"n": 1}));
        let (latest, _) = ring.record("s1", "message.delta", json!({"n": 2}));
        let page = ring.events_since("s1", Some(latest + 5));
        assert!(page.events.is_empty());
        assert!(page.truncated);
        assert_eq!(page.latest_seq, Some(latest));
    }

    #[test]
    fn eviction_recreates_a_session_with_a_fresh_epoch_and_bounded_order() {
        let ring = SessionEventRing::new();
        let (_, stale_epoch) = ring.record("session-0", "message.delta", json!({}));
        for index in 1..=MAX_TRACKED_SESSIONS {
            ring.record(
                format!("session-{index}").as_str(),
                "message.delta",
                json!({}),
            );
        }
        assert_eq!(ring.lock_sessions().len(), MAX_TRACKED_SESSIONS);
        assert_eq!(ring.lock_order().len(), MAX_TRACKED_SESSIONS);
        let (seq, fresh_epoch) = ring.record("session-0", "message.delta", json!({}));
        assert_eq!(seq, 1);
        assert_ne!(fresh_epoch, stale_epoch);
        assert_eq!(ring.lock_sessions().len(), MAX_TRACKED_SESSIONS);
        assert_eq!(ring.lock_order().len(), MAX_TRACKED_SESSIONS);
        assert_eq!(
            ring.lock_order().back().map(String::as_str),
            Some("session-0")
        );
    }

    #[test]
    fn the_shared_ring_is_one_process_wide_instance() {
        let ring = shared();
        let (seq, epoch) = ring.record("shared-ring-probe", "message.delta", json!({}));
        assert!(epoch.starts_with("live-shared-ring-probe-"));
        let again = shared();
        let page = again.events_since("shared-ring-probe", Some(seq - 1));
        assert_eq!(page.latest_seq, Some(seq));
        assert_eq!(page.replay_epoch, epoch);
        assert!(!page.truncated);
    }
}
