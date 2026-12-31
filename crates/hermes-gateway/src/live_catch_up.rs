//! Open-socket missed-frame catch-up for one session's live event stream.
//!
//! Ports the client-side replay logic added to upstream
//! `apps/shared/src/json-rpc-gateway.ts` and `json-rpc-channel.ts`:
//!
//! - A live frame that skips past the session's cursor opens a per-session
//!   read (`session.events.since`) while the WebSocket stays open.
//! - Only that session's live frames park behind the read; other sessions keep
//!   streaming.
//! - At most [`LIVE_CATCH_UP_READS`] reads chase one hole; a still-open hole
//!   is named as a `session.replay_gap` event, never silently skipped.
//! - An attach snapshot the caller actually showed covers the frames up to its
//!   sequence, and those covered frames are not replayed.
//! - Reconnect replay holds and live catch-up holds stay distinct, and an
//!   already-delivered server request is not asked again while its session is
//!   being read on an open connection.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

/// Reads one live catch-up spends on a hole before naming a replay gap.
pub const LIVE_CATCH_UP_READS: usize = 2;

/// Event type dispatched when a still-open hole cannot be filled.
pub const REPLAY_GAP_EVENT_TYPE: &str = "session.replay_gap";

/// One session event frame carried by the live stream or replay read.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveEvent {
    /// Wire event type (`message.delta`, `session.replay_gap`, ...).
    pub event_type: String,
    /// Session this event belongs to.
    pub session_id: String,
    /// Per-session canonical sequence number, when numbered.
    pub seq: Option<i64>,
    /// Replay epoch the sequence belongs to.
    pub replay_epoch: Option<String>,
    /// Event payload.
    pub payload: Value,
}

impl LiveEvent {
    /// Construct one numbered live event.
    #[must_use]
    pub fn delta(session_id: &str, seq: i64, replay_epoch: &str) -> Self {
        Self {
            event_type: "message.delta".to_owned(),
            session_id: session_id.to_owned(),
            seq: Some(seq),
            replay_epoch: Some(replay_epoch.to_owned()),
            payload: Map::new().into(),
        }
    }

    /// Construct the synthetic `session.replay_gap` event.
    #[must_use]
    pub fn replay_gap(session_id: &str, replay_epoch: Option<&str>) -> Self {
        let mut payload = Map::new();
        payload.insert(
            "replay_epoch".to_owned(),
            replay_epoch.map_or(Value::Null, |epoch| Value::String(epoch.to_owned())),
        );
        Self {
            event_type: REPLAY_GAP_EVENT_TYPE.to_owned(),
            session_id: session_id.to_owned(),
            seq: None,
            replay_epoch: replay_epoch.map(str::to_owned),
            payload: Value::Object(payload),
        }
    }
}

/// Answer to one `session.events.since` read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionReplayAnswer {
    /// Numbered events the owner returned.
    pub events: Vec<LiveEvent>,
    /// Owner's latest sequence at answer time.
    pub latest_seq: Option<i64>,
    /// Owner's replay epoch.
    pub replay_epoch: Option<String>,
    /// Still-open server requests for the session.
    pub open_requests: Vec<Value>,
    /// JSON-RPC error code when the read failed.
    pub error_code: Option<i64>,
    /// Whether the owner answered `snapshot_required`.
    pub snapshot_required: bool,
}

impl SessionReplayAnswer {
    /// Construct a successful answer from numbered events.
    #[must_use]
    pub fn answered(session_id: &str, sequences: &[i64], latest_seq: i64) -> Self {
        let epoch = format!("live-{session_id}-1");
        Self {
            events: sequences
                .iter()
                .map(|seq| LiveEvent::delta(session_id, *seq, epoch.as_str()))
                .collect(),
            latest_seq: Some(latest_seq),
            replay_epoch: Some(epoch),
            open_requests: Vec::new(),
            error_code: None,
            snapshot_required: false,
        }
    }

    /// Construct a failed read answer.
    #[must_use]
    pub fn error(code: i64) -> Self {
        Self {
            error_code: Some(code),
            ..Self::default()
        }
    }
}

/// One `session.events.since` request the transport must send.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayReadRequest {
    /// Session being caught up.
    pub session_id: String,
    /// Cursor the owner should replay after.
    pub last_seen: i64,
    /// Replay epoch the cursor belongs to.
    pub replay_epoch: Option<String>,
    /// Replay generation that owns the read.
    pub generation: u64,
}

/// Events and server requests produced by applying one replay answer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveReadOutcome {
    /// Events to dispatch in order.
    pub events: Vec<LiveEvent>,
    /// Open server requests that must be delivered (already-delivered requests
    /// on the live-read session are filtered out).
    pub open_requests: Vec<Value>,
}

/// A snapshot cursor the caller has already shown to the user.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotCursor {
    epoch: String,
    seq: i64,
}

/// One session's parked frames and catch-up state.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Default)]
struct ReplayHold {
    events: Vec<LiveEvent>,
    live: bool,
    reads_issued: usize,
    in_flight: bool,
    retire_after_flush: bool,
    /// The hold opened on a replay-epoch change, so one `session.replay_gap`
    /// must be emitted before the recovered new-epoch events.
    prepend_epoch_gap: bool,
}

/// Client-side live catch-up state for an open JSON-RPC socket.
#[derive(Debug, Clone)]
pub struct LiveCatchUpClient {
    catch_up_live_gaps: bool,
    last_seen_seq: BTreeMap<String, i64>,
    snapshot_seq: BTreeMap<String, SnapshotCursor>,
    replay_epoch_by_session: BTreeMap<String, String>,
    replay_hold: BTreeMap<String, ReplayHold>,
    replay_generation: u64,
    live_reads: BTreeSet<String>,
    delivered_requests: BTreeSet<String>,
}

impl Default for LiveCatchUpClient {
    fn default() -> Self {
        Self::new(false)
    }
}

impl LiveCatchUpClient {
    /// Construct a client, enabling live gap catch-up when requested.
    ///
    /// This mirrors the upstream `catchUpLiveGaps` option, which is off by
    /// default.
    #[must_use]
    pub fn new(catch_up_live_gaps: bool) -> Self {
        Self {
            catch_up_live_gaps,
            last_seen_seq: BTreeMap::new(),
            snapshot_seq: BTreeMap::new(),
            replay_epoch_by_session: BTreeMap::new(),
            replay_hold: BTreeMap::new(),
            replay_generation: 0,
            live_reads: BTreeSet::new(),
            delivered_requests: BTreeSet::new(),
        }
    }

    /// Whether open-socket gap catch-up is enabled.
    #[must_use]
    pub const fn catch_up_live_gaps(&self) -> bool {
        self.catch_up_live_gaps
    }

    /// The current replay generation.
    #[must_use]
    pub const fn replay_generation(&self) -> u64 {
        self.replay_generation
    }

    /// Sessions currently read on an open connection (`liveReads`).
    #[must_use]
    pub fn live_reads(&self) -> &BTreeSet<String> {
        &self.live_reads
    }

    /// Record that the caller displayed an attach snapshot reaching `seq`.
    ///
    /// The cursor itself never skips events; this only suppresses the frames
    /// covered by the shown snapshot during catch-up.
    pub fn note_snapshot_shown(&mut self, session_id: &str, replay_epoch: &str, seq: i64) {
        if self.last_seen_seq.contains_key(session_id) {
            self.snapshot_seq.insert(
                session_id.to_owned(),
                SnapshotCursor {
                    epoch: replay_epoch.to_owned(),
                    seq,
                },
            );
        }
    }

    /// Record that a request id was already handed to the UI.
    pub fn note_delivered_request(&mut self, request_id: &str) {
        self.delivered_requests.insert(request_id.to_owned());
    }

    /// Session ids held for reconnect replay, excluding live catch-up holds.
    #[must_use]
    pub fn reconnect_holds(&self) -> Vec<String> {
        self.replay_hold
            .iter()
            .filter(|(_, hold)| !hold.live)
            .map(|(session_id, _)| session_id.clone())
            .collect()
    }

    /// Register a non-live reconnect hold for one session (used before replay
    /// answers arrive).
    pub fn register_reconnect_hold(&mut self, session_id: &str) {
        self.replay_hold
            .entry(session_id.to_owned())
            .or_insert_with(|| ReplayHold {
                live: false,
                ..ReplayHold::default()
            });
    }

    /// Feed one live event to the client.
    ///
    /// A frame for a session already held behind a read (reconnect or live)
    /// parks on that hold. Otherwise a frame that skips past the session's
    /// cursor starts a live catch-up read and is not dispatched yet; every
    /// other frame dispatches immediately.
    pub fn handle_event(&mut self, event: LiveEvent) -> Vec<LiveEvent> {
        if event.session_id.is_empty() {
            return vec![event];
        }
        if let Some(hold) = self.replay_hold.get_mut(&event.session_id) {
            push_unique_event(&mut hold.events, event);
            return Vec::new();
        }
        let epoch_changed = event.seq.is_some()
            && event.replay_epoch.as_deref().is_some_and(|epoch| {
                self.replay_epoch_by_session
                    .get(&event.session_id)
                    .is_some_and(|current| current != epoch)
            });
        if epoch_changed {
            self.last_seen_seq.remove(&event.session_id);
            self.snapshot_seq.remove(&event.session_id);
        }
        if epoch_changed && self.catch_up_live_gaps {
            // The prior epoch's cursor was evicted, so its frames are gone:
            // adopt the new epoch immediately and never continue as if the
            // stream were uninterrupted.
            self.adopt_session_replay_epoch(&event.session_id, event.replay_epoch.as_deref());
            if event.seq.is_some_and(|seq| seq > 1) {
                let session_id = event.session_id.clone();
                self.start_live_hold(&session_id, event, true);
                return Vec::new();
            }
            self.record_seq(&event);
            let gap = LiveEvent::replay_gap(&event.session_id, event.replay_epoch.as_deref());
            return vec![gap, event];
        }
        if let Some(seq) = event.seq
            && self.opens_live_gap(&event.session_id, seq, event.replay_epoch.as_deref())
        {
            let session_id = event.session_id.clone();
            self.start_live_hold(&session_id, event, false);
            return Vec::new();
        }
        self.adopt_session_replay_epoch(&event.session_id, event.replay_epoch.as_deref());
        self.record_seq(&event);
        vec![event]
    }

    /// Ask one session's owner for whatever it numbered past the cursor.
    ///
    /// Returns `true` when a live catch-up hold was opened; `false` when the
    /// session is unknown or already held.
    pub fn catch_up_session(&mut self, session_id: &str) -> bool {
        let known = self.live_cursor(session_id).is_some()
            && self.replay_epoch_by_session.contains_key(session_id);
        if !known || self.replay_hold.contains_key(session_id) {
            return false;
        }
        self.replay_hold.insert(
            session_id.to_owned(),
            ReplayHold {
                live: true,
                ..ReplayHold::default()
            },
        );
        self.live_reads.insert(session_id.to_owned());
        true
    }

    /// The next `session.events.since` request to send, if any.
    pub fn next_replay_request(&mut self) -> Option<ReplayReadRequest> {
        let live_sessions: Vec<String> = self
            .replay_hold
            .iter()
            .filter(|(_, hold)| hold.live)
            .map(|(session_id, _)| session_id.clone())
            .collect();
        for session_id in live_sessions {
            let (in_flight, reads_issued) = self
                .replay_hold
                .get(&session_id)
                .map_or((false, 0), |hold| (hold.in_flight, hold.reads_issued));
            if in_flight || reads_issued >= LIVE_CATCH_UP_READS {
                continue;
            }
            if reads_issued > 0 && !self.held_hole(&session_id) {
                continue;
            }
            let last_seen = self.live_cursor(&session_id).unwrap_or(0);
            let replay_epoch = self.replay_epoch_by_session.get(&session_id).cloned();
            if let Some(hold) = self.replay_hold.get_mut(&session_id) {
                hold.in_flight = true;
                hold.reads_issued = hold.reads_issued.saturating_add(1);
            }
            return Some(ReplayReadRequest {
                session_id,
                last_seen,
                replay_epoch,
                generation: self.replay_generation,
            });
        }
        None
    }

    /// Apply one replay answer for `session_id`.
    pub fn apply_replay_answer(
        &mut self,
        session_id: &str,
        answer: SessionReplayAnswer,
    ) -> LiveReadOutcome {
        let Some(is_live) = self.replay_hold.get(session_id).map(|hold| hold.live) else {
            return LiveReadOutcome::default();
        };
        if !is_live {
            return LiveReadOutcome::default();
        }
        let open_requests = self.deliver_open_requests(false, &answer.open_requests);
        if answer.error_code.is_none() && !answer.snapshot_required {
            if let Some(hold) = self.replay_hold.get_mut(session_id) {
                hold.in_flight = false;
                for event in answer.events {
                    push_unique_event(&mut hold.events, event);
                }
            }
        } else if let Some(hold) = self.replay_hold.get_mut(session_id) {
            hold.in_flight = false;
        }
        let reads_issued = self
            .replay_hold
            .get(session_id)
            .map_or(0, |hold| hold.reads_issued);
        let hole = self.held_hole(session_id);
        if reads_issued < LIVE_CATCH_UP_READS && hole {
            return LiveReadOutcome {
                events: Vec::new(),
                open_requests,
            };
        }
        let events = self.finish_live_hold(session_id, hole);
        LiveReadOutcome {
            events,
            open_requests,
        }
    }

    /// Deliver still-open server requests, skipping requests already handed
    /// out on this connection while its session is being live-read.
    pub fn deliver_open_requests(&mut self, authoritative: bool, requests: &[Value]) -> Vec<Value> {
        let mut delivered = Vec::new();
        for request in requests {
            let id = request.get("id").and_then(Value::as_str);
            let session_id = request
                .get("params")
                .and_then(|params| params.get("session_id"))
                .and_then(Value::as_str);
            if let Some(id) = id {
                if !authoritative
                    && self.delivered_requests.contains(id)
                    && session_id.is_some_and(|session| self.live_reads.contains(session))
                {
                    continue;
                }
                self.delivered_requests.insert(id.to_owned());
            }
            delivered.push(request.clone());
        }
        delivered
    }

    fn adopt_session_replay_epoch(&mut self, session_id: &str, epoch: Option<&str>) {
        if let Some(epoch) = epoch.map(str::trim).filter(|epoch| !epoch.is_empty()) {
            self.replay_epoch_by_session
                .insert(session_id.to_owned(), epoch.to_owned());
        }
    }

    fn record_seq(&mut self, event: &LiveEvent) {
        if event.session_id.is_empty() {
            return;
        }
        let Some(seq) = event.seq else {
            return;
        };
        let previous = self.live_cursor(&event.session_id).unwrap_or(0);
        if seq <= previous {
            return;
        }
        self.last_seen_seq.insert(event.session_id.clone(), seq);
    }

    fn live_cursor(&mut self, session_id: &str) -> Option<i64> {
        let cursor = self.last_seen_seq.get(session_id).copied();
        let snapshot = self.snapshot_seq.get(session_id).cloned();
        let (Some(cursor), Some(snapshot)) = (cursor, snapshot) else {
            return cursor;
        };
        if snapshot.seq > cursor
            && self
                .replay_epoch_by_session
                .get(session_id)
                .is_some_and(|epoch| epoch == &snapshot.epoch)
        {
            return Some(snapshot.seq);
        }
        self.snapshot_seq.remove(session_id);
        Some(cursor)
    }

    fn opens_live_gap(&mut self, session_id: &str, seq: i64, epoch: Option<&str>) -> bool {
        if !self.catch_up_live_gaps {
            return false;
        }
        let Some(epoch) = epoch.map(str::trim).filter(|epoch| !epoch.is_empty()) else {
            return false;
        };
        if self
            .replay_epoch_by_session
            .get(session_id)
            .map(String::as_str)
            != Some(epoch)
        {
            return false;
        }
        self.live_cursor(session_id)
            .is_some_and(|cursor| seq > cursor.saturating_add(1))
    }

    fn start_live_hold(&mut self, session_id: &str, event: LiveEvent, prepend_epoch_gap: bool) {
        let mut hold = ReplayHold {
            live: true,
            prepend_epoch_gap,
            ..ReplayHold::default()
        };
        hold.events.push(event);
        self.replay_hold.insert(session_id.to_owned(), hold);
        self.live_reads.insert(session_id.to_owned());
    }

    fn held_hole(&mut self, session_id: &str) -> bool {
        let Some(cursor) = self.live_cursor(session_id) else {
            return false;
        };
        let epoch = self.replay_epoch_by_session.get(session_id).cloned();
        let Some(hold) = self.replay_hold.get(session_id) else {
            return false;
        };
        if hold.retire_after_flush {
            return false;
        }
        let mut events: Vec<&LiveEvent> = hold.events.iter().collect();
        events.sort_by_key(|event| (event.seq.is_none(), event.seq.unwrap_or(0)));
        let mut probe = cursor;
        for event in events {
            let epoch_matches = epoch
                .as_deref()
                .is_some_and(|expected| event.replay_epoch.as_deref() == Some(expected));
            let seq = event.seq.unwrap_or(0);
            if !epoch_matches || seq > probe.saturating_add(1) {
                // An epoch mismatch during an active hold is a hole too: the
                // prior epoch's frames can never be replayed onto it.
                return true;
            }
            probe = probe.max(seq);
        }
        false
    }

    fn finish_live_hold(&mut self, session_id: &str, emit_gap: bool) -> Vec<LiveEvent> {
        let Some(hold) = self.replay_hold.remove(session_id) else {
            return Vec::new();
        };
        self.live_reads.remove(session_id);
        let initial_epoch = self.replay_epoch_by_session.get(session_id).cloned();
        let mut current_epoch = initial_epoch.clone();
        let mut output = Vec::new();
        let mut events = hold.events;
        events.sort_by_key(|event| {
            (
                event.replay_epoch.as_deref() != initial_epoch.as_deref(),
                event.replay_epoch.clone(),
                event.seq.is_none(),
                event.seq.unwrap_or(0),
            )
        });
        let has_newer_epoch = events.iter().any(|event| {
            event.replay_epoch.as_deref().is_some_and(|event_epoch| {
                initial_epoch
                    .as_deref()
                    .is_some_and(|current| current != event_epoch)
            })
        });
        let mut initial_gap_emitted = false;
        if hold.prepend_epoch_gap || (emit_gap && !has_newer_epoch) {
            output.push(LiveEvent::replay_gap(session_id, current_epoch.as_deref()));
            initial_gap_emitted = true;
        }
        let mut cursor = self.live_cursor(session_id).unwrap_or(0);
        for event in events {
            if let Some(seq) = event.seq
                && event.session_id == session_id
            {
                if let Some(event_epoch) = event.replay_epoch.as_deref()
                    && current_epoch
                        .as_deref()
                        .is_some_and(|current| current != event_epoch)
                {
                    current_epoch = Some(event_epoch.to_owned());
                    self.adopt_session_replay_epoch(session_id, Some(event_epoch));
                    output.push(LiveEvent::replay_gap(session_id, Some(event_epoch)));
                    cursor = 0;
                } else if emit_gap && !initial_gap_emitted && seq > cursor.saturating_add(1) {
                    output.push(LiveEvent::replay_gap(session_id, current_epoch.as_deref()));
                    initial_gap_emitted = true;
                }
                if seq <= cursor {
                    continue;
                }
                if let Some(event_epoch) = event.replay_epoch.as_deref() {
                    current_epoch = Some(event_epoch.to_owned());
                    self.adopt_session_replay_epoch(session_id, Some(event_epoch));
                }
                self.last_seen_seq.insert(session_id.to_owned(), seq);
                cursor = seq;
            }
            output.push(event);
        }
        output
    }
}

fn push_unique_event(events: &mut Vec<LiveEvent>, event: LiveEvent) {
    if let Some(seq) = event.seq
        && events.iter().any(|existing| {
            existing.seq == Some(seq)
                && existing.session_id == event.session_id
                && existing.replay_epoch == event.replay_epoch
        })
    {
        return;
    }
    events.push(event);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use serde_json::json;

    use super::*;

    fn frame(session_id: &str, seq: i64) -> LiveEvent {
        let epoch = format!("live-{session_id}-1");
        LiveEvent::delta(session_id, seq, epoch.as_str())
    }

    fn event_label(event: &LiveEvent) -> String {
        if event.event_type == REPLAY_GAP_EVENT_TYPE {
            format!("{}:gap", event.session_id)
        } else {
            format!("{}:{}", event.session_id, event.seq.unwrap_or_default())
        }
    }

    fn open(catch_up_live_gaps: bool) -> LiveCatchUpClient {
        LiveCatchUpClient::new(catch_up_live_gaps)
    }

    fn dispatch_seen(client: &mut LiveCatchUpClient, event: LiveEvent, seen: &mut Vec<String>) {
        for dispatched in client.handle_event(event) {
            seen.push(event_label(&dispatched));
        }
    }

    #[test]
    fn reads_only_the_chat_that_skipped_a_frame_and_applies_events_in_order() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("B", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        dispatch_seen(&mut client, frame("B", 2), &mut seen);
        assert_eq!(seen, ["A:1", "B:1", "B:2"]);

        let request = client.next_replay_request().unwrap();
        assert_eq!(request.session_id, "A");
        assert_eq!(request.last_seen, 1);
        assert_eq!(request.replay_epoch.as_deref(), Some("live-A-1"));
        let outcome = client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2], 3));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "B:1", "B:2", "A:2", "A:3"]);
        assert!(client.next_replay_request().is_none());
    }

    #[test]
    fn catch_up_recovers_a_lost_last_frame_and_is_quiet_when_none_was_missed() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        assert!(client.catch_up_session("A"));
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        let outcome = client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2], 2));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert!(client.catch_up_session("A"));
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 2);
        let outcome = client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[], 2));
        assert!(outcome.events.is_empty());
        assert_eq!(seen, ["A:1", "A:2"]);
        // An unknown session or an already-held one does not open a read.
        assert!(!client.catch_up_session("unknown"));
        assert!(client.catch_up_session("A"));
        assert!(!client.catch_up_session("A"));
    }

    #[test]
    fn never_skips_a_hole_silently_when_it_opens_during_a_read_or_owner_fails() {
        let mut stale = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut stale, frame("A", 1), &mut seen);
        assert!(stale.catch_up_session("A"));
        let _first_request = stale.next_replay_request().unwrap();
        dispatch_seen(&mut stale, frame("A", 3), &mut seen);
        // First answer predates the missing frame: ask again from the cursor.
        let outcome = stale.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[], 1));
        assert!(outcome.events.is_empty());
        let second = stale.next_replay_request().unwrap();
        assert_eq!(second.last_seen, 1);
        let outcome = stale.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2], 3));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:2", "A:3"]);

        let mut refused = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut refused, frame("A", 1), &mut seen);
        dispatch_seen(&mut refused, frame("A", 3), &mut seen);
        let request = refused.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        let outcome = refused.apply_replay_answer("A", SessionReplayAnswer::error(4001));
        assert!(outcome.events.is_empty());
        let request = refused.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        let outcome = refused.apply_replay_answer("A", SessionReplayAnswer::error(4001));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:gap", "A:3"]);
    }

    #[test]
    fn skips_events_a_shown_snapshot_already_brought_and_only_those() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);

        // Resumed for metadata only: nothing shown yet, so 2-9 are still missing.
        dispatch_seen(&mut client, frame("A", 10), &mut seen);
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);

        // Now the snapshot is shown: the read's 2-9 would repeat it.
        client.note_snapshot_shown("A", "live-A-1", 9);
        let outcome =
            client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2, 9, 10], 10));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:10"]);

        client.note_snapshot_shown("A", "live-A-1", 20);
        dispatch_seen(&mut client, frame("A", 21), &mut seen);
        assert_eq!(seen, ["A:1", "A:10", "A:21"]);
        assert!(client.next_replay_request().is_none());
    }

    #[test]
    fn reads_on_when_updates_held_behind_a_read_skip_another_one() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        dispatch_seen(&mut client, frame("A", 5), &mut seen);
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        // Answered before A:4 existed.
        let outcome =
            client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2, 3], 3));
        assert!(outcome.events.is_empty());
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        let outcome =
            client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[4, 5], 5));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:2", "A:3", "A:4", "A:5"]);
    }

    #[test]
    fn reconnect_holds_never_claim_a_live_catch_up_and_other_chats_keep_streaming() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        assert!(client.replay_hold.get("A").is_some_and(|hold| hold.live));
        client.register_reconnect_hold("B");
        assert_eq!(client.reconnect_holds(), vec!["B".to_owned()]);
        // B stays parked behind its reconnect hold and A's live read remains
        // the only live read request.
        assert!(client.handle_event(frame("B", 1)).is_empty());
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.session_id, "A");
    }

    #[test]
    fn does_not_ask_an_open_question_again_while_the_session_is_being_read() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        let _request = client.next_replay_request().unwrap();
        client.note_delivered_request("q1");
        let question = |id: &str| {
            json!({
                "id": id,
                "method": "clarify",
                "params": {"session_id": "A"}
            })
        };
        let mut answer = SessionReplayAnswer::answered("A", &[2], 3);
        answer.open_requests = vec![question("q1"), question("lost")];
        let outcome = client.apply_replay_answer("A", answer);
        assert_eq!(outcome.open_requests, vec![question("lost")]);
        let ids: Vec<&str> = outcome
            .open_requests
            .iter()
            .filter_map(|request| request.get("id").and_then(Value::as_str))
            .collect();
        assert_eq!(ids, ["lost"]);
    }

    #[test]
    fn leaves_holes_alone_unless_the_client_opted_in() {
        let mut client = open(false);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        assert_eq!(seen, ["A:1", "A:3"]);
        assert!(client.next_replay_request().is_none());
        assert!(!client.catch_up_live_gaps());
    }

    #[test]
    fn replay_epoch_change_catches_up_under_the_new_epoch_and_names_the_gap() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        // The session reset its replay epoch and resumed at seq 3: frames 1-2
        // of the new epoch were missed, so catch up from 0 under `live-A-2`.
        dispatch_seen(&mut client, LiveEvent::delta("A", 3, "live-A-2"), &mut seen);
        assert_eq!(seen, ["A:1"]);
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 0);
        assert_eq!(request.replay_epoch.as_deref(), Some("live-A-2"));
        let answer = SessionReplayAnswer {
            events: vec![
                LiveEvent::delta("A", 1, "live-A-2"),
                LiveEvent::delta("A", 2, "live-A-2"),
                LiveEvent::delta("A", 3, "live-A-2"),
            ],
            latest_seq: Some(3),
            replay_epoch: Some("live-A-2".to_owned()),
            ..SessionReplayAnswer::default()
        };
        let outcome = client.apply_replay_answer("A", answer);
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:gap", "A:1", "A:2", "A:3"]);
        assert!(client.next_replay_request().is_none());

        // A new epoch resuming at seq 1 needs no read: the gap is named and
        // the frame dispatches in the same batch.
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, LiveEvent::delta("A", 1, "live-A-2"), &mut seen);
        assert_eq!(seen, ["A:1", "A:gap", "A:1"]);
    }

    #[test]
    fn epoch_mismatch_during_a_hold_flags_a_gap_and_delivers_the_new_epoch_event() {
        let mut client = open(true);
        let mut seen = Vec::new();
        dispatch_seen(&mut client, frame("A", 1), &mut seen);
        dispatch_seen(&mut client, frame("A", 3), &mut seen);
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.replay_epoch.as_deref(), Some("live-A-1"));
        // A new-epoch frame lands while the hold is active: the hold must flag
        // a hole instead of claiming continuity across the epoch change.
        dispatch_seen(&mut client, LiveEvent::delta("A", 1, "live-A-2"), &mut seen);
        let outcome = client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2], 3));
        assert!(outcome.events.is_empty());
        let request = client.next_replay_request().unwrap();
        assert_eq!(request.last_seen, 1);
        let outcome =
            client.apply_replay_answer("A", SessionReplayAnswer::answered("A", &[2, 3], 3));
        for event in outcome.events {
            seen.push(event_label(&event));
        }
        assert_eq!(seen, ["A:1", "A:2", "A:3", "A:gap", "A:1"]);
        // The stored epoch must now be `live-A-2` at cursor 1, so the next
        // `live-A-2` frame streams directly without a spurious second gap.
        dispatch_seen(&mut client, LiveEvent::delta("A", 2, "live-A-2"), &mut seen);
        assert_eq!(seen, ["A:1", "A:2", "A:3", "A:gap", "A:1", "A:2"]);
        assert!(client.next_replay_request().is_none());
    }
}
