//! Dispatch lanes for a shared connection with a running manual compress.
//!
//! A desktop-class client sends every chat over one connection, and a manual
//! compress waits minutes for its summary. Holding the connection's serial
//! lane for the whole summary let the reads queued behind it use up the read
//! admission, stopped the reader, and left heartbeats unanswered, so a
//! healthy connection was dropped.
//!
//! A compress therefore runs in a lane of its own session: later frames of
//! that chat queue behind it in arrival order, while everything else keeps
//! moving. Reopening the compressing chat sends an attach and two snapshots
//! that change nothing, so those read-only frames may overtake the running
//! summary - without that, a person who leaves the chat and comes back finds
//! it refusing to open - but behind any other queued frame they keep their
//! place. The lane shares the held lanes' bound and teardown in the caller:
//! at most one lane task per session, released when its last frame drains.

use std::collections::{BTreeMap, VecDeque};

/// Methods whose frames change nothing about the compressing chat: opening it
/// again (an attach and two snapshots). They may overtake the running
/// compress, never a change that is already queued behind it.
pub const COMPRESS_OVERTAKE_METHODS: &[&str] =
    &["session.resume", "session.control.read", "approval.pending"];

/// Maximum frames retained for one session, including its active compress.
pub const MAX_COMPRESS_LANE_FRAMES: usize = 16;

/// Slash commands whose writes stay inside the chat they name.
///
/// `/goal` and `/loop` touch only this chat's automation, so their writes keep
/// the chat's own control order without holding another chat's controls.
pub const AUTOMATION_COMMANDS: &[&str] = &["goal", "loop"];

/// Whether a slash command may only read or only touch this chat's automation.
///
/// A proven read needs no control-order wait. An automation command may wait
/// for a model (`/goal draft`) but still cannot change a default or another
/// chat, so it holds only its own chat's controls.
#[must_use]
pub fn harmless_automation_command(verdict: Option<&str>, name: Option<&str>) -> bool {
    verdict == Some("read") || name.is_some_and(|name| AUTOMATION_COMMANDS.contains(&name))
}

/// Whether a request may change the goal, loop, or heartbeat of the chat it
/// names.
///
/// Anything not proven unable to change them counts, unknown methods included.
/// A slash command's registered verdict decides it: only a proven read is
/// harmless, and every other command may change this chat's controls.
#[must_use]
pub fn changes_controls(method: &str, slash_verdict: Option<&str>, harmless: bool) -> bool {
    if matches!(method, "slash.exec" | "command.dispatch") {
        return slash_verdict != Some("read");
    }
    method == "session.control" || !harmless
}

/// Maximum distinct chats one connection's control-lane registry tracks.
///
/// A frame that names a chat no lane tracks is refused a token once this many
/// distinct chats hold entries, so one connection can never grow the registry
/// without bound; a chat that already holds a lane keeps changing.
pub const MAX_CONTROL_LANE_SESSIONS: usize = 4096;

/// Per-chat controls order of one shared connection.
///
/// A chat's control read waits for that chat's newest control change only.
/// Another chat's slow command leaves its own token untouched, so opening a
/// second chat never waits for the first chat's work and its controls cannot
/// time out behind it. A chat whose newest change has completed is pruned
/// immediately, so an idle chat retains zero entries.
#[derive(Debug, Default)]
pub struct SessionControlLanes {
    versions: BTreeMap<String, u64>,
    completed: BTreeMap<String, u64>,
}

impl SessionControlLanes {
    /// A connection with no control change recorded.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a control change on `session_id`; returns the token a later read
    /// of that chat waits for.
    ///
    /// Returns `None`, refusing the change, once
    /// [`MAX_CONTROL_LANE_SESSIONS`] distinct chats hold entries and
    /// `session_id` is not one of them.
    pub fn changed(&mut self, session_id: &str) -> Option<u64> {
        if !self.versions.contains_key(session_id)
            && self.versions.len() >= MAX_CONTROL_LANE_SESSIONS
        {
            return None;
        }
        let version = self.versions.entry(session_id.to_owned()).or_default();
        *version = version.saturating_add(1);
        Some(*version)
    }

    /// Mark one returned control change complete.
    ///
    /// Completing a chat's newest outstanding change retires the chat
    /// entirely, so an idle chat retains zero entries. A completion for a
    /// chat with no outstanding change records nothing: a late guard can
    /// never resurrect a pruned entry.
    pub fn complete(&mut self, session_id: &str, version: u64) {
        let Some(latest) = self.versions.get(session_id).copied() else {
            return;
        };
        if latest <= version {
            self.versions.remove(session_id);
            self.completed.remove(session_id);
            return;
        }
        let completed = self.completed.entry(session_id.to_owned()).or_default();
        *completed = (*completed).max(version);
    }

    /// The newest completed control-change token for this chat.
    #[must_use]
    pub fn completed(&self, session_id: &str) -> u64 {
        self.completed.get(session_id).copied().unwrap_or_default()
    }

    /// The token a control read of `session_id` waits for; `0` when that chat
    /// has no control change outstanding.
    #[must_use]
    pub fn read_waits_for(&self, session_id: &str) -> u64 {
        self.versions.get(session_id).copied().unwrap_or_default()
    }

    /// Distinct chats currently retaining any control-lane entry.
    #[cfg(test)]
    #[must_use]
    pub fn tracked_session_count(&self) -> usize {
        self.versions.len().max(self.completed.len())
    }
}

/// Whether a frame starts a manual compress: the one mutation that waits for
/// a model, because its summary takes minutes.
#[must_use]
pub fn starts_compress(method: &str, operation: Option<&str>) -> bool {
    method == "session.mutate" && operation == Some("compress")
}

/// One frame a lane can hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneFrame {
    /// JSON-RPC method of the frame.
    pub method: String,
    /// Session the frame names, when it names one.
    pub session_id: Option<String>,
    /// Mutation operation, for `session.mutate` frames.
    pub operation: Option<String>,
    /// The frame's request id, so tests and logs can name it.
    pub request_id: String,
}

impl LaneFrame {
    /// A manual compress for `session_id`.
    #[must_use]
    pub fn compress(session_id: &str, request_id: &str) -> Self {
        Self {
            method: "session.mutate".to_owned(),
            session_id: Some(session_id.to_owned()),
            operation: Some("compress".to_owned()),
            request_id: request_id.to_owned(),
        }
    }

    /// Any other frame.
    #[must_use]
    pub fn frame(method: &str, session_id: Option<&str>, request_id: &str) -> Self {
        Self {
            method: method.to_owned(),
            session_id: session_id.map(str::to_owned),
            operation: None,
            request_id: request_id.to_owned(),
        }
    }

    /// A `session.mutate` frame with an explicit operation.
    #[must_use]
    pub fn mutate(session_id: &str, operation: &str, request_id: &str) -> Self {
        Self {
            method: "session.mutate".to_owned(),
            session_id: Some(session_id.to_owned()),
            operation: Some(operation.to_owned()),
            request_id: request_id.to_owned(),
        }
    }
}

/// Per-session compress lanes of one shared connection.
///
/// The key is the frame's `session_id`; another id of the same conversation
/// is fenced by the mutation itself.
#[derive(Debug, Default)]
pub struct CompressLanes {
    lanes: BTreeMap<String, VecDeque<LaneFrame>>,
}

impl CompressLanes {
    /// A connection with no lane running.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `session_id` currently has a running compress lane.
    #[must_use]
    pub fn is_active(&self, session_id: &str) -> bool {
        self.lanes.contains_key(session_id)
    }

    /// Whether `frame` names a session whose lane exists: those frames hold
    /// their lane, everything else keeps moving.
    #[must_use]
    pub fn holds(&self, frame: &LaneFrame) -> bool {
        frame
            .session_id
            .as_deref()
            .is_some_and(|session_id| self.lanes.contains_key(session_id))
    }

    /// Whether `frame` may overtake its session's running compress: it is one
    /// of [`COMPRESS_OVERTAKE_METHODS`] and the lane holds nothing but the
    /// compress itself.
    #[must_use]
    pub fn overtakes(&self, frame: &LaneFrame) -> bool {
        let Some(session_id) = frame.session_id.as_deref() else {
            return false;
        };
        if !COMPRESS_OVERTAKE_METHODS.contains(&frame.method.as_str()) {
            return false;
        }
        self.lanes
            .get(session_id)
            .is_some_and(|lane| lane.len() == 1 && lane.front().is_some_and(starts_compress_frame))
    }

    /// Start a session's compress lane, or queue `frame` on the one its
    /// session has.
    ///
    /// Returns whether the frame was held; a frame that is not held keeps
    /// moving on the connection's other lanes. A frame without a session id
    /// is never held, and an overtaker with only the compress ahead of it
    /// never waits. A full lane returns the rejected frame so the caller can
    /// apply backpressure instead of executing it out of order.
    pub fn hold(&mut self, frame: LaneFrame) -> Result<bool, LaneFrame> {
        let Some(session_id) = frame.session_id.clone() else {
            return Ok(false);
        };
        if self.overtakes(&frame) {
            return Ok(false);
        }
        let starts = starts_compress_frame(&frame);
        if !self.lanes.contains_key(&session_id) && !starts {
            return Ok(false);
        }
        let lane = self.lanes.entry(session_id).or_default();
        if lane.len() >= MAX_COMPRESS_LANE_FRAMES {
            return Err(frame);
        }
        lane.push_back(frame);
        Ok(true)
    }

    #[cfg(test)]
    #[allow(clippy::unwrap_used)]
    fn hold_test(&mut self, frame: LaneFrame) -> bool {
        self.hold(frame).unwrap()
    }

    /// The compress finished: release the session's lane and return what
    /// queued behind it, in arrival order.
    pub fn release(&mut self, session_id: &str) -> Vec<LaneFrame> {
        self.lanes
            .remove(session_id)
            .unwrap_or_default()
            .into_iter()
            .collect()
    }

    /// The frames queued on a session's lane, oldest first.
    #[must_use]
    pub fn queued(&self, session_id: &str) -> Vec<&LaneFrame> {
        self.lanes
            .get(session_id)
            .map_or_else(Vec::new, |lane| lane.iter().collect())
    }
}

/// Whether a held frame is a manual compress.
fn starts_compress_frame(frame: &LaneFrame) -> bool {
    starts_compress(frame.method.as_str(), frame.operation.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(frames: &[&LaneFrame]) -> Vec<String> {
        frames
            .iter()
            .map(|frame| frame.request_id.clone())
            .collect()
    }

    fn owned_ids(frames: &[LaneFrame]) -> Vec<String> {
        frames
            .iter()
            .map(|frame| frame.request_id.clone())
            .collect()
    }

    #[test]
    fn only_a_mutate_compress_starts_a_lane() {
        assert!(starts_compress("session.mutate", Some("compress")));
        assert!(!starts_compress("session.mutate", Some("rename")));
        assert!(!starts_compress("session.mutate", None));
        assert!(!starts_compress("prompt.submit", Some("compress")));
        assert!(!starts_compress("session.resume", None));
    }

    #[test]
    fn a_running_compress_holds_only_its_own_chat() {
        let mut lanes = CompressLanes::new();
        assert!(lanes.hold_test(LaneFrame::compress("A", "compress")));

        // Frames of another chat never wait on the summary, and neither do
        // frames that name no session: heartbeats keep moving, so a healthy
        // connection is never dropped for a busy one.
        assert!(!lanes.hold_test(LaneFrame::frame("prompt.submit", Some("B"), "send-B")));
        assert!(!lanes.hold_test(LaneFrame::frame("gateway.ping", None, "beat")));
        assert!(!lanes.holds(&LaneFrame::frame("session.transcript", Some("B"), "read-B")));

        // Later frames of the compressing chat queue behind the summary.
        assert!(lanes.hold_test(LaneFrame::frame("prompt.submit", Some("A"), "send-A")));
        assert_eq!(ids(&lanes.queued("A")), vec!["compress", "send-A"]);

        // The summary finished: what queued runs in arrival order, and the
        // lane is gone, so the chat's next frames keep moving.
        assert_eq!(owned_ids(&lanes.release("A")), vec!["compress", "send-A"]);
        assert!(!lanes.holds(&LaneFrame::frame("prompt.submit", Some("A"), "send-A-2")));
        assert_eq!(lanes.release("A").len(), 0);
    }

    #[test]
    fn frames_of_the_compressing_chat_keep_their_order() {
        let mut lanes = CompressLanes::new();
        assert!(lanes.hold_test(LaneFrame::compress("A", "compress")));

        // Reopening the chat changes nothing: the attach and its snapshots
        // overtake the running summary instead of timing out behind it.
        let reopen = LaneFrame::frame("session.resume", Some("A"), "reopen-A");
        assert!(lanes.overtakes(&reopen));
        assert!(!lanes.hold_test(reopen));

        // Changes to that chat wait for the summary and run in the order
        // they were sent.
        assert!(lanes.hold_test(LaneFrame::frame("prompt.submit", Some("A"), "send-A")));
        assert!(lanes.hold_test(LaneFrame::mutate("A", "rename", "rename-A")));

        // Behind a queued change, a reopen keeps its place like every other
        // frame of the chat.
        let second_resume = LaneFrame::frame("session.resume", Some("A"), "resume-A");
        assert!(!lanes.overtakes(&second_resume));
        assert!(lanes.hold_test(second_resume));

        // Another chat's send keeps moving the whole time.
        assert!(!lanes.hold_test(LaneFrame::frame("prompt.submit", Some("B"), "send-B")));

        assert_eq!(
            owned_ids(&lanes.release("A")),
            vec!["compress", "send-A", "rename-A", "resume-A"]
        );
    }

    #[test]
    fn reads_that_change_nothing_overtake_only_the_summary() {
        let mut lanes = CompressLanes::new();
        assert!(lanes.hold_test(LaneFrame::compress("A", "compress")));
        for method in COMPRESS_OVERTAKE_METHODS {
            let frame = LaneFrame::frame(method, Some("A"), "reopen");
            assert!(lanes.overtakes(&frame), "{method} may reopen the chat");
            assert!(!lanes.hold_test(frame));
        }
        // A write of the same chat is not an overtaker: it waits.
        assert!(lanes.hold_test(LaneFrame::mutate("A", "rename", "rename-A")));
        // Once a change is queued, even the read-only reopen keeps its
        // place.
        let late = LaneFrame::frame("session.control.read", Some("A"), "late-read");
        assert!(!lanes.overtakes(&late));
        assert!(lanes.hold_test(late));
    }

    #[test]
    fn a_full_lane_rejects_backpressure_without_losing_order() {
        let mut lanes = CompressLanes::new();
        assert!(lanes.hold_test(LaneFrame::compress("A", "compress")));
        for index in 1..MAX_COMPRESS_LANE_FRAMES {
            assert!(lanes.hold_test(LaneFrame::frame(
                "prompt.submit",
                Some("A"),
                &format!("queued-{index}"),
            )));
        }
        let overflow = LaneFrame::frame("prompt.submit", Some("A"), "overflow");
        let rejected = lanes.hold(overflow.clone());
        assert_eq!(rejected, Err(overflow));
        assert_eq!(lanes.queued("A").len(), MAX_COMPRESS_LANE_FRAMES);
        assert_eq!(lanes.release("A").len(), MAX_COMPRESS_LANE_FRAMES);
        assert!(!lanes.hold_test(LaneFrame::frame(
            "prompt.submit",
            Some("A"),
            "after-release",
        )));
        assert!(lanes.hold_test(LaneFrame::compress("A", "next-compress")));
    }

    #[test]
    fn control_reads_wait_only_for_their_own_chats_changes() {
        let mut lanes = SessionControlLanes::new();
        assert_eq!(lanes.read_waits_for("A"), 0);
        assert_eq!(lanes.changed("A"), Some(1));
        assert_eq!(lanes.read_waits_for("A"), 1);
        assert_eq!(lanes.read_waits_for("B"), 0);

        assert_eq!(lanes.changed("B"), Some(1));
        assert_eq!(lanes.changed("A"), Some(2));
        assert_eq!(lanes.read_waits_for("A"), 2);
        assert_eq!(lanes.read_waits_for("B"), 1);
        assert_eq!(lanes.completed("A"), 0);

        lanes.complete("A", 1);
        assert_eq!(lanes.completed("A"), 1);
        assert_eq!(lanes.read_waits_for("A"), 2);
        assert_eq!(lanes.completed("B"), 0);

        lanes.complete("A", 2);
        assert_eq!(lanes.read_waits_for("A"), 0);
        assert_eq!(lanes.completed("A"), 0);
        assert_eq!(lanes.read_waits_for("B"), 1);
        assert_eq!(lanes.completed("B"), 0);
    }

    #[test]
    fn a_completed_control_change_prunes_its_chat_to_zero_entries() {
        let mut lanes = SessionControlLanes::new();
        let Some(version) = lanes.changed("A") else {
            panic!("an empty registry always records a change");
        };
        assert_eq!(version, 1);
        assert_eq!(lanes.tracked_session_count(), 1);

        // An older token of the same chat completes first: the chat keeps its
        // newest outstanding change and its partial completion.
        assert_eq!(lanes.changed("A"), Some(2));
        lanes.complete("A", 1);
        assert_eq!(lanes.read_waits_for("A"), 2);
        assert_eq!(lanes.completed("A"), 1);
        assert_eq!(lanes.tracked_session_count(), 1);

        // The newest change completing retires the chat entirely, and a late
        // stale guard can never resurrect it.
        lanes.complete("A", 2);
        assert_eq!(lanes.read_waits_for("A"), 0);
        assert_eq!(lanes.completed("A"), 0);
        assert_eq!(lanes.tracked_session_count(), 0);
        lanes.complete("A", 1);
        assert_eq!(lanes.tracked_session_count(), 0);

        // A fresh change after the prune starts a clean lane again.
        assert_eq!(lanes.changed("A"), Some(1));
        lanes.complete("A", 1);
        assert_eq!(lanes.tracked_session_count(), 0);
    }

    #[test]
    fn control_lane_registry_never_exceeds_its_session_cap() {
        let mut lanes = SessionControlLanes::new();
        for index in 0..MAX_CONTROL_LANE_SESSIONS {
            assert!(
                lanes.changed(&format!("chat-{index}")).is_some(),
                "chat {index} fits under the cap"
            );
        }
        assert_eq!(lanes.tracked_session_count(), MAX_CONTROL_LANE_SESSIONS);
        assert_eq!(lanes.changed("overflow"), None);
        assert_eq!(lanes.tracked_session_count(), MAX_CONTROL_LANE_SESSIONS);

        // A chat that already holds a lane keeps changing, and completing it
        // frees room for a new chat.
        assert_eq!(lanes.changed("chat-0"), Some(2));
        lanes.complete("chat-0", 2);
        assert_eq!(lanes.tracked_session_count(), MAX_CONTROL_LANE_SESSIONS - 1);
        assert_eq!(lanes.changed("overflow"), Some(1));
    }

    #[test]
    fn automation_commands_and_reads_hold_only_their_own_chat() {
        assert!(changes_controls("session.control", None, true));
        assert!(changes_controls("session.mutate", None, false));
        assert!(!changes_controls("session.control.read", None, true));
        assert!(!changes_controls("prompt.submit", None, true));

        assert!(!changes_controls("slash.exec", Some("read"), true));
        assert!(changes_controls("slash.exec", Some("write"), true));
        assert!(changes_controls("command.dispatch", None, true));

        assert!(harmless_automation_command(Some("read"), None));
        assert!(harmless_automation_command(None, Some("goal")));
        assert!(harmless_automation_command(None, Some("loop")));
        assert!(!harmless_automation_command(None, Some("model")));
        assert!(!harmless_automation_command(None, None));
    }
}
