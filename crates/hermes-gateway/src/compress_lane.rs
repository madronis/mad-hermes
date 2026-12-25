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
//! moving. The lane shares the held lanes' bound and teardown in the caller:
//! at most one lane task per session, released when its last frame drains.

use std::collections::{BTreeMap, VecDeque};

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

    /// Whether `frame` names a session whose lane exists: those frames hold
    /// their lane, everything else keeps moving.
    #[must_use]
    pub fn holds(&self, frame: &LaneFrame) -> bool {
        frame
            .session_id
            .as_deref()
            .is_some_and(|session_id| self.lanes.contains_key(session_id))
    }

    /// Start a session's compress lane, or queue `frame` on the one its
    /// session has.
    ///
    /// Returns whether the frame was held; a frame that is not held keeps
    /// moving on the connection's other lanes. A frame without a session id
    /// is never held.
    pub fn hold(&mut self, frame: LaneFrame) -> bool {
        let Some(session_id) = frame.session_id.clone() else {
            return false;
        };
        let starts = starts_compress_frame(&frame);
        if !self.lanes.contains_key(&session_id) && !starts {
            return false;
        }
        self.lanes.entry(session_id).or_default().push_back(frame);
        true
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
        self.lanes.get(session_id).map_or_else(Vec::new, |lane| {
            let (front, _) = lane.as_slices();
            front.to_vec()
        })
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
        assert!(lanes.hold(LaneFrame::compress("A", "compress")));

        // Frames of another chat never wait on the summary, and neither do
        // frames that name no session: heartbeats keep moving, so a healthy
        // connection is never dropped for a busy one.
        assert!(!lanes.hold(LaneFrame::frame("prompt.submit", Some("B"), "send-B")));
        assert!(!lanes.hold(LaneFrame::frame("gateway.ping", None, "beat")));
        assert!(!lanes.holds(&LaneFrame::frame("session.transcript", Some("B"), "read-B")));

        // Later frames of the compressing chat queue behind the summary.
        assert!(lanes.hold(LaneFrame::frame("prompt.submit", Some("A"), "send-A")));
        assert_eq!(ids(&lanes.queued("A")), vec!["compress", "send-A"]);

        // The summary finished: what queued runs in arrival order, and the
        // lane is gone, so the chat's next frames keep moving.
        assert_eq!(owned_ids(&lanes.release("A")), vec!["compress", "send-A"]);
        assert!(!lanes.holds(&LaneFrame::frame("prompt.submit", Some("A"), "send-A-2")));
        assert!(lanes.release("A").is_empty());
    }

    #[test]
    fn frames_of_the_compressing_chat_keep_their_order() {
        let mut lanes = CompressLanes::new();
        assert!(lanes.hold(LaneFrame::compress("A", "compress")));

        // Changes to that chat wait for the summary and run in the order
        // they were sent.
        assert!(lanes.hold(LaneFrame::frame("prompt.submit", Some("A"), "send-A")));
        assert!(lanes.hold(LaneFrame::mutate("A", "rename", "rename-A")));
        assert!(lanes.hold(LaneFrame::frame("session.resume", Some("A"), "resume-A")));

        // Another chat's send keeps moving the whole time.
        assert!(!lanes.hold(LaneFrame::frame("prompt.submit", Some("B"), "send-B")));

        assert_eq!(
            owned_ids(&lanes.release("A")),
            vec!["compress", "send-A", "rename-A", "resume-A"]
        );
    }
}
