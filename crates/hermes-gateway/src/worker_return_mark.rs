//! The window between a turn's worker returning and its claim storing the
//! result, the stop a gateway process is asked for, and the throttle that holds
//! a tool line.
//!
//! An in-process turn stores its result only once the whole handler returns.
//! Before that, the turn already has its worker's answer and still shapes the
//! response, runs post-turn hooks, persists the transcript and delivers the
//! reply. A Stop in that window hard-interrupted the finished agent, and a
//! steer was accepted onto an agent that never reads it.
//!
//! - [`WorkerReturnedMarks`] records, per session, the claim whose worker
//!   returned. [`stop_delivery`] applies the rule that follows: the mark changes
//!   exactly one thing about a Stop, the finished agent itself is not
//!   hard-interrupted (its children still are). Everything else is the plain
//!   behavior: the Stop is still recorded for the generation and a follow-up
//!   under the claim is stopped. A steer while marked is refused
//!   ([`steer_reaches_agent`]), so it becomes the next prompt. The mark is
//!   withheld while a worker of the claim may still be running (an inactivity
//!   timeout), since that worker must still take the Stop, and it is cleared
//!   when a follow-up adopts an agent again and at settlement.
//! - [`shutdown_kind`] reads the CLI's planned-stop marker: a manual
//!   `hermes gateway restart` is the CLI's stop and start, so the old process
//!   drains as a restart (restart-aware state, notices and queueing).
//! - [`online_notice_debt`] records the back-online notice a restart owes right
//!   after the goodbye: the CLI kills a drain that outlasts its wait, before
//!   the exit path could record the debt.
//! - [`after_throttle_wait`] flushes the held tool line once the edit throttle
//!   expires, instead of waiting for another tool.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// The marker a CLI writes before it signals a gateway process to stop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedStopMarker {
    /// Process the stop is meant for.
    pub target_pid: u32,
    /// Whether the stop is the first half of a manual `hermes gateway restart`.
    #[serde(default)]
    pub restart: bool,
}

/// How a gateway process that received a stop signal leaves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownKind {
    /// A plain stop, or an external signal: nothing comes back.
    Stop,
    /// The CLI restarts the gateway: drain as a restart, so attached clients
    /// and chats read one and queued messages are kept for the new process.
    Restart,
}

/// How a process leaves, given whether the planned-stop marker names it and
/// whether that marker asks for a restart.
///
/// Only the CLI's stop-for-restart carries `restart`; a plain stop and an
/// external signal are unchanged.
#[must_use]
pub fn shutdown_kind(marker_targets_self: bool, marker_requests_restart: bool) -> ShutdownKind {
    if marker_targets_self && marker_requests_restart {
        ShutdownKind::Restart
    } else {
        ShutdownKind::Stop
    }
}

/// The debt a shutdown records for the next start: the back-online notice a
/// restarted gateway owes its chats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnlineNoticeDebt {
    /// Whether the replacement is started through a service manager.
    pub via_service: bool,
    /// Whether the replacement runs detached from the CLI.
    pub detached: bool,
}

/// Where the restart that follows a shutdown was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartSource {
    /// The lifetime is not followed by a restart.
    None,
    /// The CLI's stop and start, or a signal: no chat is answered by the
    /// restart itself.
    External,
    /// An in-chat `/restart`, which answers its own chat instead.
    ChatCommand,
}

/// The notice debt to record while settling the home shutdown, if any.
///
/// The goodbye is sent before the drain, so a lifetime that ends there must
/// already have recorded the debt: a manual restart without a service manager
/// kills a drain that outlasts its wait. A restart asked for in a chat answers
/// that chat itself and owes nothing.
#[must_use]
pub fn online_notice_debt(
    goodbye_sent: bool,
    restart: RestartSource,
    debt: OnlineNoticeDebt,
) -> Option<OnlineNoticeDebt> {
    (goodbye_sent && restart != RestartSource::ChatCommand).then_some(debt)
}

/// The facts the returned mark is written under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReturnGate {
    /// Whether every turn worker started under the claim has set its done flag.
    pub all_workers_done: bool,
    /// The generation the authority still names as executing for the session.
    pub executing: Option<u64>,
}

/// Per session, the generation of the claim whose worker returned.
///
/// The mark is a separate record, never an early stored result: the stored
/// result is the exact answer to commit.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct WorkerReturnedMarks(BTreeMap<String, u64>);

impl WorkerReturnedMarks {
    /// Mark the claim `generation` of `session_id` as returned and report
    /// whether the mark was written.
    ///
    /// Nothing is written while a worker of the claim has not set its done
    /// flag (an inactivity timeout can hand back a result while that worker
    /// still runs), or when the authority no longer names that generation as
    /// the one executing: a caller outside a running claim marks nothing.
    pub fn mark_returned(&mut self, session_id: &str, generation: u64, gate: ReturnGate) -> bool {
        if !gate.all_workers_done || gate.executing != Some(generation) {
            return false;
        }
        self.0.insert(session_id.to_owned(), generation);
        true
    }

    /// Whether the claim `generation` of `session_id` was marked as returned.
    #[must_use]
    pub fn worker_returned(&self, session_id: &str, generation: u64) -> bool {
        self.0.get(session_id) == Some(&generation)
    }

    /// Drop the mark at settlement or adoption, unless it already names a
    /// later claim.
    pub fn clear(&mut self, session_id: &str, generation: u64) {
        if self.worker_returned(session_id, generation) {
            self.0.remove(session_id);
        }
    }
}

/// The turn workers started under one claim, for the unfinished-worker guard.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClaimWorkers {
    started: u32,
    done: u32,
}

impl ClaimWorkers {
    /// Record a worker the claim started.
    pub fn started(&mut self) {
        self.started = self.started.saturating_add(1);
    }

    /// Record that one of the claim's workers set its done flag.
    pub fn finished(&mut self) {
        self.done = self.done.saturating_add(1).min(self.started);
    }

    /// Whether every started worker is done.
    #[must_use]
    pub fn all_done(&self) -> bool {
        self.done == self.started
    }
}

/// What a Stop does to the agent a running claim adopted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopDelivery {
    /// Interrupt the agent and the children it registered.
    InterruptAgent,
    /// The finished agent itself is spared: only its children are stopped, and
    /// the Stop is latched for the claim so a follow-up is stopped as well.
    SpareAgent,
}

/// A Stop's delivery, from the two facts that say the turn has no live agent.
///
/// A cancelled or failed agent run may still be running, so only a stored
/// result or the worker-returned mark spares the agent.
#[must_use]
pub fn stop_delivery(worker_returned: bool, execution_returned: bool) -> StopDelivery {
    if worker_returned || execution_returned {
        StopDelivery::SpareAgent
    } else {
        StopDelivery::InterruptAgent
    }
}

/// Whether a steer reaches the agent a running claim adopted. While the turn
/// has no live agent the steer is refused, so the client sends it as the next
/// prompt instead of leaving it buffered on an agent that never reads it.
#[must_use]
pub fn steer_reaches_agent(worker_returned: bool, execution_returned: bool) -> bool {
    !(worker_returned || execution_returned)
}

/// What the progress loop does once the edit throttle has expired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThrottleAction {
    /// Keep holding the line: batch it with newer ones, or honor an interrupt.
    Continue,
    /// Send the held line now.
    SendHeld,
}

/// Whether to flush the held tool line once the edit throttle has expired.
///
/// Newer lines are batched when any are queued, and an interrupt ends the
/// loop, but a line absorbed while edits were throttled is shown without
/// waiting for another tool to start.
#[must_use]
pub fn after_throttle_wait(agent_interrupted: bool, newer_lines_queued: bool) -> ThrottleAction {
    if agent_interrupted || newer_lines_queued {
        ThrottleAction::Continue
    } else {
        ThrottleAction::SendHeld
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        ClaimWorkers, OnlineNoticeDebt, RestartSource, ReturnGate, ShutdownKind, StopDelivery,
        ThrottleAction, WorkerReturnedMarks, after_throttle_wait, online_notice_debt,
        shutdown_kind, steer_reaches_agent, stop_delivery,
    };

    fn gate(all_workers_done: bool, executing: Option<u64>) -> ReturnGate {
        ReturnGate {
            all_workers_done,
            executing,
        }
    }

    #[test]
    fn a_cli_restart_marker_drains_as_a_restart() {
        let marker =
            serde_json::from_str::<super::PlannedStopMarker>(r#"{"target_pid": 42}"#).unwrap();
        assert!(!marker.restart);
        let restart = serde_json::from_str::<super::PlannedStopMarker>(
            r#"{"target_pid": 42, "restart": true}"#,
        )
        .unwrap();
        assert!(restart.restart);
        assert_eq!(shutdown_kind(true, restart.restart), ShutdownKind::Restart);
        assert_eq!(shutdown_kind(true, marker.restart), ShutdownKind::Stop);
        assert_eq!(shutdown_kind(false, true), ShutdownKind::Stop);
        let json = serde_json::to_value(&marker).unwrap();
        assert!(!json["restart"].as_bool().unwrap_or(true));
    }

    #[test]
    fn a_process_killed_during_drain_still_owes_the_back_online_notice() {
        let debt = OnlineNoticeDebt {
            via_service: false,
            detached: true,
        };
        // A plain stop and a manual restart alike: the CLI kills a drain that
        // outlasts its wait, so the debt is recorded right after the goodbye.
        for restart in [RestartSource::None, RestartSource::External] {
            assert_eq!(online_notice_debt(true, restart, debt), Some(debt));
        }
        // An in-chat `/restart` answers its own chat instead.
        assert_eq!(
            online_notice_debt(true, RestartSource::ChatCommand, debt),
            None
        );
        assert_eq!(
            online_notice_debt(false, RestartSource::External, debt),
            None
        );
    }

    #[test]
    fn a_stop_after_the_worker_returned_spares_the_finished_agent_only() {
        let mut marks = WorkerReturnedMarks::default();
        assert!(
            !marks.mark_returned("s1", 7, gate(true, Some(6))),
            "another claim is executing"
        );
        assert!(
            !marks.mark_returned("s1", 7, gate(false, Some(7))),
            "a worker may still run"
        );
        assert!(marks.mark_returned("s1", 7, gate(true, Some(7))));
        assert!(marks.worker_returned("s1", 7));
        assert!(!marks.worker_returned("s1", 8));
        assert_eq!(stop_delivery(true, false), StopDelivery::SpareAgent);
        assert!(
            !steer_reaches_agent(true, false),
            "the steer becomes the next prompt"
        );
        // A follow-up adopts an agent again: the mark is dropped, so a Stop reaches it.
        marks.clear("s1", 7);
        assert_eq!(
            stop_delivery(marks.worker_returned("s1", 7), false),
            StopDelivery::InterruptAgent
        );
        assert!(steer_reaches_agent(false, false));
    }

    #[test]
    fn a_timed_out_worker_still_takes_the_stop() {
        let mut workers = ClaimWorkers::default();
        workers.started();
        assert!(!workers.all_done());
        let mut marks = WorkerReturnedMarks::default();
        assert!(!marks.mark_returned("s1", 3, gate(workers.all_done(), Some(3))));
        assert_eq!(stop_delivery(false, false), StopDelivery::InterruptAgent);
        assert!(steer_reaches_agent(false, false));
        workers.finished();
        assert!(workers.all_done());
        assert!(marks.mark_returned("s1", 3, gate(workers.all_done(), Some(3))));
        // Settlement clears a mark only while it still names that claim.
        marks.mark_returned("s1", 4, gate(true, Some(4)));
        marks.clear("s1", 3);
        assert!(marks.worker_returned("s1", 4));
        marks.clear("s1", 4);
        assert!(marks.0.is_empty());
    }

    #[test]
    fn the_final_tool_update_is_shown_when_the_edit_throttle_expires() {
        assert_eq!(after_throttle_wait(true, false), ThrottleAction::Continue);
        assert_eq!(after_throttle_wait(false, true), ThrottleAction::Continue);
        assert_eq!(after_throttle_wait(false, false), ThrottleAction::SendHeld);
        assert_eq!(stop_delivery(false, true), StopDelivery::SpareAgent);
        assert!(!steer_reaches_agent(false, true));
    }
}
