//! Goal pause and notice when the model ends a turn with no reply.
//!
//! Pure-Rust port of upstream `5f71754731e` (`gateway/run_goals.py`,
//! `hermes_cli/goals/manager.py`, `hermes_cli/goals/no_reply.py`,
//! `hermes_cli/cli_chat_turn_mixin.py`, `hermes_cli/cli_loops_mixin.py`, and
//! `tui_gateway/prompt_turn.py`). A completed turn whose model reply is blank
//! carries only Hermes' own notice, which is no evidence for the goal judge.
//! Instead of judging that notice turn after turn, the goal pauses and tells
//! the user how to resume, switch models, or clear it.

#![forbid(unsafe_code)]

use hermes_cron::credit_hold_turn_outcome_and_login_preview_parity::{
    EvaluatedTurnOutcome, ProxyTurnResult, classify_turn_outcome,
};
use serde_json::Value;

/// Admission producer name identifying a `/goal` continuation wake.
pub const GOAL_WAKE: &str = "goal-continuation";

/// Default number of goal turns allowed before the budget pauses the goal.
pub const DEFAULT_GOAL_MAX_TURNS: u32 = 250;

/// User-facing notice when a goal pauses because the model gave no reply.
///
/// The pause glyph and em dash are written as Unicode escapes so the source
/// tree stays free of literal em dashes.
pub const NO_REPLY_PAUSE: &str = "\u{23f8} Goal paused \u{2014} the model ended this turn without a reply. Use /goal resume to try again, /model to switch model, or /goal clear to stop.";

/// Whether a completed turn ended with no model reply.
///
/// A failed, cut-off, or stopped turn is not a no-reply turn (it keeps its own
/// handling). A background notification wake (`notification_no_reply`) counts
/// only when the wake was the goal's own continuation, because an internal
/// wake stays quiet either way.
#[must_use]
pub fn ended_without_reply(result: Option<&ProxyTurnResult>, goal_wake: bool) -> bool {
    if classify_turn_outcome(result) != EvaluatedTurnOutcome::Complete {
        return false;
    }
    let Some(result) = result else {
        return false;
    };
    let reason = result.turn_exit_reason.as_deref();
    reason == Some("empty_response_exhausted")
        || (goal_wake && reason == Some("notification_no_reply"))
}

/// Read one admission identity as `(is goal wake, goal round)`.
///
/// `route_wake_identity` encodes a goal continuation as
/// `[producer, route, "<round>:<nonce>"]`. A wake admitted before rounds were
/// recorded carries a bare nonce and yields no round. Any malformed value or
/// another producer yields `(false, None)`.
#[must_use]
pub fn goal_wake_round(request_id: Option<&str>) -> (bool, Option<String>) {
    let Some(request_id) = request_id.filter(|value| value.starts_with('[')) else {
        return (false, None);
    };
    let Ok(Value::Array(parts)) = serde_json::from_str::<Value>(request_id) else {
        return (false, None);
    };
    if parts.len() != 3 || parts.first().and_then(Value::as_str) != Some(GOAL_WAKE) {
        return (false, None);
    }
    let Some(tail) = parts.get(2).and_then(Value::as_str) else {
        return (false, None);
    };
    match tail.split_once(':') {
        Some((round, _nonce)) => (true, Some(round.to_owned())),
        None => (true, None),
    }
}

/// Whether a turn event was a `/goal` continuation wake.
#[must_use]
pub fn goal_wake_for_event(goal_round: Option<&str>, message_id: Option<&str>) -> bool {
    goal_round.is_some_and(|round| !round.is_empty()) || goal_wake_round(message_id).0
}

/// Whether a post-turn hook should run for a turn with no reply.
///
/// A setup-ended turn is not a model no-reply turn. Both the event's own
/// `_goal_round` and the admission identity are considered.
#[must_use]
pub fn post_turn_no_reply(
    captured_result: Option<&ProxyTurnResult>,
    goal_wake: bool,
    setup_ended: bool,
) -> bool {
    !setup_ended && ended_without_reply(captured_result, goal_wake)
}

/// Whether the post-turn hook list needs the goal continuation hook.
///
/// Failed or cut-off turns (`no_evidence`) are left alone. A no-reply turn
/// still needs the hook even though its displayed text is only a notice, so
/// the manager can pause the goal.
#[must_use]
pub fn post_turn_hook_needed(no_reply: bool, final_text: &str, no_evidence: bool) -> bool {
    !no_evidence && (no_reply || !final_text.trim().is_empty())
}

/// What the gateway's post-turn goal continuation does with one turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostTurnGoalAction {
    /// No judge input and no reason to call the manager.
    Skip,
    /// Call the manager with an empty reply so it pauses the active goal.
    PauseForNoReply,
    /// Judge the model's real reply.
    Judge(String),
}

/// Choose the goal continuation action for one completed turn.
///
/// A no-reply turn only converts to a pause when a goal is active; its notice
/// text is replaced with an empty reply so the manager does not judge it.
#[must_use]
pub fn post_turn_goal_action(
    no_reply: bool,
    goal_active: bool,
    final_response: &str,
) -> PostTurnGoalAction {
    if no_reply && goal_active {
        PostTurnGoalAction::PauseForNoReply
    } else if final_response.trim().is_empty() {
        PostTurnGoalAction::Skip
    } else {
        PostTurnGoalAction::Judge(final_response.to_owned())
    }
}

/// Input to the CLI or TUI goal manager after one turn.
///
/// Returns `Some("")` when an active goal should pause for a no-reply turn,
/// `Some(reply)` when the real reply is worth judging, and `None` when the
/// caller should return without evaluating the goal (a failed or blank turn
/// that is not a goal no-reply).
#[must_use]
pub fn cli_goal_evaluation_response(
    goal_active: bool,
    turn_no_reply: bool,
    turn_failed: bool,
    last_assistant_response: &str,
) -> Option<String> {
    let no_reply = goal_active && turn_no_reply;
    let last_response = if no_reply || turn_failed {
        ""
    } else {
        last_assistant_response
    };
    if last_response.trim().is_empty() && !no_reply {
        return None;
    }
    Some(if no_reply {
        String::new()
    } else {
        last_response.to_owned()
    })
}

/// TUI goal manager input after one turn.
///
/// An active goal whose turn ended without a reply receives `""` so it pauses;
/// every other turn keeps its raw response (including a notice when no goal is
/// active).
#[must_use]
pub fn tui_goal_evaluation_response(
    goal_active: bool,
    ended_without_reply: bool,
    raw_response: &str,
) -> String {
    if goal_active && ended_without_reply {
        String::new()
    } else {
        raw_response.to_owned()
    }
}

/// Lifecycle status of a session's `/goal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoalStatus {
    /// The goal is running and may continue after a turn.
    Active,
    /// The goal is parked until the user resumes or replaces it.
    Paused,
    /// The goal was judged achieved.
    Done,
    /// The goal was cleared by the user.
    Cleared,
}

/// What a goal judge decided about the latest reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalVerdict {
    /// The goal is not done and the agent should continue.
    Continue(String),
    /// The goal is achieved.
    Done(String),
    /// The goal is parked until a wait condition clears.
    Wait(String),
}

/// One goal manager decision after a turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalDecision {
    /// Goal status after evaluating the turn.
    pub status: GoalStatus,
    /// Whether another continuation turn should be queued.
    pub should_continue: bool,
    /// Prompt for the next continuation turn, when one is queued.
    pub continuation_prompt: Option<String>,
    /// Stable decision verdict (`no_reply`, `continue`, `done`, `wait`, ...).
    pub verdict: String,
    /// Short reason recorded with the decision.
    pub reason: String,
    /// User-facing notice to deliver after the turn.
    pub message: String,
}

impl GoalDecision {
    fn inactive(status: GoalStatus) -> Self {
        Self {
            status,
            should_continue: false,
            continuation_prompt: None,
            verdict: "inactive".to_owned(),
            reason: "no active goal".to_owned(),
            message: String::new(),
        }
    }
}

/// Session goal state reduced to the decisions this change makes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalState {
    /// Goal objective.
    pub goal: String,
    /// Current lifecycle status.
    pub status: GoalStatus,
    /// Turns spent on the goal, including this no-reply turn.
    pub turns_used: u32,
    /// Maximum turns before the budget pauses the goal.
    pub max_turns: u32,
    /// Why the goal auto-paused, when paused by the manager.
    pub paused_reason: Option<String>,
    /// Whether a wait barrier parks the goal without burning turns.
    pub waiting: bool,
    /// Seconds the current wait barrier was set for.
    pub waiting_seconds: Option<u32>,
    /// Why the goal is waiting.
    pub waiting_reason: Option<String>,
}

impl GoalState {
    /// Start a new active goal with the default turn budget.
    #[must_use]
    pub fn active(goal: impl Into<String>) -> Self {
        Self {
            goal: goal.into(),
            status: GoalStatus::Active,
            turns_used: 0,
            max_turns: DEFAULT_GOAL_MAX_TURNS,
            paused_reason: None,
            waiting: false,
            waiting_seconds: None,
            waiting_reason: None,
        }
    }

    /// Park an active goal for a fixed period.
    pub fn wait_for_seconds(&mut self, seconds: u32, reason: &str) -> Result<(), String> {
        if self.status != GoalStatus::Active {
            return Err("no active goal".to_owned());
        }
        if seconds == 0 {
            return Err("seconds must be a positive integer".to_owned());
        }
        self.waiting = true;
        self.waiting_seconds = Some(seconds);
        self.waiting_reason = Some(reason.to_owned());
        Ok(())
    }

    /// Clear any wait barrier, returning whether one was active.
    pub fn stop_waiting(&mut self) -> bool {
        let was_waiting = self.waiting;
        self.waiting = false;
        self.waiting_seconds = None;
        self.waiting_reason = None;
        was_waiting
    }

    /// Reactivate a paused or done goal with its remaining turn budget.
    pub fn resume(&mut self) -> bool {
        if self.status == GoalStatus::Cleared {
            return false;
        }
        self.status = GoalStatus::Active;
        self.paused_reason = None;
        self.stop_waiting();
        true
    }

    /// Evaluate one turn against the goal.
    ///
    /// A wait barrier returns before burning a turn or judging. A completed
    /// turn with no reply increments `turns_used` and then pauses with
    /// [`NO_REPLY_PAUSE`] instead of asking the judge to grade Hermes' own
    /// notice. Any other reply goes to `judge`.
    #[must_use]
    pub fn evaluate_after_turn<J>(&mut self, last_response: &str, judge: J) -> GoalDecision
    where
        J: FnOnce(&str) -> GoalVerdict,
    {
        if self.status != GoalStatus::Active {
            return GoalDecision::inactive(self.status);
        }
        if self.waiting {
            return GoalDecision {
                status: self.status,
                should_continue: false,
                continuation_prompt: None,
                verdict: "wait".to_owned(),
                reason: self
                    .waiting_reason
                    .clone()
                    .unwrap_or_else(|| "waiting".to_owned()),
                message: String::new(),
            };
        }
        self.turns_used = self.turns_used.saturating_add(1);
        if last_response.trim().is_empty() {
            self.status = GoalStatus::Paused;
            self.paused_reason = Some("the model gave no reply".to_owned());
            return GoalDecision {
                status: self.status,
                should_continue: false,
                continuation_prompt: None,
                verdict: "no_reply".to_owned(),
                reason: "empty response".to_owned(),
                message: NO_REPLY_PAUSE.to_owned(),
            };
        }
        match judge(last_response) {
            GoalVerdict::Continue(reason) => {
                if self.turns_used >= self.max_turns {
                    self.status = GoalStatus::Paused;
                    self.paused_reason = Some("turn budget exhausted".to_owned());
                    return GoalDecision {
                        status: self.status,
                        should_continue: false,
                        continuation_prompt: None,
                        verdict: "continue".to_owned(),
                        reason: "turn budget exhausted".to_owned(),
                        message: "Goal paused: turn budget exhausted.".to_owned(),
                    };
                }
                GoalDecision {
                    status: self.status,
                    should_continue: true,
                    continuation_prompt: Some("Continue working toward the goal.".to_owned()),
                    verdict: "continue".to_owned(),
                    reason,
                    message: String::new(),
                }
            }
            GoalVerdict::Done(reason) => {
                self.status = GoalStatus::Done;
                let message = format!("Goal achieved: {reason}");
                GoalDecision {
                    status: self.status,
                    should_continue: false,
                    continuation_prompt: None,
                    verdict: "done".to_owned(),
                    reason,
                    message,
                }
            }
            GoalVerdict::Wait(reason) => {
                self.waiting = true;
                self.waiting_reason = Some(reason.clone());
                self.waiting_seconds = None;
                GoalDecision {
                    status: self.status,
                    should_continue: false,
                    continuation_prompt: None,
                    verdict: "wait".to_owned(),
                    reason,
                    message: String::new(),
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn completed_turn(turn_exit_reason: Option<&str>) -> ProxyTurnResult {
        ProxyTurnResult {
            final_response: Some("Hermes notice".to_owned()),
            completed: Some(true),
            turn_exit_reason: turn_exit_reason.map(str::to_owned),
            ..ProxyTurnResult::default()
        }
    }

    #[test]
    fn goal_wake_round_reads_goal_admission_identity() {
        let wake = r#"["goal-continuation","telegram","round-7:nonce-1"]"#;
        assert_eq!(
            goal_wake_round(Some(wake)),
            (true, Some("round-7".to_owned()))
        );
        let bare = r#"["goal-continuation","telegram","nonce-1"]"#;
        assert_eq!(goal_wake_round(Some(bare)), (true, None));
        let heartbeat = r#"["heartbeat","telegram","round-7:nonce-1"]"#;
        assert_eq!(goal_wake_round(Some(heartbeat)), (false, None));
        assert_eq!(goal_wake_round(Some("not-json")), (false, None));
        assert_eq!(
            goal_wake_round(Some(r#"["goal-continuation"]"#)),
            (false, None)
        );
        assert_eq!(goal_wake_round(None), (false, None));

        assert!(goal_wake_for_event(Some("round-7"), None));
        assert!(goal_wake_for_event(None, Some(wake)));
        assert!(!goal_wake_for_event(Some(""), Some("plain-message")));
    }

    #[test]
    fn ended_without_reply_only_counts_completed_empty_ends() {
        assert!(ended_without_reply(
            Some(&completed_turn(Some("empty_response_exhausted"))),
            false
        ));
        assert!(!ended_without_reply(
            Some(&completed_turn(Some("notification_no_reply"))),
            false
        ));
        assert!(ended_without_reply(
            Some(&completed_turn(Some("notification_no_reply"))),
            true
        ));
        assert!(!ended_without_reply(
            Some(&completed_turn(Some("text_response"))),
            true
        ));

        let mut failed = completed_turn(Some("empty_response_exhausted"));
        failed.failed = true;
        assert!(!ended_without_reply(Some(&failed), true));

        let mut interrupted = completed_turn(Some("empty_response_exhausted"));
        interrupted.interrupted = true;
        assert!(!ended_without_reply(Some(&interrupted), true));

        let mut partial = completed_turn(Some("empty_response_exhausted"));
        partial.partial = true;
        assert!(!ended_without_reply(Some(&partial), true));

        let mut unfinished = completed_turn(Some("empty_response_exhausted"));
        unfinished.completed = Some(false);
        assert!(!ended_without_reply(Some(&unfinished), true));

        let mut errored = completed_turn(Some("empty_response_exhausted"));
        errored.error = Some("provider down".to_owned());
        assert!(!ended_without_reply(Some(&errored), true));

        let empty_text = completed_turn(None);
        assert!(!ended_without_reply(Some(&empty_text), false));
        assert!(!ended_without_reply(None, true));

        assert!(post_turn_no_reply(
            Some(&completed_turn(Some("empty_response_exhausted"))),
            false,
            false
        ));
        assert!(!post_turn_no_reply(
            Some(&completed_turn(Some("empty_response_exhausted"))),
            false,
            true
        ));
    }

    #[test]
    fn a_goal_turn_with_no_reply_pauses_and_informs_the_user() {
        assert!(NO_REPLY_PAUSE.starts_with('\u{23f8}'));
        assert!(NO_REPLY_PAUSE.contains("Goal paused"));
        assert!(NO_REPLY_PAUSE.contains("without a reply"));
        assert!(NO_REPLY_PAUSE.contains("/goal resume"));
        assert!(NO_REPLY_PAUSE.contains("/model"));
        assert!(NO_REPLY_PAUSE.contains("/goal clear"));

        let mut goal = GoalState::active("ship the patch");
        let judge_called = Cell::new(false);
        let decision = goal.evaluate_after_turn("", |_response| {
            judge_called.set(true);
            GoalVerdict::Continue("should not judge".to_owned())
        });
        assert_eq!(goal.status, GoalStatus::Paused);
        assert_eq!(goal.turns_used, 1);
        assert_eq!(
            goal.paused_reason.as_deref(),
            Some("the model gave no reply")
        );
        assert!(!judge_called.get());
        assert_eq!(decision.status, GoalStatus::Paused);
        assert!(!decision.should_continue);
        assert_eq!(decision.verdict, "no_reply");
        assert_eq!(decision.reason, "empty response");
        assert_eq!(decision.message, NO_REPLY_PAUSE);

        // Resume clears the pause and remaining budget still permits a turn.
        assert!(goal.resume());
        assert_eq!(goal.status, GoalStatus::Active);
        assert_eq!(goal.paused_reason, None);
        let decision = goal.evaluate_after_turn("wrote half of it", |_response| {
            GoalVerdict::Continue("finish the tests".to_owned())
        });
        assert_eq!(goal.turns_used, 2);
        assert!(decision.should_continue);
        assert_eq!(decision.verdict, "continue");
        assert!(decision.continuation_prompt.is_some());
    }

    #[test]
    fn a_goal_on_hold_stays_active_when_the_model_gives_no_reply() {
        let mut goal = GoalState::active("wait for the rollout");
        goal.wait_for_seconds(30, "rate limited").unwrap();
        let judge_called = Cell::new(false);
        let decision = goal.evaluate_after_turn("", |_response| {
            judge_called.set(true);
            GoalVerdict::Continue("should not judge".to_owned())
        });
        assert_eq!(goal.status, GoalStatus::Active);
        assert_eq!(goal.turns_used, 0);
        assert_eq!(goal.paused_reason, None);
        assert!(!judge_called.get());
        assert!(!decision.should_continue);
        assert_eq!(decision.verdict, "wait");
        assert_eq!(decision.reason, "rate limited");
        assert!(goal.stop_waiting());
        assert_eq!(goal.waiting_seconds, None);
    }

    #[test]
    fn gateway_hook_skips_failed_turns_and_pauses_silent_goal_wakes() {
        let failed = ProxyTurnResult {
            final_response: Some("The run failed.".to_owned()),
            failed: true,
            completed: Some(true),
            ..ProxyTurnResult::default()
        };
        let no_reply = post_turn_no_reply(Some(&failed), false, false);
        assert!(!no_reply);
        assert!(!post_turn_hook_needed(no_reply, "The run failed.", true));
        let mut active = GoalState::active("still running");
        let decision =
            active.evaluate_after_turn("", |_response| GoalVerdict::Done("unexpected".to_owned()));
        assert_eq!(active.status, GoalStatus::Paused);
        assert_eq!(decision.verdict, "no_reply");

        let quiet_notice = completed_turn(Some("notification_no_reply"));
        let non_goal_no_reply = post_turn_no_reply(Some(&quiet_notice), false, false);
        assert!(!non_goal_no_reply);
        assert!(!post_turn_hook_needed(non_goal_no_reply, "", false));

        let goal_wake = goal_wake_for_event(
            None,
            Some(r#"["goal-continuation","telegram","round-7:nonce-1"]"#),
        );
        let goal_non_reply = post_turn_no_reply(Some(&quiet_notice), goal_wake, false);
        assert!(goal_non_reply);
        assert!(post_turn_hook_needed(goal_non_reply, "", false));
        assert_eq!(
            post_turn_goal_action(goal_non_reply, true, "Hermes notice"),
            PostTurnGoalAction::PauseForNoReply
        );

        let mut goal = GoalState::active("ship the patch");
        let judge_called = Cell::new(false);
        let decision = goal.evaluate_after_turn("", |_response| {
            judge_called.set(true);
            GoalVerdict::Continue("should not judge".to_owned())
        });
        assert!(!judge_called.get());
        assert_eq!(decision.message, NO_REPLY_PAUSE);
        assert_eq!(goal.status, GoalStatus::Paused);

        let exhausted = completed_turn(Some("empty_response_exhausted"));
        let no_reply = post_turn_no_reply(Some(&exhausted), false, false);
        assert!(no_reply);
        assert_eq!(
            post_turn_goal_action(no_reply, true, "Hermes notice"),
            PostTurnGoalAction::PauseForNoReply
        );
        assert_eq!(
            post_turn_goal_action(false, true, "wrote half of it"),
            PostTurnGoalAction::Judge("wrote half of it".to_owned())
        );
        assert_eq!(
            post_turn_goal_action(false, true, "   "),
            PostTurnGoalAction::Skip
        );
    }

    #[test]
    fn cli_and_tui_pass_an_empty_reply_only_for_an_active_goal() {
        assert_eq!(
            cli_goal_evaluation_response(true, true, false, "Hermes notice"),
            Some(String::new())
        );
        assert_eq!(
            cli_goal_evaluation_response(true, true, true, "Hermes notice"),
            Some(String::new())
        );
        assert_eq!(
            cli_goal_evaluation_response(true, false, true, "Hermes notice"),
            None
        );
        assert_eq!(cli_goal_evaluation_response(true, false, false, ""), None);
        assert_eq!(
            cli_goal_evaluation_response(true, false, false, "real reply"),
            Some("real reply".to_owned())
        );
        assert_eq!(
            cli_goal_evaluation_response(false, true, false, "old reply"),
            Some("old reply".to_owned())
        );

        assert_eq!(
            tui_goal_evaluation_response(true, true, "Hermes notice"),
            ""
        );
        assert_eq!(
            tui_goal_evaluation_response(true, false, "real reply"),
            "real reply"
        );
        assert_eq!(
            tui_goal_evaluation_response(false, true, "Hermes notice"),
            "Hermes notice"
        );
    }
}
