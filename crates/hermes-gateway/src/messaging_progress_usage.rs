//! Tool-progress lines, session usage, and clarify drafts for messaging
//! chats that a local viewer may also have open.
//!
//! Three rules of the progress loop live here as pure state over an injected
//! clock:
//!
//! * a tool line held back by the edit throttle is still delivered once the
//!   throttle opens, even when no further tool event arrives;
//! * with one message per tool (`tool_progress_grouping: separate`) nothing is
//!   edited, so a throttled line is sent after its wait instead of waiting
//!   for a later batch, and a turn that ends while lines wait sends the held
//!   line and everything still queued, in order, as one message;
//! * nothing is delivered after a stop or inside a flood-control wait, and a
//!   bubble already showing its text is not edited again;
//! * nothing is handed out while an earlier delivery still waits to be
//!   fetched or for the platform's answer, so lines keep their order and the
//!   interval between two sends holds.
//!
//! Session usage frames are published for every turn, not only for a local
//! viewer's, and carry the session's own compaction count. A chat opened in
//! the desktop app receives its usage snapshot with the resume reply, and a
//! failed usage read never drops the chat's model and effort from that reply.
//! The finished commentary a clarify card refers to reaches the session's
//! viewers as well as the chat itself.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::time::Duration;

use hermes_core::TokenUsage;
use serde::Serialize;
use serde_json::Value;

/// Minimum time between two progress deliveries (chat-platform flood control).
pub const EDIT_INTERVAL: Duration = Duration::from_millis(1_500);

/// Delay before the idle loop looks at the clock again.
pub const POLL_INTERVAL: Duration = Duration::from_millis(300);

/// How tool lines reach the chat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressGrouping {
    /// Every tool line joins one bubble, which is edited as lines arrive.
    Bubble,
    /// One message per tool line; nothing is edited.
    Separate,
}

/// Whether the turn the progress loop serves is still going.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnState {
    /// The turn is running.
    Running,
    /// The turn ended normally; lines still owed are delivered.
    Ended,
    /// The turn was stopped or interrupted; nothing more is rendered.
    Stopped,
}

/// One platform call the progress loop asks its caller to perform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delivery {
    /// Send `text` as a new message.
    Send(String),
    /// Replace the text of the bubble with `message_id`.
    Edit {
        /// Identifier the platform answered the bubble's send with.
        message_id: String,
        /// Text the bubble shows afterwards.
        text: String,
    },
}

/// What the progress loop wants next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProgressStep {
    /// A delivery is ready; fetch it with [`ToolProgress::take_delivery`].
    Deliver,
    /// Nothing is due; call again at or after `now + this`.
    Wait(Duration),
    /// The turn is over and nothing more is delivered.
    Finished,
}

/// State of one turn's tool-progress loop.
///
/// `now` is any monotonic clock reading; the state never reads a clock itself.
#[derive(Debug)]
pub struct ToolProgress {
    grouping: ProgressGrouping,
    queue: VecDeque<String>,
    bubble: Vec<String>,
    message_id: Option<String>,
    shown: Option<String>,
    held: Vec<String>,
    flood_until: Option<Duration>,
    last_delivery: Option<Duration>,
    /// The delivery the last [`ProgressStep::Deliver`] announced, not yet
    /// fetched.
    pending: Option<Delivery>,
    /// The delivery fetched last, waiting for the platform's answer.
    in_flight: Option<Delivery>,
    /// The loop ended in a stop or a flood-control wait. It is terminal:
    /// nothing is queued or delivered afterwards.
    stopped: bool,
}

impl ToolProgress {
    /// Start the loop for one turn.
    pub fn new(grouping: ProgressGrouping) -> Self {
        Self {
            grouping,
            queue: VecDeque::new(),
            bubble: Vec::new(),
            message_id: None,
            shown: None,
            held: Vec::new(),
            flood_until: None,
            last_delivery: None,
            pending: None,
            in_flight: None,
            stopped: false,
        }
    }

    /// Queue one tool-progress line. Nothing is queued once the loop
    /// stopped.
    pub fn queue_line(&mut self, line: impl Into<String>) {
        if !self.stopped {
            self.queue.push_back(line.into());
        }
    }

    /// Hold every delivery until `until` (a flood-control refusal).
    pub fn hold_until(&mut self, until: Duration) {
        self.flood_until = Some(until);
    }

    fn held_back(&self, now: Duration) -> bool {
        self.flood_until.is_some_and(|until| until > now)
    }

    fn throttle_open(&self, now: Duration) -> bool {
        self.last_delivery
            .is_none_or(|last| now.saturating_sub(last) >= EDIT_INTERVAL)
            && !self.held_back(now)
    }

    fn remaining(&self, now: Duration) -> Duration {
        let edit = self.last_delivery.map_or(Duration::ZERO, |last| {
            EDIT_INTERVAL.saturating_sub(now.saturating_sub(last))
        });
        let flood = self
            .flood_until
            .map_or(Duration::ZERO, |until| until.saturating_sub(now));
        edit.max(flood)
    }

    fn bubble_text(&self) -> String {
        self.bubble.join("\n")
    }

    /// Advance the loop to `now`.
    pub fn step(&mut self, now: Duration, turn: TurnState) -> ProgressStep {
        // A stop is terminal: a later step, whichever turn state it
        // reports, hands out nothing, not even text a bubble has not
        // confirmed.
        if self.stopped || turn == TurnState::Stopped {
            self.drain();
            return ProgressStep::Finished;
        }
        // A delivery not yet fetched, or one the platform has not answered,
        // comes first: nothing is handed out around it.
        if self.pending.is_some() || self.in_flight.is_some() {
            return ProgressStep::Wait(POLL_INTERVAL);
        }
        if turn == TurnState::Ended {
            return self.finish(now);
        }
        if self.throttle_open(now) {
            match self.grouping {
                ProgressGrouping::Bubble => {
                    self.bubble.append(&mut self.held);
                    self.bubble.extend(self.queue.drain(..));
                    if self.message_id.is_some()
                        && self.shown.as_deref() == Some(self.bubble_text().as_str())
                    {
                        return ProgressStep::Wait(POLL_INTERVAL);
                    }
                    if self.bubble.is_empty() {
                        return ProgressStep::Wait(POLL_INTERVAL);
                    }
                }
                ProgressGrouping::Separate => {
                    if self.held.is_empty() {
                        if self.queue.is_empty() {
                            return ProgressStep::Wait(POLL_INTERVAL);
                        }
                        self.held.extend(self.queue.drain(..1));
                    }
                }
            }
            return self.request();
        }
        // Owed: the held line is shown once the throttle opens, even if no
        // further tool event arrives.
        if self.held.is_empty()
            && let Some(line) = self.queue.pop_front()
        {
            self.held.push(line);
        }
        ProgressStep::Wait(self.remaining(now))
    }

    fn request(&mut self) -> ProgressStep {
        let delivery = match self.grouping {
            ProgressGrouping::Bubble => match self.message_id.clone() {
                Some(message_id) => Delivery::Edit {
                    message_id,
                    text: self.bubble_text(),
                },
                None => Delivery::Send(self.bubble_text()),
            },
            ProgressGrouping::Separate => {
                let Some(line) = self.held.first().cloned() else {
                    return ProgressStep::Finished;
                };
                self.held.remove(0);
                Delivery::Send(line)
            }
        };
        self.pending = Some(delivery);
        ProgressStep::Deliver
    }

    fn finish(&mut self, now: Duration) -> ProgressStep {
        match self.grouping {
            ProgressGrouping::Separate => {
                self.held.extend(self.queue.drain(..));
                if self.held.is_empty() {
                    return ProgressStep::Finished;
                }
                self.held = vec![self.held.join("\n")];
            }
            ProgressGrouping::Bubble => {
                self.bubble.append(&mut self.held);
                self.bubble.extend(self.queue.drain(..));
                if self.bubble.is_empty() {
                    return ProgressStep::Finished;
                }
            }
        }
        if self.held_back(now) {
            self.drain();
            return ProgressStep::Finished;
        }
        if self.grouping == ProgressGrouping::Bubble
            && self.message_id.is_some()
            && self.shown.as_deref() == Some(self.bubble_text().as_str())
        {
            return ProgressStep::Finished;
        }
        self.request()
    }

    /// Drop every line still owed, the text a bubble has not confirmed, and
    /// any delivery not yet fetched, then end the loop: nothing is
    /// delivered after a stop or inside a flood-control wait.
    fn drain(&mut self) {
        self.stopped = true;
        self.queue.clear();
        self.held.clear();
        self.bubble.clear();
        self.pending = None;
    }

    /// The delivery the last [`ProgressStep::Deliver`] announced.
    ///
    /// It stays in flight until [`ToolProgress::confirm`]: the loop hands out
    /// nothing else until then.
    pub fn take_delivery(&mut self) -> Option<Delivery> {
        let delivery = self.pending.take()?;
        self.in_flight = Some(delivery.clone());
        Some(delivery)
    }

    /// Record the platform's answer to the delivery [`ToolProgress::take_delivery`]
    /// returned: `Ok(Some(id))` for a send, `Ok(None)` for an edit, `Err`
    /// when the platform refused. Nothing is recorded without a delivery in
    /// flight.
    pub fn confirm(&mut self, now: Duration, answer: Result<Option<String>, ()>) {
        let Some(delivery) = self.in_flight.take() else {
            return;
        };
        if answer.is_err() {
            return;
        }
        self.last_delivery = Some(now);
        match delivery {
            Delivery::Send(text) => {
                if let Some(id) = answer.ok().flatten() {
                    self.message_id = Some(id);
                }
                self.shown = Some(text);
            }
            Delivery::Edit { message_id, text } => {
                self.message_id = Some(message_id);
                self.shown = Some(text);
            }
        }
    }
}

/// The session-cumulative counters one `session.usage` frame carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct SessionUsage {
    /// Prompt tokens billed.
    pub input_tokens: u64,
    /// Completion tokens billed.
    pub output_tokens: u64,
    /// Prompt tokens served from the cache.
    pub cache_read_tokens: u64,
    /// Prompt tokens written to the cache.
    pub cache_write_tokens: u64,
    /// Reasoning tokens the provider reported separately.
    pub reasoning_tokens: u64,
    /// Context of the last request, in tokens.
    pub context_tokens: u64,
    /// Window the context is measured against.
    pub context_length: u64,
    /// Compactions the session has performed.
    pub compression_count: u32,
}

impl SessionUsage {
    /// Counters of the last provider reply.
    pub fn from_tokens(tokens: &TokenUsage) -> Self {
        Self {
            input_tokens: tokens.input_tokens,
            output_tokens: tokens.output_tokens,
            cache_read_tokens: tokens.cache_read_tokens,
            cache_write_tokens: tokens.cache_write_tokens,
            reasoning_tokens: tokens.reasoning_tokens,
            ..Self::default()
        }
    }

    /// Share of the prompt served from the cache, as a whole percent.
    #[must_use]
    pub fn cache_hit_rate(&self) -> Option<u64> {
        let prompt = self
            .input_tokens
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens);
        if prompt == 0 {
            return None;
        }
        Some(self.cache_read_tokens.saturating_mul(100) / prompt)
    }

    /// Share of the context window in use, as a whole percent.
    #[must_use]
    pub fn context_percent(&self) -> Option<u64> {
        if self.context_length == 0 {
            return None;
        }
        Some(self.context_tokens.saturating_mul(100) / self.context_length)
    }
}

/// The counters a live frame or the resume snapshot carries.
///
/// A messaging turn's agent is never seeded with the session's compaction
/// count, so an owner that knows it wins: the frames must agree with the
/// snapshot a viewer opened on.
#[must_use]
pub fn live_stats(agent: SessionUsage, owner_compression_count: Option<u32>) -> SessionUsage {
    SessionUsage {
        compression_count: owner_compression_count.unwrap_or(agent.compression_count),
        ..agent
    }
}

/// Whether the step callback publishes a usage frame after `iteration`.
///
/// Every step after the first follows a finished API call, and every turn
/// publishes: a messaging chat opened in a local viewer reads the same
/// frames a local route's own viewer does.
#[must_use]
pub const fn publishes_step_usage(iteration: u32) -> bool {
    iteration > 1
}

/// Build the reply a viewer receives when it opens a messaging chat.
///
/// `read_usage` is the session's usage read. A failed read never fails the
/// open: the chat's model and effort are returned without the counters.
pub fn messaging_resume_reply(
    info: Value,
    read_usage: impl FnOnce() -> Result<SessionUsage, ()>,
) -> Value {
    let Ok(usage) = read_usage() else {
        return info;
    };
    let mut reply = info;
    if let Value::Object(fields) = &mut reply {
        fields.insert(
            "usage".to_owned(),
            serde_json::to_value(usage).unwrap_or(Value::Null),
        );
    }
    reply
}

/// Who may receive the finished commentary a clarify card refers to.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClarifyDraftRoute {
    /// A viewer watches the session's event stream.
    pub viewers_present: bool,
    /// The session is a local chat, whose adapter sends nothing.
    pub local_viewer_route: bool,
    /// The chat's own stream consumer already took the deltas.
    pub chat_saw_deltas: bool,
    /// A chat adapter can send the draft.
    pub adapter_present: bool,
    /// The chat accepts automatic notices.
    pub automatic_notices_allowed: bool,
    /// The viewer is finite (`chat -q`): it answers clarify headless.
    pub finite_viewer: bool,
}

/// Where a clarify draft is delivered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClarifyDraftDelivery {
    /// Nowhere: nothing to send, the turn is over, or nobody can receive it.
    Nothing,
    /// The session's viewers alone.
    Viewers,
    /// The chat app alone.
    Chat,
    /// The session's viewers and the chat app.
    ViewersAndChat,
}

/// Decide where the commentary written beside a `clarify` call goes.
///
/// The draft is sent before the card, so the card never lands above its
/// explanation. A Telegram chat open in the desktop app has viewers too; the
/// chat itself still gets the text unless it already streamed the deltas.
#[must_use]
pub fn clarify_draft_delivery(
    route: ClarifyDraftRoute,
    text: &str,
    run_current: bool,
) -> ClarifyDraftDelivery {
    if text.trim().is_empty() || !run_current || route.finite_viewer {
        return ClarifyDraftDelivery::Nothing;
    }
    let to_chat = !route.local_viewer_route
        && !route.chat_saw_deltas
        && route.adapter_present
        && route.automatic_notices_allowed;
    match (route.viewers_present, to_chat) {
        (true, true) => ClarifyDraftDelivery::ViewersAndChat,
        (true, false) => ClarifyDraftDelivery::Viewers,
        (false, true) => ClarifyDraftDelivery::Chat,
        (false, false) => ClarifyDraftDelivery::Nothing,
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::unchecked_time_subtraction
)]
mod tests {
    use super::*;

    const SECOND: Duration = Duration::from_secs(1);

    fn open_bubble(grouping: ProgressGrouping) -> (ToolProgress, Vec<String>, Vec<String>) {
        let mut progress = ToolProgress::new(grouping);
        let mut sent = Vec::new();
        let edits = Vec::new();
        progress.queue_line("first tool");
        assert_eq!(
            progress.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Deliver
        );
        match progress.take_delivery().unwrap() {
            Delivery::Send(text) => sent.push(text),
            Delivery::Edit { .. } => panic!("the first line opens the bubble"),
        }
        progress.confirm(Duration::ZERO, Ok(Some("m1".to_owned())));
        (progress, sent, edits)
    }

    /// Run every due step at `now`, recording the platform's answers.
    fn run_due(
        progress: &mut ToolProgress,
        now: Duration,
        sent: &mut Vec<String>,
        edits: &mut Vec<String>,
    ) {
        while progress.step(now, TurnState::Running) == ProgressStep::Deliver {
            match progress.take_delivery().unwrap() {
                Delivery::Send(text) => {
                    sent.push(text);
                    let id = format!("m{}", sent.len());
                    progress.confirm(now, Ok(Some(id)));
                }
                Delivery::Edit { text, .. } => {
                    edits.push(text);
                    progress.confirm(now, Ok(None));
                }
            }
        }
    }

    #[test]
    fn a_throttled_line_is_shown_while_its_tool_still_runs() {
        let (mut progress, mut sent, mut edits) = open_bubble(ProgressGrouping::Bubble);
        progress.queue_line("second tool");
        assert_eq!(
            progress.step(Duration::from_millis(500), TurnState::Running),
            ProgressStep::Wait(EDIT_INTERVAL - Duration::from_millis(500))
        );
        // No third event follows; the held line is still delivered.
        run_due(&mut progress, EDIT_INTERVAL, &mut sent, &mut edits);
        assert_eq!(
            progress.step(SECOND * 3, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(edits, ["first tool\nsecond tool"]);
        assert_eq!(sent, ["first tool"]);
    }

    #[test]
    fn a_line_queued_as_an_idle_turn_ends_is_flushed_unless_interrupted() {
        let (mut progress, _, mut edits) = open_bubble(ProgressGrouping::Bubble);
        progress.queue_line("second tool");
        assert_eq!(
            progress.step(SECOND, TurnState::Ended),
            ProgressStep::Deliver
        );
        match progress.take_delivery() {
            Some(Delivery::Edit { text, .. }) => edits.push(text),
            other => panic!("expected one edit, got {other:?}"),
        }
        assert_eq!(edits, ["first tool\nsecond tool"]);
        assert_eq!(
            progress.step(SECOND, TurnState::Stopped),
            ProgressStep::Finished
        );

        let (mut progress, _, _) = open_bubble(ProgressGrouping::Bubble);
        progress.queue_line("second tool");
        assert_eq!(
            progress.step(SECOND, TurnState::Stopped),
            ProgressStep::Finished
        );
        assert_eq!(
            progress.step(SECOND * 9, TurnState::Ended),
            ProgressStep::Finished
        );
    }

    #[test]
    fn a_stop_is_terminal_and_never_redelivers_bubble_text() {
        let mut progress = ToolProgress::new(ProgressGrouping::Bubble);
        progress.queue_line("x");
        assert_eq!(
            progress.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Deliver
        );
        // The bubble was never fetched, so its text is unconfirmed: a later
        // step, whichever turn state it reports, must not offer it again.
        assert_eq!(
            progress.step(Duration::ZERO, TurnState::Stopped),
            ProgressStep::Finished
        );
        assert_eq!(progress.take_delivery(), None);
        for turn in [TurnState::Ended, TurnState::Running, TurnState::Stopped] {
            assert_eq!(
                progress.step(SECOND * 9, turn),
                ProgressStep::Finished,
                "{turn:?}"
            );
            assert_eq!(progress.take_delivery(), None, "{turn:?}");
        }
        // A line queued after the stop is not delivered either.
        progress.queue_line("late");
        assert_eq!(
            progress.step(SECOND * 10, TurnState::Ended),
            ProgressStep::Finished
        );

        // Text that waits for an edit of a confirmed bubble is never
        // delivered after a stop.
        let (mut confirmed, sent, edits) = open_bubble(ProgressGrouping::Bubble);
        confirmed.queue_line("second tool");
        assert_eq!(
            confirmed.step(SECOND, TurnState::Stopped),
            ProgressStep::Finished
        );
        assert_eq!(
            confirmed.step(SECOND * 2, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(sent, ["first tool"]);
        assert!(edits.is_empty());

        // A delivery the platform answers after the stop revives nothing.
        let mut answered = ToolProgress::new(ProgressGrouping::Bubble);
        answered.queue_line("x");
        assert_eq!(
            answered.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Deliver
        );
        assert_eq!(
            answered.take_delivery(),
            Some(Delivery::Send("x".to_owned()))
        );
        assert_eq!(
            answered.step(Duration::ZERO, TurnState::Stopped),
            ProgressStep::Finished
        );
        answered.confirm(Duration::ZERO, Ok(Some("m1".to_owned())));
        answered.queue_line("y");
        assert_eq!(
            answered.step(SECOND * 9, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(answered.take_delivery(), None);

        // A flood-control wait at the end of a turn drops the lines for good.
        let (mut flooded, sent, _) = open_bubble(ProgressGrouping::Bubble);
        flooded.queue_line("second tool");
        flooded.hold_until(SECOND * 30);
        assert_eq!(
            flooded.step(SECOND * 5, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(
            flooded.step(SECOND * 60, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(sent, ["first tool"]);
    }

    #[test]
    fn a_single_tool_turn_ends_without_a_redundant_edit() {
        let (mut progress, sent, edits) = open_bubble(ProgressGrouping::Bubble);
        assert_eq!(
            progress.step(SECOND, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!((sent.len(), edits.len()), (1, 0));
    }

    #[test]
    fn one_message_per_tool_sends_every_rapid_line() {
        let (mut progress, mut sent, mut edits) = open_bubble(ProgressGrouping::Separate);
        progress.queue_line("second tool");
        progress.queue_line("third tool");
        assert_eq!(
            progress.step(Duration::from_millis(100), TurnState::Running),
            ProgressStep::Wait(EDIT_INTERVAL - Duration::from_millis(100))
        );
        run_due(&mut progress, EDIT_INTERVAL, &mut sent, &mut edits);
        run_due(&mut progress, SECOND * 3, &mut sent, &mut edits);
        assert_eq!(sent, ["first tool", "second tool", "third tool"]);
        assert!(edits.is_empty());
    }

    #[test]
    fn one_message_per_tool_keeps_the_last_lines_when_the_turn_ends_early() {
        // Both later lines are still unsent: they leave as one message, in order.
        let (mut progress, sent, _) = open_bubble(ProgressGrouping::Separate);
        progress.queue_line("second tool");
        progress.queue_line("third tool");
        assert_eq!(
            progress.step(Duration::from_millis(100), TurnState::Ended),
            ProgressStep::Deliver
        );
        assert_eq!(
            progress.take_delivery(),
            Some(Delivery::Send("second tool\nthird tool".to_owned()))
        );
        assert_eq!(sent, ["first tool"]);

        // The last line waits out the throttle and is sent on its own.
        let (mut progress, mut sent, _) = open_bubble(ProgressGrouping::Separate);
        progress.queue_line("second tool");
        progress.queue_line("third tool");
        run_due(&mut progress, EDIT_INTERVAL, &mut sent, &mut Vec::new());
        assert_eq!(sent, ["first tool", "second tool"]);
        run_due(&mut progress, SECOND * 3, &mut sent, &mut Vec::new());
        assert_eq!(sent, ["first tool", "second tool", "third tool"]);
    }

    #[test]
    fn nothing_is_sent_inside_a_flood_control_wait() {
        let (mut progress, sent, _) = open_bubble(ProgressGrouping::Separate);
        progress.queue_line("second tool");
        progress.hold_until(SECOND * 30);
        assert_eq!(
            progress.step(SECOND * 5, TurnState::Ended),
            ProgressStep::Finished
        );
        assert_eq!(sent, ["first tool"]);
    }

    #[test]
    fn a_delivery_in_flight_holds_back_the_next_line() {
        let mut progress = ToolProgress::new(ProgressGrouping::Separate);
        progress.queue_line("first tool");
        progress.queue_line("second tool");
        assert_eq!(
            progress.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Deliver
        );
        assert_eq!(
            progress.take_delivery(),
            Some(Delivery::Send("first tool".to_owned()))
        );
        // The platform has not answered: nothing is handed out while the turn
        // runs or ends, although a line waits and the throttle is open.
        assert_eq!(
            progress.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Wait(POLL_INTERVAL)
        );
        assert_eq!(
            progress.step(SECOND * 9, TurnState::Ended),
            ProgressStep::Wait(POLL_INTERVAL)
        );
        assert_eq!(progress.take_delivery(), None);
        progress.confirm(Duration::ZERO, Ok(Some("m1".to_owned())));
        assert_eq!(
            progress.step(SECOND * 9, TurnState::Ended),
            ProgressStep::Deliver
        );
        assert_eq!(
            progress.take_delivery(),
            Some(Delivery::Send("second tool".to_owned()))
        );
        progress.confirm(SECOND * 9, Ok(Some("m2".to_owned())));

        // Nothing is queued: an open throttle waits instead of asking for a line.
        let mut idle = ToolProgress::new(ProgressGrouping::Separate);
        assert_eq!(
            idle.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Wait(POLL_INTERVAL)
        );

        // A stop withdraws a delivery the caller never fetched.
        let mut stopped = ToolProgress::new(ProgressGrouping::Bubble);
        stopped.queue_line("first tool");
        assert_eq!(
            stopped.step(Duration::ZERO, TurnState::Running),
            ProgressStep::Deliver
        );
        assert_eq!(
            stopped.step(Duration::ZERO, TurnState::Stopped),
            ProgressStep::Finished
        );
        assert_eq!(stopped.take_delivery(), None);
    }

    #[test]
    fn usage_frames_follow_every_turn_and_the_sessions_compaction_count() {
        assert!(!publishes_step_usage(1));
        assert!(publishes_step_usage(2));
        let agent = SessionUsage {
            input_tokens: 10,
            output_tokens: 5,
            cache_read_tokens: 90,
            context_tokens: 2_000,
            context_length: 8_000,
            ..SessionUsage::default()
        };
        assert_eq!(live_stats(agent, Some(3)).compression_count, 3);
        assert_eq!(live_stats(agent, None).compression_count, 0);
        assert_eq!(agent.cache_hit_rate(), Some(90));
        assert_eq!(agent.context_percent(), Some(25));
        assert_eq!(SessionUsage::default().cache_hit_rate(), None);
        assert_eq!(
            SessionUsage::from_tokens(&TokenUsage::default()).input_tokens,
            0
        );
    }

    #[test]
    fn a_failed_usage_read_keeps_the_model_and_effort_in_the_open_reply() {
        let info = serde_json::json!({"model": "gpt-4.1", "effort": "high"});
        let failed = messaging_resume_reply(info.clone(), || Err(()));
        assert_eq!(failed, info);
        let opened = messaging_resume_reply(info, || {
            Ok(SessionUsage {
                cache_read_tokens: 90,
                input_tokens: 10,
                ..SessionUsage::default()
            })
        });
        assert_eq!(opened["model"], "gpt-4.1");
        assert_eq!(opened["effort"], "high");
        assert_eq!(opened["usage"]["cache_read_tokens"], 90);
        assert_eq!(opened["usage"]["compression_count"], 0);
    }

    #[test]
    fn a_telegram_chat_open_in_the_app_shows_the_draft_above_its_question() {
        let route = ClarifyDraftRoute {
            viewers_present: true,
            local_viewer_route: false,
            chat_saw_deltas: false,
            adapter_present: true,
            automatic_notices_allowed: true,
            finite_viewer: false,
        };
        assert_eq!(
            clarify_draft_delivery(route, "Which file?", true),
            ClarifyDraftDelivery::ViewersAndChat
        );
        let local = ClarifyDraftRoute {
            local_viewer_route: true,
            ..route
        };
        assert_eq!(
            clarify_draft_delivery(local, "Which file?", true),
            ClarifyDraftDelivery::Viewers
        );
        // A viewer that took the deltas no longer makes the chat skip the draft.
        let streamed = ClarifyDraftRoute {
            chat_saw_deltas: true,
            ..route
        };
        assert_eq!(
            clarify_draft_delivery(streamed, "Which file?", true),
            ClarifyDraftDelivery::Viewers
        );
        assert_eq!(
            clarify_draft_delivery(route, "  ", true),
            ClarifyDraftDelivery::Nothing
        );
        assert_eq!(
            clarify_draft_delivery(route, "Which file?", false),
            ClarifyDraftDelivery::Nothing
        );
        let finite = ClarifyDraftRoute {
            viewers_present: false,
            finite_viewer: true,
            ..route
        };
        assert_eq!(
            clarify_draft_delivery(finite, "Which file?", true),
            ClarifyDraftDelivery::Nothing
        );
        let chat_only = ClarifyDraftRoute {
            viewers_present: false,
            ..route
        };
        assert_eq!(
            clarify_draft_delivery(chat_only, "Which file?", true),
            ClarifyDraftDelivery::Chat
        );
    }

    #[test]
    fn a_cache_hit_rate_is_computed_over_the_whole_prompt() {
        let usage = SessionUsage {
            input_tokens: 10,
            cache_read_tokens: 60,
            cache_write_tokens: 30,
            ..SessionUsage::default()
        };
        assert_eq!(usage.cache_hit_rate(), Some(60));
        assert_eq!(usage.context_percent(), None);
    }
}
