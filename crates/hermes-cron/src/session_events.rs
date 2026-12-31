//! Live progress for gateway-owned cron sessions. Final delivery stays with
//! the scheduler.
//!
//! A scheduled agent never runs through the interactive turn runner, so it
//! publishes here what that runner publishes for every other gateway-owned
//! turn: structured progress frames to the viewers admitted to the session.
//! The callbacks go on the agent when the first viewer joins, so a run nobody
//! opened is the run it always was. A viewer is an onlooker: the job's answer
//! goes to its delivery target, so text shown through a session is never
//! counted as delivered, and a dropped stream asks again instead of ending on
//! the part a viewer saw. Observer failures and viewer detachment never
//! alter, block, or mutate the scheduled job's execution or outcome.

use std::fmt;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::MutexGuard;
use std::sync::Weak;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use hermes_core::HermesResult;
use hermes_storage::CronJobRecord;
use serde_json::Value;
use serde_json::json;

/// Whether reasoning deltas are shown when a live session sets no preference
/// of its own.
const DEFAULT_SHOW_REASONING: bool = true;

/// Kinds of live progress events a scheduled run publishes to its viewers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionEventKind {
    /// One streamed text delta of the run's reply.
    MessageDelta,
    /// A complete interim assistant message.
    MessageInterim,
    /// A tool call whose arguments are still being generated.
    ToolGenerating,
    /// A tool call about to execute.
    ToolStart,
    /// A tool call that finished.
    ToolComplete,
    /// One reasoning delta.
    ReasoningDelta,
    /// A scheduled turn that failed.
    TurnFailed,
}

impl SessionEventKind {
    /// The wire name of the event kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MessageDelta => "message.delta",
            Self::MessageInterim => "message.interim",
            Self::ToolGenerating => "tool.generating",
            Self::ToolStart => "tool.start",
            Self::ToolComplete => "tool.complete",
            Self::ReasoningDelta => "reasoning.delta",
            Self::TurnFailed => "turn.failed",
        }
    }
}

/// The publishing side of a gateway-owned session claim.
///
/// Implementations own viewer admission and the replay ring; a scheduled run
/// only publishes frames through the generation it holds. A frame whose
/// `generation` is no longer the session's executing generation must be
/// ignored, so a stale claim adds nothing.
pub trait SessionEventAuthority: Send + Sync {
    /// The generation token the authority currently executes for `session_id`.
    fn executing_generation(&self, session_id: &str) -> Option<i64>;

    /// The live session viewers attach to, when one exists for `session_id`.
    fn live_session(&self, session_id: &str) -> Option<Arc<LiveCronSession>>;

    /// Publish one event frame to the viewers of `session_id`.
    ///
    /// An implementation may refuse a frame it cannot deliver; the refusal is
    /// an observer failure the scheduled run ignores.
    fn publish_execution(
        &self,
        session_id: &str,
        generation: i64,
        kind: SessionEventKind,
        payload: Value,
    ) -> HermesResult<()>;
}

/// Viewer state of the live session a scheduled run publishes into.
#[derive(Default)]
pub struct LiveCronSession {
    subscribers: AtomicUsize,
    show_reasoning: Mutex<Option<bool>>,
    verbose_tool_progress: AtomicBool,
    on_viewer: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl fmt::Debug for LiveCronSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LiveCronSession")
            .field("subscribers", &self.subscriber_count())
            .field("show_reasoning", &self.show_reasoning())
            .field("verbose_tool_progress", &self.verbose_tool_progress())
            .field("has_on_viewer", &self.on_viewer().is_some())
            .finish()
    }
}

impl LiveCronSession {
    /// The number of viewers currently attached to the session.
    #[must_use]
    pub fn subscriber_count(&self) -> usize {
        self.subscribers.load(Ordering::SeqCst)
    }

    /// Record a viewer joining the session and fire the join hook.
    ///
    /// The hook fires after the viewer is counted, so a viewer joining while
    /// the hook runs is never missed.
    pub fn viewer_joined(&self) {
        self.subscribers.fetch_add(1, Ordering::SeqCst);
        self.fire_on_viewer();
    }

    /// Record a viewer leaving the session.
    pub fn viewer_left(&self) {
        let _ = self
            .subscribers
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                count.checked_sub(1)
            });
    }

    /// Set the session's own reasoning-display preference, which overrides
    /// the run's display default while it is set.
    pub fn set_show_reasoning(&self, enabled: bool) {
        *lock(&self.show_reasoning) = Some(enabled);
    }

    /// The session's reasoning-display preference, if it set one.
    #[must_use]
    pub fn show_reasoning(&self) -> Option<bool> {
        *lock(&self.show_reasoning)
    }

    /// Set whether tool completions carry their full result text.
    pub fn set_verbose_tool_progress(&self, verbose: bool) {
        self.verbose_tool_progress.store(verbose, Ordering::SeqCst);
    }

    /// Whether tool completions carry their full result text.
    #[must_use]
    pub fn verbose_tool_progress(&self) -> bool {
        self.verbose_tool_progress.load(Ordering::SeqCst)
    }

    /// Install the hook fired when a viewer joins.
    pub fn set_on_viewer(&self, join: Arc<dyn Fn() + Send + Sync>) {
        *lock(&self.on_viewer) = Some(join);
    }

    /// The installed join hook, if any.
    fn on_viewer(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        lock(&self.on_viewer).clone()
    }

    /// Fire the join hook, if one is installed.
    ///
    /// The hook runs outside the lock so a join that touches the session
    /// cannot deadlock against it, and inside [`std::panic::catch_unwind`] so
    /// a panicking observer never aborts or poisons the join: the viewer is
    /// already counted, and the run's execution is untouched.
    pub fn fire_on_viewer(&self) {
        if let Some(join) = self.on_viewer() {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| join()));
            if outcome.is_err() {
                tracing::debug!(
                    "cron session viewer join hook panicked; the observer failure is dropped"
                );
            }
        }
    }
}

/// Live progress publisher wired onto a scheduled run's agent callbacks.
///
/// Every method is infallible from the job's perspective: a failing, stale,
/// or detached observer is dropped without altering, blocking, or mutating
/// the scheduled run.
///
/// The live session is held weakly. The join hook installed on the session
/// holds this wire strongly, so a strong `live` back-reference would form the
/// `LiveCronSession -> on_viewer -> CronSessionEventWire -> LiveCronSession`
/// cycle that keeps a finished session alive forever; upgrading on emit
/// instead keeps the session's own lifetime in charge, and a session dropped
/// under a still-attached run publishes nothing further.
pub struct CronSessionEventWire {
    authority: Arc<dyn SessionEventAuthority>,
    session_id: String,
    generation: i64,
    live: Weak<LiveCronSession>,
    show_reasoning_default: bool,
    shown: Mutex<Vec<String>>,
}

impl fmt::Debug for CronSessionEventWire {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CronSessionEventWire")
            .field("session_id", &self.session_id)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

impl CronSessionEventWire {
    fn new(
        authority: Arc<dyn SessionEventAuthority>,
        session_id: String,
        generation: i64,
        live: &Arc<LiveCronSession>,
        show_reasoning_default: bool,
    ) -> Self {
        Self {
            authority,
            session_id,
            generation,
            live: Arc::downgrade(live),
            show_reasoning_default,
            shown: Mutex::new(Vec::new()),
        }
    }

    /// The live session this wire publishes into, while it still exists.
    ///
    /// A dropped session has no viewers left to show anything to; every
    /// session-derived read falls back to the run's own defaults.
    fn live(&self) -> Option<Arc<LiveCronSession>> {
        self.live.upgrade()
    }

    /// Publish one frame, dropping any observer failure.
    ///
    /// A refused frame is an observer problem: the run neither learns of it
    /// nor waits for it. The publish itself is also panic-isolated, so an
    /// observer that unwinds instead of refusing never aborts or poisons the
    /// scheduled run.
    fn publish(&self, kind: SessionEventKind, payload: Value) {
        let authority = &self.authority;
        let session_id = &self.session_id;
        let generation = self.generation;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            authority.publish_execution(session_id, generation, kind, payload)
        }));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => tracing::debug!(
                session_id = %self.session_id,
                generation = self.generation,
                event = kind.as_str(),
                error = %error,
                "cron session event observer refused a frame"
            ),
            Err(_panic) => tracing::debug!(
                session_id = %self.session_id,
                generation = self.generation,
                event = kind.as_str(),
                "cron session event observer panicked; the frame is dropped"
            ),
        }
    }

    /// Show one streamed text delta to attached viewers, or seal the open
    /// segment with `None`.
    ///
    /// The text is shown and never counted as delivered: the job's answer
    /// goes to its delivery target, so a dropped stream asks again instead of
    /// ending on the part a viewer saw.
    pub fn stream_delta(&self, text: Option<&str>) {
        let Some(text) = text else {
            let mut shown = lock(&self.shown);
            if !shown.is_empty() {
                shown.clear();
                drop(shown);
                self.publish(SessionEventKind::MessageDelta, json!({ "text": null }));
            }
            return;
        };
        lock(&self.shown).push(text.to_owned());
        self.publish(SessionEventKind::MessageDelta, json!({ "text": text }));
    }

    /// Whether text shown through this wire was delivered to the job's own
    /// audience.
    ///
    /// Always `false`: a viewer is an onlooker. Counting shown text as
    /// delivered would make a dropped stream end on the part a viewer saw
    /// instead of asking again.
    #[must_use]
    pub fn counts_as_delivered(&self) -> bool {
        false
    }

    /// Publish a complete interim assistant message, sealing any open
    /// streamed text.
    ///
    /// `already_streamed` says the caller knows the text was shown; the open
    /// segment's own words say the same when this run streamed them.
    pub fn interim_assistant(&self, text: &str, already_streamed: bool) {
        let streamed = {
            let shown = lock(&self.shown);
            shown_words(&shown) == split_words(text)
        };
        lock(&self.shown).clear();
        self.publish(
            SessionEventKind::MessageInterim,
            json!({
                "text": text,
                "already_streamed": already_streamed || streamed,
            }),
        );
    }

    /// Publish a failed scheduled turn without converting it into a reply.
    pub fn turn_failed(&self, error: &str) {
        lock(&self.shown).clear();
        self.publish(
            SessionEventKind::TurnFailed,
            json!({ "failed": true, "error": error }),
        );
    }

    /// Publish one reasoning delta when reasoning display is enabled.
    ///
    /// The live session's own preference wins; without one the run's display
    /// default decides. A session dropped under a still-attached run has no
    /// viewers left, so the default decides there too.
    pub fn reasoning_delta(&self, text: &str) {
        let enabled = self
            .live()
            .and_then(|live| live.show_reasoning())
            .unwrap_or(self.show_reasoning_default);
        if enabled && !text.is_empty() {
            self.publish(SessionEventKind::ReasoningDelta, json!({ "text": text }));
        }
    }

    /// Publish a tool call about to execute.
    pub fn tool_start(&self, call_id: &str, name: &str, arguments: &Value) {
        self.publish(
            SessionEventKind::ToolStart,
            json!({
                "tool_id": call_id,
                "name": name,
                "arguments": arguments,
            }),
        );
    }

    /// Publish a finished tool call with its explicit success status.
    ///
    /// Verbose tool progress carries the full result text; the quiet default
    /// names the tool and its outcome shape only. A session dropped under a
    /// still-attached run has no viewers left, so the quiet default decides
    /// there too.
    pub fn tool_complete(
        &self,
        call_id: &str,
        name: &str,
        arguments: &Value,
        result: &str,
        ok: bool,
    ) {
        let verbose = self.live().is_some_and(|live| live.verbose_tool_progress());
        let payload = if verbose {
            json!({
                "tool_id": call_id,
                "name": name,
                "arguments": arguments,
                "result": result,
                "ok": ok,
            })
        } else {
            json!({
                "tool_id": call_id,
                "name": name,
                "arguments": arguments,
                "ok": ok,
            })
        };
        self.publish(SessionEventKind::ToolComplete, payload);
    }

    /// Publish the name of a tool call whose arguments are still generating.
    pub fn tool_generating(&self, name: &str) {
        self.publish(SessionEventKind::ToolGenerating, json!({ "name": name }));
    }
}

/// Callback slots on the scheduled agent that a viewer attach fills.
///
/// Implemented by the run's agent host; the join hook never holds the agent
/// strongly, because the session outlives the run.
pub trait CronAgentStreams: Send + Sync {
    /// Attach or clear the live-progress callbacks on the running agent.
    fn set_session_wire(&self, wire: Option<Arc<CronSessionEventWire>>);

    /// The live-progress callbacks currently attached, if any.
    fn session_wire(&self) -> Option<Arc<CronSessionEventWire>>;
}

/// One gateway-owned execution claim: the authority that owns the session,
/// the session the run publishes into, and the job and fire identity.
#[derive(Clone)]
pub struct CronSessionExecution {
    /// Authority owning the session and its viewer admission.
    pub authority: Arc<dyn SessionEventAuthority>,
    /// Session the scheduled run publishes into.
    pub session_id: String,
    /// Cron job the run executes.
    pub job_id: String,
    /// Fire (execution) identifier of this occurrence.
    pub fire_id: String,
}

impl fmt::Debug for CronSessionExecution {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CronSessionExecution")
            .field("session_id", &self.session_id)
            .field("job_id", &self.job_id)
            .field("fire_id", &self.fire_id)
            .finish_non_exhaustive()
    }
}

/// Display configuration a scheduled run publishes reasoning under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CronDisplayConfig {
    /// Whether reasoning deltas are shown when the live session sets no
    /// preference of its own; `None` keeps the default of showing them.
    pub show_reasoning: Option<bool>,
}

/// Wire a scheduled run's live progress into the gateway-owned session claim.
///
/// Publishing goes through the owning claim even when a viewer attaches
/// partway through a run: the join hook installed on the live session attaches
/// the callbacks to the agent when the first viewer joins, and viewers stay
/// for the rest of the run, finding what a dropped connection missed in the
/// replay ring. A run nobody opened is never touched. The weak agent
/// reference keeps the session, which outlives the run, from keeping the
/// agent alive, and the wire holds the session only weakly, so the hook's
/// own strong wire reference never keeps a finished session alive.
pub fn wire_cron_session_events(
    agent: &Arc<dyn CronAgentStreams>,
    execution: &CronSessionExecution,
    display: CronDisplayConfig,
) {
    let Some(generation) = execution
        .authority
        .executing_generation(&execution.session_id)
    else {
        return;
    };
    let Some(live) = execution.authority.live_session(&execution.session_id) else {
        return;
    };
    let wire = Arc::new(CronSessionEventWire::new(
        Arc::clone(&execution.authority),
        execution.session_id.clone(),
        generation,
        &live,
        display.show_reasoning.unwrap_or(DEFAULT_SHOW_REASONING),
    ));
    let agent = Arc::downgrade(agent);
    let join_wire = Arc::clone(&wire);
    let join = move || {
        let Some(agent) = agent.upgrade() else {
            return;
        };
        if agent
            .session_wire()
            .is_some_and(|current| Arc::ptr_eq(&current, &join_wire))
        {
            return;
        }
        agent.set_session_wire(Some(Arc::clone(&join_wire)));
    };
    live.set_on_viewer(Arc::new(join));
    // After the hook is installed, so a viewer joining right now is not
    // missed.
    if live.subscriber_count() > 0 {
        live.fire_on_viewer();
    }
}

/// Scheduler-side seam for wiring a claimed run's live progress.
///
/// The scheduler knows only that a claimed occurrence is about to execute;
/// the host resolves the gateway-owned session the run publishes into and
/// attaches the wire. Implementations must be infallible from the scheduler's
/// perspective: an observer failure or a viewer detaching mid-run never
/// alters, blocks, or mutates the scheduled job's execution or outcome.
pub trait CronSessionEventHost: Send + Sync {
    /// Wire live progress for the claimed occurrence `job` is about to run
    /// as, under the claim `generation` the store handed out.
    fn wire_claimed_run(&self, job: &CronJobRecord, generation: i64);
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The whitespace-separated words of one text.
fn split_words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// The whitespace-separated words of the open segment's shown text.
///
/// Splitting each shown piece and flattening the words is the same word
/// sequence as splitting the pieces' concatenation, without building it.
fn shown_words(shown: &[String]) -> Vec<&str> {
    shown
        .iter()
        .flat_map(|text| text.split_whitespace())
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashMap;

    use hermes_core::HermesError;

    use super::*;

    /// One recorded frame: the session, claim generation, kind, and payload.
    type Frame = (String, i64, SessionEventKind, Value);

    /// In-memory authority mirroring the upstream session-authority contract:
    /// a frame lands only while its claim is current, so a stale claim adds
    /// nothing, and a refusing observer fails the frame, never the run.
    struct MemoryAuthority {
        executing: Mutex<HashMap<String, i64>>,
        sessions: Mutex<HashMap<String, Arc<LiveCronSession>>>,
        frames: Mutex<Vec<Frame>>,
        refuse: AtomicBool,
        panic_on_publish: AtomicBool,
    }

    impl MemoryAuthority {
        fn new() -> Self {
            Self {
                executing: Mutex::new(HashMap::new()),
                sessions: Mutex::new(HashMap::new()),
                frames: Mutex::new(Vec::new()),
                refuse: AtomicBool::new(false),
                panic_on_publish: AtomicBool::new(false),
            }
        }

        fn bind(&self, session_id: &str, generation: i64) {
            lock(&self.executing).insert(session_id.to_owned(), generation);
        }

        fn set_refusing(&self, refuse: bool) {
            self.refuse.store(refuse, Ordering::SeqCst);
        }

        fn set_panic_on_publish(&self, panic: bool) {
            self.panic_on_publish.store(panic, Ordering::SeqCst);
        }

        fn frames(&self) -> Vec<Frame> {
            lock(&self.frames).clone()
        }

        fn payloads(&self) -> Vec<Value> {
            self.frames()
                .into_iter()
                .map(|(_, _, _, payload)| payload)
                .collect()
        }
    }

    impl SessionEventAuthority for MemoryAuthority {
        fn executing_generation(&self, session_id: &str) -> Option<i64> {
            lock(&self.executing).get(session_id).copied()
        }

        fn live_session(&self, session_id: &str) -> Option<Arc<LiveCronSession>> {
            lock(&self.sessions).get(session_id).cloned()
        }

        fn publish_execution(
            &self,
            session_id: &str,
            generation: i64,
            kind: SessionEventKind,
            payload: Value,
        ) -> HermesResult<()> {
            assert!(
                !self.panic_on_publish.load(Ordering::SeqCst),
                "observer exploded instead of refusing the frame"
            );
            if self.refuse.load(Ordering::SeqCst) {
                return Err(HermesError::Protocol(
                    "observer refused the frame".to_owned(),
                ));
            }
            let current = lock(&self.executing).get(session_id).copied();
            if current != Some(generation) {
                // A stale claim adds nothing.
                return Ok(());
            }
            lock(&self.frames).push((session_id.to_owned(), generation, kind, payload));
            Ok(())
        }
    }

    /// Agent double holding the callback slots a viewer attach fills.
    struct AgentStreams {
        wire: Mutex<Option<Arc<CronSessionEventWire>>>,
    }

    impl AgentStreams {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                wire: Mutex::new(None),
            })
        }
    }

    impl CronAgentStreams for AgentStreams {
        fn set_session_wire(&self, wire: Option<Arc<CronSessionEventWire>>) {
            *lock(&self.wire) = wire;
        }

        fn session_wire(&self) -> Option<Arc<CronSessionEventWire>> {
            lock(&self.wire).clone()
        }
    }

    /// Wire `agent` to `authority`'s `session_id` under the given display
    /// default, mirroring the scheduler's call for an owned execution.
    fn wired(
        agent: &Arc<AgentStreams>,
        authority: &Arc<MemoryAuthority>,
        session_id: &str,
        show_reasoning_default: bool,
    ) {
        wire_cron_session_events(
            &(Arc::clone(agent) as Arc<dyn CronAgentStreams>),
            &CronSessionExecution {
                authority: Arc::clone(authority) as Arc<dyn SessionEventAuthority>,
                session_id: session_id.to_owned(),
                job_id: "job".to_owned(),
                fire_id: "fire".to_owned(),
            },
            CronDisplayConfig {
                show_reasoning: Some(show_reasoning_default),
            },
        );
    }

    fn authority_with_session(
        session_id: &str,
        generation: i64,
    ) -> (Arc<MemoryAuthority>, Arc<LiveCronSession>) {
        let authority = Arc::new(MemoryAuthority::new());
        let live = Arc::new(LiveCronSession::default());
        lock(&authority.sessions).insert(session_id.to_owned(), Arc::clone(&live));
        authority.bind(session_id, generation);
        (authority, live)
    }

    #[test]
    fn event_kinds_carry_their_wire_names() {
        assert_eq!(SessionEventKind::MessageDelta.as_str(), "message.delta");
        assert_eq!(SessionEventKind::MessageInterim.as_str(), "message.interim");
        assert_eq!(SessionEventKind::ToolGenerating.as_str(), "tool.generating");
        assert_eq!(SessionEventKind::ToolStart.as_str(), "tool.start");
        assert_eq!(SessionEventKind::ToolComplete.as_str(), "tool.complete");
        assert_eq!(SessionEventKind::ReasoningDelta.as_str(), "reasoning.delta");
        assert_eq!(SessionEventKind::TurnFailed.as_str(), "turn.failed");
    }

    #[test]
    fn a_watched_run_publishes_progress_before_returning_final_delivery() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", false);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        // Shown to the viewer, never counted as delivered: the job's audience
        // is its delivery target.
        wire.stream_delta(Some("first"));
        assert!(!wire.counts_as_delivered());
        wire.interim_assistant("first", false);
        wire.stream_delta(None); // already sealed by the interim
        wire.tool_generating("lookup");
        let arguments = json!({ "path": "example.txt" });
        wire.tool_start("call1", "lookup", &arguments);
        wire.tool_complete("call1", "lookup", &arguments, "ok", true);
        wire.reasoning_delta("disabled");
        live.set_show_reasoning(true);
        wire.reasoning_delta("enabled");
        wire.stream_delta(Some("done"));
        wire.stream_delta(None);

        let frames = authority.frames();
        let kinds: Vec<&str> = frames.iter().map(|(_, _, kind, _)| kind.as_str()).collect();
        assert_eq!(
            kinds,
            [
                "message.delta",
                "message.interim",
                "tool.generating",
                "tool.start",
                "tool.complete",
                "reasoning.delta",
                "message.delta",
                "message.delta",
            ]
        );
        assert!(
            frames
                .iter()
                .all(|(session_id, generation, _, _)| session_id == "run" && *generation == 7)
        );
        let payloads = authority.payloads();
        assert_eq!(payloads[0], json!({ "text": "first" }));
        assert_eq!(
            payloads[1],
            json!({ "text": "first", "already_streamed": true })
        );
        assert_eq!(payloads[3]["tool_id"], "call1");
        assert_eq!(payloads[4]["tool_id"], "call1");
        assert_eq!(payloads[5], json!({ "text": "enabled" }));
        assert_eq!(payloads[7], json!({ "text": null }));
    }

    #[test]
    fn a_run_nobody_opened_is_the_run_it_always_was() {
        let (authority, live) = authority_with_session("run", 7);
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);

        assert_eq!(live.subscriber_count(), 0);
        assert!(agent.session_wire().is_none());
        assert_eq!(authority.frames().len(), 0);
        // The run's own progress calls never exist without a viewer: nothing
        // was wired onto the agent, so nothing can alter its execution.
    }

    #[test]
    fn a_viewer_joining_midway_stays_for_the_rest_of_the_run() {
        let (authority, live) = authority_with_session("run", 7);
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        assert!(agent.session_wire().is_none());

        live.viewer_joined();
        let wire = agent.session_wire().expect("the join attaches the slots");
        wire.tool_generating("missed");
        let frames = authority.frames();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].2, SessionEventKind::ToolGenerating);
        assert_eq!(frames[0].3, json!({ "name": "missed" }));
    }

    #[test]
    fn a_stale_claim_adds_nothing() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");
        wire.tool_generating("seen");
        let before = authority.frames().len();

        // A newer claim took the session while the run was in flight.
        authority.bind("run", 8);
        wire.tool_generating("late");
        assert_eq!(authority.frames().len(), before);
    }

    #[test]
    fn an_observer_failure_never_alters_blocks_or_mutates_the_run() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");
        authority.set_refusing(true);

        // Every publish is dropped, and every call returns normally: the run
        // neither learns of the refusal nor waits for the observer.
        wire.stream_delta(Some("first"));
        wire.interim_assistant("first", false);
        wire.tool_generating("lookup");
        assert_eq!(authority.frames().len(), 0);

        authority.set_refusing(false);
        wire.tool_generating("lookup");
        assert_eq!(authority.frames().len(), 1);
    }

    #[test]
    fn a_panicking_observer_never_alters_blocks_or_mutates_the_run() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");
        authority.set_panic_on_publish(true);

        // Every publish unwinds inside the observer and is contained: the run
        // neither learns of the panic nor waits for the observer, and frames
        // flow again the moment the observer recovers.
        wire.stream_delta(Some("first"));
        wire.interim_assistant("first", false);
        wire.tool_generating("lookup");
        assert_eq!(authority.frames().len(), 0);

        authority.set_panic_on_publish(false);
        wire.tool_generating("lookup");
        let frames = authority.frames();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].2, SessionEventKind::ToolGenerating);
    }

    #[test]
    fn a_panicking_join_hook_never_alters_the_session_or_the_run() {
        let (authority, live) = authority_with_session("run", 7);
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        live.set_on_viewer(Arc::new(|| panic!("join hook exploded")));

        // The panicking hook is contained: the viewer is still counted and
        // the call returns normally.
        live.viewer_joined();
        assert_eq!(live.subscriber_count(), 1);
        assert!(agent.session_wire().is_none());

        // A later well-behaved wiring still attaches on the next join.
        wired(&agent, &authority, "run", true);
        live.viewer_joined();
        assert!(agent.session_wire().is_some());
    }

    #[test]
    fn reasoning_display_follows_the_live_flag_then_the_default() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", false);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        // Unset live preference: the run's display default (false) decides.
        wire.reasoning_delta("suppressed");
        assert_eq!(authority.frames().len(), 0);
        live.set_show_reasoning(true);
        wire.reasoning_delta("enabled");
        assert_eq!(authority.payloads(), vec![json!({ "text": "enabled" })]);
        live.set_show_reasoning(false);
        wire.reasoning_delta("hidden");
        assert_eq!(authority.frames().len(), 1);
    }

    #[test]
    fn the_display_default_shows_reasoning_when_the_session_sets_no_preference() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");
        wire.reasoning_delta("shown");
        assert_eq!(authority.payloads(), vec![json!({ "text": "shown" })]);
    }

    #[test]
    fn an_interim_matching_the_shown_words_is_marked_already_streamed() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        wire.stream_delta(Some("Now "));
        wire.stream_delta(Some("the wind."));
        wire.interim_assistant("Now the wind.", false);
        let payloads = authority.payloads();
        assert_eq!(payloads.len(), 3);
        assert_eq!(
            payloads[2],
            json!({ "text": "Now the wind.", "already_streamed": true })
        );

        // Words this run never streamed stay unmarked, and the caller's own
        // flag wins when it says the text was already streamed.
        wire.interim_assistant("Different words entirely.", false);
        wire.interim_assistant("Later words.", true);
        let payloads = authority.payloads();
        assert_eq!(
            payloads[3],
            json!({ "text": "Different words entirely.", "already_streamed": false })
        );
        assert_eq!(
            payloads[4],
            json!({ "text": "Later words.", "already_streamed": true })
        );
    }

    #[test]
    fn blank_interims_publish_terminal_frames_without_empty_deltas() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        wire.stream_delta(None);
        wire.interim_assistant("   ", false);
        wire.reasoning_delta("");
        let frames = authority.frames();
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].2, SessionEventKind::MessageInterim);
        assert_eq!(
            frames[0].3,
            json!({ "text": "   ", "already_streamed": true })
        );
    }

    #[test]
    fn tool_progress_carries_explicit_status_in_quiet_and_verbose_modes() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");
        let arguments = json!({ "path": "example.txt" });

        wire.tool_complete("call1", "lookup", &arguments, "failed: denied", false);
        assert_eq!(
            authority.payloads()[0],
            json!({
                "tool_id": "call1",
                "name": "lookup",
                "arguments": arguments,
                "ok": false,
            })
        );
        assert!(authority.payloads()[0].get("result").is_none());

        live.set_verbose_tool_progress(true);
        wire.tool_complete("call1", "lookup", &arguments, "ok", true);
        assert_eq!(
            authority.payloads()[1],
            json!({
                "tool_id": "call1",
                "name": "lookup",
                "arguments": arguments,
                "result": "ok",
                "ok": true,
            })
        );
    }

    #[test]
    fn failed_turns_publish_a_failure_frame_instead_of_an_assistant_reply() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        wire.turn_failed("provider unavailable");
        assert_eq!(
            authority.frames(),
            vec![(
                "run".to_owned(),
                7,
                SessionEventKind::TurnFailed,
                json!({ "failed": true, "error": "provider unavailable" }),
            )]
        );
    }

    #[test]
    fn the_session_outlives_the_run_without_pinning_the_agent() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        assert!(agent.session_wire().is_some());

        // The run ends and its agent is dropped; a later viewer attach finds
        // no agent to fill and must not panic or resurrect anything.
        drop(agent);
        live.viewer_joined();
        assert_eq!(live.subscriber_count(), 2);
    }

    #[test]
    fn wiring_without_a_claim_or_a_session_is_a_no_op() {
        let agent = AgentStreams::new();

        // A live session without an executing claim: nothing is wired, and a
        // run nobody opened stays the run it always was.
        let authority = Arc::new(MemoryAuthority::new());
        let live = Arc::new(LiveCronSession::default());
        lock(&authority.sessions).insert("run".to_owned(), Arc::clone(&live));
        live.viewer_joined();
        wire_cron_session_events(
            &(Arc::clone(&agent) as Arc<dyn CronAgentStreams>),
            &CronSessionExecution {
                authority: Arc::clone(&authority) as Arc<dyn SessionEventAuthority>,
                session_id: "run".to_owned(),
                job_id: "job".to_owned(),
                fire_id: "fire".to_owned(),
            },
            CronDisplayConfig::default(),
        );
        assert!(agent.session_wire().is_none());

        // A claim without a live session: nothing is wired either.
        authority.bind("claimed-only", 3);
        wire_cron_session_events(
            &(Arc::clone(&agent) as Arc<dyn CronAgentStreams>),
            &CronSessionExecution {
                authority: Arc::clone(&authority) as Arc<dyn SessionEventAuthority>,
                session_id: "claimed-only".to_owned(),
                job_id: "job".to_owned(),
                fire_id: "fire".to_owned(),
            },
            CronDisplayConfig::default(),
        );
        assert!(agent.session_wire().is_none());
        assert_eq!(authority.frames().len(), 0);
    }

    #[test]
    fn a_repeated_join_never_rewires_the_callbacks() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let first = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        // A second viewer joining attaches nothing new: the callbacks are
        // already this run's wire.
        live.viewer_joined();
        let second = agent.session_wire().expect("the slots stay filled");
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(authority.frames().len(), 0);
    }

    #[test]
    fn the_wire_and_the_session_never_keep_each_other_alive() {
        let (authority, live) = authority_with_session("run", 7);
        live.viewer_joined();
        let agent = AgentStreams::new();
        wired(&agent, &authority, "run", true);
        let wire = agent
            .session_wire()
            .expect("a viewer attach fills the slots");

        // The run ends and the authority ends the session, dropping it from
        // its map. The join hook still holds the wire, but the wire holds the
        // session only weakly, so the session is the test handle's alone.
        drop(agent);
        lock(&authority.sessions).remove("run");
        assert_eq!(Arc::strong_count(&live), 1);

        // Dropping the session drops the join closure and its wire reference:
        // the wire is the test handle's alone, and with it gone the authority
        // is free too. Nothing cycles.
        drop(live);
        assert_eq!(Arc::strong_count(&wire), 1);
        drop(wire);
        assert_eq!(Arc::strong_count(&authority), 1);
    }
}
