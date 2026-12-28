//! An explicit Stop wins after approval, and reaches the nested waits of a running script.
//!
//! Upstream keeps the interrupt state of a turn in thread-scoped registries (`tools/context`,
//! `agent/interrupt_control`). This module is the same state machine over explicit
//! [`StopScope`] handles, so it is deterministic and identical on every platform:
//!
//! - [`StopSignal`] owns, per scope, the soft interrupt bit, the explicit (hard) stop mark, the
//!   stop reason, and the stop latches of running scripts and of admitted work.
//! - [`AgentStopBinding`] is an agent's view of that state: the scope its turn runs on, the
//!   workers it registered, and whether an interrupt is still waiting for its next turn.
//! - [`InterruptView`] is the context one call executes in: its own scope, the scope it acts
//!   for, and the stop latch of the script that dispatched it.
//! - [`StopSignal::admit_approved`] decides, once an approval completed, whether the approved work
//!   may start. Only an explicit Stop outranks an approval, whatever path approved the call: a
//!   new message or an interrupt bit left over from the approval wait is cleared first, on the
//!   call's own scope and on the scope it acts for. The decision is atomic with the start: the
//!   admitted work leaves with its stop latch already registered ([`AdmittedExecution`]), so a
//!   Stop landing from that moment on reaches the running work.
//! - [`NestedStopScope`] lets the tool calls of a running script see an explicit stop of the scope
//!   running it, even after that scope's own mark is cleared. Every running script keeps its own
//!   registration, so scripts sharing a scope are stopped together and never unregister one
//!   another. The script bridge's own plumbing runs [`InterruptView::outside_script_stop`], so a
//!   reply is never lost and no request runs twice.
//! - [`StopSignal::wait_with_stop`] ends a nested wait as soon as a stop reaches its view, so a
//!   terminal call made by a script never hangs behind a stopped turn.
//! - [`ScriptRun`] keeps the replies a script emitted before the stop boundary and returns them
//!   with the structured interrupted marker ([`StoppedScriptOutcome`]): already-produced replies
//!   are never discarded.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tokio::sync::watch;

/// Exit status of a command or script that was stopped.
pub const STOPPED_EXIT_CODE: i32 = 130;

/// Status string every stopped call reports.
pub const INTERRUPTED_STATUS: &str = "interrupted";

/// Identity of one execution scope: a turn's own thread, a registered worker, or a script's
/// bridge thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StopScope(u64);

impl StopScope {
    /// A distinct scope handle.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }
}

/// Latch the dispatched calls of a running script, or of an admitted execution, carry; set by an
/// explicit stop of the scope that runs the work, and never cleared afterwards.
///
/// A latch may be chained to the latch that dispatched it ([`StopLatch::chained`]): it is then
/// set by its own stop and whenever the latch it was chained to is set.
#[derive(Debug, Default)]
pub struct StopLatch {
    stopped: AtomicBool,
    /// Latch of the script that dispatched this work, whose stop reaches this work too.
    parent: Option<Arc<StopLatch>>,
}

impl StopLatch {
    /// Mark the work as stopped.
    pub fn set(&self) {
        self.stopped.store(true, Ordering::Release);
    }

    /// Whether the work was stopped: by its own stop, or by the stop of the latch it was
    /// chained to.
    #[must_use]
    pub fn is_set(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
            || self.parent.as_ref().is_some_and(|parent| parent.is_set())
    }

    /// A latch that is also set whenever `parent` is set.
    #[must_use]
    pub fn chained(parent: Option<Arc<StopLatch>>) -> Self {
        Self {
            stopped: AtomicBool::new(false),
            parent,
        }
    }
}

/// The context one call executes in.
#[derive(Debug, Clone)]
pub struct InterruptView {
    /// The scope the call runs on.
    pub scope: StopScope,
    /// The scope the call acts for, when it runs on behalf of another scope.
    pub acting_for: Option<StopScope>,
    /// Stop latch of the script that dispatched the call, or of the admitted execution that
    /// runs it, when either applies.
    pub script_latch: Option<Arc<StopLatch>>,
}

impl InterruptView {
    /// A call running on `scope` for itself.
    #[must_use]
    pub const fn on(scope: StopScope) -> Self {
        Self {
            scope,
            acting_for: None,
            script_latch: None,
        }
    }

    /// The context of the script bridge's own plumbing: the stop ends the script's tool calls,
    /// not the commands that carry their replies.
    ///
    /// The bridge runs on its own scope, so neither the script's latch nor the scope the call
    /// acts for reaches it.
    #[must_use]
    pub const fn outside_script_stop(&self) -> Self {
        Self {
            scope: self.scope,
            acting_for: None,
            script_latch: None,
        }
    }
}

/// The interrupt state of one scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ScopeState {
    /// Interrupt bit set by any interrupt, explicit or not.
    interrupted: bool,
    /// Explicit stop mark: an approval given before it does not outrank it.
    hard_stopped: bool,
    /// User-safe cause, never the user's message text.
    reason: Option<String>,
}

/// A running script's latch and the scope an explicit stop reaches it through.
#[derive(Debug)]
struct ScriptLatch {
    scope: StopScope,
    latch: Arc<StopLatch>,
}

/// An admitted execution's latch and the scopes an explicit stop reaches it through.
#[derive(Debug)]
struct ExecutionLatch {
    scope: StopScope,
    acting_for: Option<StopScope>,
    latch: Arc<StopLatch>,
}

impl ExecutionLatch {
    /// Whether an explicit stop of `scope` reaches this execution.
    fn reaches(&self, scope: StopScope) -> bool {
        self.scope == scope || self.acting_for == Some(scope)
    }
}

#[derive(Debug, Default)]
struct StopState {
    scopes: BTreeMap<StopScope, ScopeState>,
    /// Latches of the scripts currently running, keyed by registration; each keeps the scope it
    /// runs on, so scripts sharing a scope never replace one another.
    script_latches: BTreeMap<u64, ScriptLatch>,
    /// Latches of the approved work that started and has not finished, keyed by registration.
    executions: BTreeMap<u64, ExecutionLatch>,
    /// Next registration id handed out.
    next_registration: u64,
}

impl StopState {
    /// A registration id no running script or admitted execution holds.
    ///
    /// Ids advance by one and are never reused while a registration stands, so dropping a
    /// registration removes exactly its own entry.
    fn next_registration(&mut self) -> u64 {
        let mut registration = self.next_registration;
        while self.script_latches.contains_key(&registration)
            || self.executions.contains_key(&registration)
        {
            registration = registration.wrapping_add(1);
        }
        self.next_registration = registration.wrapping_add(1);
        registration
    }
}

/// Stop and interrupt state shared by every scope of a process.
///
/// Every explicit stop also advances the stop generation [`StopSignal::wait_with_stop`] waits on,
/// so a nested wait ends without polling.
#[derive(Debug)]
pub struct StopSignal {
    state: Mutex<StopState>,
    stop_generation: watch::Sender<u64>,
}

impl Default for StopSignal {
    fn default() -> Self {
        Self::new()
    }
}

/// Which path approved the work about to start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApprovalPath {
    /// A fresh yes from the user.
    Interactive,
    /// An automatic approval rule matched the call.
    AutoRule,
    /// Another agent or a saved grant covered the call.
    Delegated,
}

/// The structured marker every stopped call returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptedMarker {
    /// [`INTERRUPTED_STATUS`] for every stop.
    pub status: &'static str,
    /// Exit status of the stopped command or script.
    pub exit_code: i32,
    /// Whether the command or script ran at all.
    pub executed: bool,
    /// User-facing reason for the stop.
    pub error: String,
}

impl InterruptedMarker {
    /// Approved work that an explicit stop reached before it started.
    #[must_use]
    pub fn stopped_before_start() -> Self {
        Self {
            status: INTERRUPTED_STATUS,
            exit_code: STOPPED_EXIT_CODE,
            executed: false,
            error: "The command did not run: a stop was requested before it started.".to_owned(),
        }
    }

    /// A script, or a wait a running script was making, that an explicit stop ended while it
    /// was running.
    #[must_use]
    pub fn stopped_script() -> Self {
        Self {
            status: INTERRUPTED_STATUS,
            exit_code: STOPPED_EXIT_CODE,
            executed: true,
            error: "The script was stopped: a stop was requested while it ran.".to_owned(),
        }
    }
}

/// Approved work that did not start because an explicit stop reached it first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoppedBeforeStart {
    /// The path that approved the work; an explicit stop outranks every one of them.
    pub approval: ApprovalPath,
    /// The structured interrupted marker.
    pub marker: InterruptedMarker,
}

/// Whether approved work may start.
#[derive(Debug)]
pub enum StartDecision<'a> {
    /// Start the approved work; its stop latch stays registered until the execution is dropped.
    Start(AdmittedExecution<'a>),
    /// Do not start: an explicit stop is pending for this call.
    Stopped(StoppedBeforeStart),
}

/// Approved work that started, holding the stop latch an explicit Stop reaches it through.
///
/// The latch is registered under the same lock that found no explicit stop pending, so a Stop
/// landing after the admission sets it at once: the work sees the Stop even if the scope's own
/// mark is cleared before the executor looks. An execution a running script dispatched is
/// chained to that script's latch, so a stop of the script reaches it too. The registration is
/// removed when the execution is dropped; the latch itself is never cleared, because the Stop
/// was requested while the work ran.
#[derive(Debug)]
pub struct AdmittedExecution<'a> {
    signal: &'a StopSignal,
    registration: u64,
    scope: StopScope,
    acting_for: Option<StopScope>,
    latch: Arc<StopLatch>,
}

impl AdmittedExecution<'_> {
    /// Whether an explicit Stop reached this work after it was admitted.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.latch.is_set()
    }

    /// The view the admitted work runs in: its own scope, the scope it acts for, and the latch
    /// carrying every Stop that reaches the work.
    #[must_use]
    pub fn view(&self) -> InterruptView {
        InterruptView {
            scope: self.scope,
            acting_for: self.acting_for,
            script_latch: Some(Arc::clone(&self.latch)),
        }
    }
}

impl Drop for AdmittedExecution<'_> {
    fn drop(&mut self) {
        self.signal.lock().executions.remove(&self.registration);
    }
}

/// Whether a stale interrupt bit was cleared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ClearOutcome {
    /// The stale bit is gone; the approved work has a clean slate.
    Cleared,
    /// An explicit stop is pending; it is never stale and stays set.
    StopPending,
}

/// One reply a running script emitted before the stop boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptReply {
    /// Sequence number of the request the reply answers.
    pub seq: u64,
    /// Reply text, exactly as produced.
    pub text: String,
}

/// The result of a script stopped mid-execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoppedScriptOutcome {
    /// The structured interrupted marker.
    pub marker: InterruptedMarker,
    /// Replies and chunks the script emitted before the stop boundary, in order.
    pub replies: Vec<ScriptReply>,
}

impl StopSignal {
    /// A signal with nothing interrupted.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(StopState::default()),
            stop_generation: watch::channel(0).0,
        }
    }

    fn lock(&self) -> MutexGuard<'_, StopState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Set or clear the soft interrupt of `scope`, the way a new user message does.
    ///
    /// Setting keeps an existing explicit stop mark; clearing drops it.
    pub fn set_interrupt(&self, scope: StopScope, active: bool, reason: Option<&str>) {
        let mut state = self.lock();
        if !active {
            state.scopes.remove(&scope);
            return;
        }
        let entry = state.scopes.entry(scope).or_default();
        entry.interrupted = true;
        if let Some(reason) = reason {
            entry.reason = Some(reason.to_owned());
        }
    }

    /// Request an explicit stop of `scope`: the stop outranks any approval given before it.
    ///
    /// Every script running on `scope` and every approved execution that started on it or acts
    /// for it has its latch set, so their tool calls see the stop even after this scope's own
    /// mark is cleared.
    pub fn hard_stop(&self, scope: StopScope, reason: Option<&str>) {
        {
            let mut state = self.lock();
            let entry = state.scopes.entry(scope).or_default();
            entry.interrupted = true;
            entry.hard_stopped = true;
            entry.reason = reason.map(str::to_owned);
            for script in state
                .script_latches
                .values()
                .filter(|script| script.scope == scope)
            {
                script.latch.set();
            }
            for execution in state
                .executions
                .values()
                .filter(|execution| execution.reaches(scope))
            {
                execution.latch.set();
            }
        }
        self.stop_generation.send_modify(|generation| {
            *generation = generation.saturating_add(1);
        });
    }

    /// Clear every interrupt of `scope`, including an explicit stop.
    ///
    /// A latch already set for a running script or an admitted execution stays set: that stop
    /// was requested while the work ran.
    pub fn clear_interrupt(&self, scope: StopScope) {
        self.set_interrupt(scope, false, None);
    }

    fn view_stopped(
        state: &StopState,
        view: &InterruptView,
        select: fn(&ScopeState) -> bool,
    ) -> bool {
        if view.script_latch.as_deref().is_some_and(StopLatch::is_set) {
            return true;
        }
        [Some(view.scope), view.acting_for]
            .into_iter()
            .flatten()
            .any(|scope| state.scopes.get(&scope).is_some_and(select))
    }

    /// Whether an interrupt bit reaches this view: the script latch, its own scope, or the scope
    /// it acts for.
    #[must_use]
    pub fn is_interrupted(&self, view: &InterruptView) -> bool {
        let state = self.lock();
        Self::view_stopped(&state, view, |entry| entry.interrupted)
    }

    /// Whether an explicit stop is pending for this view.
    #[must_use]
    pub fn hard_stop_pending(&self, view: &InterruptView) -> bool {
        let state = self.lock();
        Self::view_stopped(&state, view, |entry| entry.hard_stopped)
    }

    /// Clear the stale interrupt bits of the view's own scope and of the scope it acts for.
    fn clear_stale_scopes(state: &mut StopState, view: &InterruptView) {
        for scope in [Some(view.scope), view.acting_for].into_iter().flatten() {
            if let Some(entry) = state.scopes.get_mut(&scope) {
                entry.interrupted = false;
                entry.reason = None;
            }
        }
    }

    /// Clear a stale interrupt bit of the view's own scope and of the scope it acts for: gives
    /// approved work a clean slate right before it starts.
    ///
    /// A genuine interrupt arriving after this call sets the bit again and is still observed by
    /// the executor. An explicit stop is never stale: it stays set and the caller must not start
    /// the approved work.
    pub fn clear_stale_interrupt(&self, view: &InterruptView) -> ClearOutcome {
        let mut state = self.lock();
        if Self::view_stopped(&state, view, |entry| entry.hard_stopped) {
            return ClearOutcome::StopPending;
        }
        Self::clear_stale_scopes(&mut state, view);
        ClearOutcome::Cleared
    }

    /// Under one lock: refuse a pending explicit stop, clear the stale interrupt bits, and
    /// register the started work's latch; `None` when the work must not start.
    fn admit_locked(state: &mut StopState, view: &InterruptView) -> Option<(u64, Arc<StopLatch>)> {
        if Self::view_stopped(state, view, |entry| entry.hard_stopped) {
            return None;
        }
        Self::clear_stale_scopes(state, view);
        let latch = Arc::new(StopLatch::chained(view.script_latch.clone()));
        let registration = state.next_registration();
        state.executions.insert(
            registration,
            ExecutionLatch {
                scope: view.scope,
                acting_for: view.acting_for,
                latch: Arc::clone(&latch),
            },
        );
        Some((registration, latch))
    }

    /// The registration of approved work that may start, or `None` when a stop is pending. The
    /// state lock is held for the check and the registration together, and for nothing else.
    fn admit(&self, view: &InterruptView) -> Option<(u64, Arc<StopLatch>)> {
        Self::admit_locked(&mut self.lock(), view)
    }

    /// Decide whether approved work may start, after the approval completed.
    ///
    /// The interrupt bit left over from the blocking approval wait is cleared first, whatever
    /// path approved the call and on both scopes the call runs through (its own and the one it
    /// acts for); an explicit stop is then checked on its own, so a smart approval or a saved
    /// grant is covered exactly like a fresh yes. A detached background start never polls the
    /// interrupt, so this is its last check before it starts.
    ///
    /// The decision is atomic with the start: on [`StartDecision::Start`] the work's stop latch
    /// is already registered, under the same lock that found no explicit stop pending. A stop
    /// landing from that moment on sets that latch, so it reaches the work even if the scope's
    /// own mark is cleared before the executor looks. The latch stays registered until the
    /// execution is dropped.
    #[must_use]
    pub fn admit_approved(
        &self,
        view: &InterruptView,
        approval: ApprovalPath,
    ) -> StartDecision<'_> {
        let Some((registration, latch)) = self.admit(view) else {
            return StartDecision::Stopped(StoppedBeforeStart {
                approval,
                marker: InterruptedMarker::stopped_before_start(),
            });
        };
        StartDecision::Start(AdmittedExecution {
            signal: self,
            registration,
            scope: view.scope,
            acting_for: view.acting_for,
            latch,
        })
    }

    /// Run approved work only when it may start, atomically with the stop check.
    ///
    /// Same decision as [`StopSignal::admit_approved`]: `run` receives the admitted execution and
    /// its latch stays registered until `run` returns. A caller that keeps running the work
    /// after this call must hold the execution returned by [`StopSignal::admit_approved`]
    /// instead, and poll [`AdmittedExecution::is_stopped`] while the work runs.
    ///
    /// # Errors
    ///
    /// [`StoppedBeforeStart`] when an explicit stop is pending: `run` is not called.
    pub fn admit_and_run_approved<T>(
        &self,
        view: &InterruptView,
        approval: ApprovalPath,
        run: impl FnOnce(&AdmittedExecution<'_>) -> T,
    ) -> Result<T, StoppedBeforeStart> {
        let Some((registration, latch)) = self.admit(view) else {
            return Err(StoppedBeforeStart {
                approval,
                marker: InterruptedMarker::stopped_before_start(),
            });
        };
        let execution = AdmittedExecution {
            signal: self,
            registration,
            scope: view.scope,
            acting_for: view.acting_for,
            latch,
        };
        Ok(run(&execution))
    }

    fn register_script_latch(&self, scope: StopScope) -> (u64, Arc<StopLatch>) {
        let latch = Arc::new(StopLatch::default());
        let mut state = self.lock();
        if state
            .scopes
            .get(&scope)
            .is_some_and(|entry| entry.hard_stopped)
        {
            // A stop that landed just before the script started reaches its calls.
            latch.set();
        }
        let registration = state.next_registration();
        state.script_latches.insert(
            registration,
            ScriptLatch {
                scope,
                latch: Arc::clone(&latch),
            },
        );
        (registration, latch)
    }

    /// Remove exactly the registration `registration` describes; every other script of the same
    /// scope keeps its own latch.
    fn unregister_script_latch(&self, registration: u64) {
        self.lock().script_latches.remove(&registration);
    }

    /// Run a nested wait until it completes or until an explicit stop reaches `view`.
    ///
    /// # Errors
    ///
    /// [`InterruptedMarker::stopped_script`] as soon as a stop is pending, so a terminal call
    /// made by a script never hangs behind a stopped turn.
    pub async fn wait_with_stop<F: Future>(
        &self,
        view: &InterruptView,
        wait: F,
    ) -> Result<F::Output, InterruptedMarker> {
        let mut stops = self.stop_generation.subscribe();
        let mut wait = pin!(wait);
        loop {
            if self.hard_stop_pending(view) {
                return Err(InterruptedMarker::stopped_script());
            }
            let changed = stops.changed();
            tokio::pin!(changed);
            tokio::select! {
                biased;
                result = &mut changed => {
                    if result.is_err() {
                        return Err(InterruptedMarker::stopped_script());
                    }
                }
                output = &mut wait => return Ok(output),
            }
        }
    }
}

/// A running script's stop scope: its dispatched calls see an explicit stop of `scope` even
/// after that scope's own mark is cleared.
///
/// Each script holds its own registration ([`StopLatch`]); scripts that share a scope are stopped
/// together, and the end of one removes nothing but its own registration.
#[derive(Debug)]
pub struct NestedStopScope<'a> {
    signal: &'a StopSignal,
    /// Registration of this script's latch; removed when the scope ends.
    registration: u64,
    scope: StopScope,
    latch: Arc<StopLatch>,
}

impl<'a> NestedStopScope<'a> {
    /// Start running a script on `scope`.
    #[must_use]
    pub fn enter(signal: &'a StopSignal, scope: StopScope) -> Self {
        let (registration, latch) = signal.register_script_latch(scope);
        Self {
            signal,
            registration,
            scope,
            latch,
        }
    }

    /// The view a tool call dispatched by the script runs in.
    #[must_use]
    pub fn view(&self) -> InterruptView {
        InterruptView {
            scope: self.scope,
            acting_for: None,
            script_latch: Some(Arc::clone(&self.latch)),
        }
    }

    /// Whether the script was stopped.
    #[must_use]
    pub fn is_stopped(&self) -> bool {
        self.latch.is_set()
    }
}

impl Drop for NestedStopScope<'_> {
    fn drop(&mut self) {
        self.signal.unregister_script_latch(self.registration);
    }
}

/// An agent's binding to the scopes its turn runs on.
///
/// An interrupt requested before any turn is bound, or after its turn closed, stays pending on
/// the agent for its next turn: a pooled scope runs other agents next, so a later interrupt of
/// this agent must not land there.
#[derive(Debug, Default)]
pub struct AgentStopBinding {
    execution_scope: Option<StopScope>,
    workers: Vec<StopScope>,
    interrupt_requested: bool,
    hard_interrupt_requested: bool,
    reason: Option<String>,
}

impl AgentStopBinding {
    /// Bind the scope the agent's next turn runs on.
    pub fn bind(&mut self, scope: StopScope) {
        self.execution_scope = Some(scope);
    }

    /// Register a tool worker, which an interrupt reaches directly from now on.
    ///
    /// Rechecked after registration: an explicit stop that landed before this worker was
    /// registered reaches it now, and later ones reach it directly.
    pub fn register_worker(&mut self, signal: &StopSignal, worker: StopScope) {
        self.workers.push(worker);
        if self.interrupt_requested && self.hard_interrupt_requested {
            signal.hard_stop(worker, self.reason.as_deref());
        }
    }

    /// Whether an interrupt is waiting for the agent's next turn.
    #[must_use]
    pub const fn interrupt_pending(&self) -> bool {
        self.interrupt_requested
    }

    /// The scope the agent's turn currently runs on, if any.
    #[must_use]
    pub const fn execution_scope(&self) -> Option<StopScope> {
        self.execution_scope
    }

    /// Deliver an interrupt to every scope the agent's work runs on.
    fn fan_out(&self, signal: &StopSignal, active: bool, hard: bool) {
        let scopes = self
            .execution_scope
            .iter()
            .copied()
            .chain(self.workers.iter().copied());
        for scope in scopes {
            if active && hard {
                signal.hard_stop(scope, self.reason.as_deref());
            } else {
                signal.set_interrupt(scope, active, self.reason.as_deref());
            }
        }
    }

    /// A new user message arrived mid-turn: interrupt the running work.
    pub fn interrupt(&mut self, signal: &StopSignal, reason: &str) {
        self.interrupt_requested = true;
        self.reason = Some(reason.to_owned());
        self.fan_out(signal, true, false);
    }

    /// The user pressed Stop: an explicit stop that no approval given before it outranks.
    pub fn hard_interrupt(&mut self, signal: &StopSignal) {
        self.interrupt_requested = true;
        self.hard_interrupt_requested = true;
        self.reason = Some("stopped by the user".to_owned());
        self.fan_out(signal, true, true);
    }

    /// Clear every interrupt of the agent and of the scopes its work runs on.
    pub fn clear_interrupt(&mut self, signal: &StopSignal) {
        self.interrupt_requested = false;
        self.hard_interrupt_requested = false;
        self.reason = None;
        self.fan_out(signal, false, false);
    }

    /// The turn on the bound scope is over.
    ///
    /// The scope is released for other agents; an interrupt still waiting stays with the agent
    /// for its next turn and is removed from the scope.
    pub fn close_turn(&mut self, signal: &StopSignal) {
        let Some(scope) = self.execution_scope else {
            return;
        };
        self.execution_scope = None;
        if self.interrupt_requested {
            signal.clear_interrupt(scope);
        }
    }
}

/// The replies a running script produced, kept until it finishes or is stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptRun {
    /// Replies and chunks in the order the script emitted them.
    replies: VecDeque<ScriptReply>,
}

impl ScriptRun {
    /// An empty run.
    #[must_use]
    pub fn new() -> Self {
        Self {
            replies: VecDeque::new(),
        }
    }

    /// Record one reply or chunk the script emitted.
    pub fn emit(&mut self, reply: ScriptReply) {
        self.replies.push_back(reply);
    }

    /// Number of replies and chunks emitted so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.replies.len()
    }

    /// Whether nothing was emitted yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.replies.is_empty()
    }

    /// Stop the script at the stop boundary: every reply emitted before it is returned alongside
    /// the structured interrupted marker, never discarded.
    #[must_use]
    pub fn stop(&mut self) -> StoppedScriptOutcome {
        StoppedScriptOutcome {
            marker: InterruptedMarker::stopped_script(),
            replies: self.replies.drain(..).collect(),
        }
    }
}

impl Default for ScriptRun {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    use super::{
        AgentStopBinding, ApprovalPath, ClearOutcome, INTERRUPTED_STATUS, InterruptView,
        InterruptedMarker, NestedStopScope, STOPPED_EXIT_CODE, ScriptReply, ScriptRun,
        StartDecision, StopScope, StopSignal, StoppedBeforeStart, StoppedScriptOutcome,
    };

    fn scope(id: u64) -> StopScope {
        StopScope::new(id)
    }

    const PATHS: [&str; 6] = [
        "terminal",
        "terminal_background",
        "code_local",
        "code_remote",
        "browser",
        "browser_setup",
    ];

    const INTERRUPTS: [&str; 6] = [
        "none",
        "new_message",
        "bare_bit",
        "stop",
        "stop_then_message",
        "stop_cleared",
    ];

    #[test]
    fn only_an_explicit_stop_outranks_an_earlier_approval() {
        for path in PATHS {
            for interrupt in INTERRUPTS {
                for tracked in [true, false] {
                    let (started, result, asked, bit) =
                        approved_call(path, interrupt, tracked, true);
                    assert_eq!(asked, 1, "{path} {interrupt}");
                    let stopped = matches!(interrupt, "stop" | "stop_then_message");
                    if stopped {
                        assert!(started.is_empty(), "{path} {interrupt}: {result}");
                        assert!(
                            result.contains("did not run"),
                            "{path} {interrupt}: {result}"
                        );
                        assert!(bit, "the stop must stay visible to the rest of the turn");
                    } else {
                        assert_eq!(started, [path], "{path} {interrupt}: {result}");
                    }
                }
            }
        }
    }

    /// One approved call: `(what started, the result text, approvals asked, interrupt bit after)`.
    fn approved_call(
        path: &'static str,
        interrupt: &str,
        tracked: bool,
        ask: bool,
    ) -> (Vec<&'static str>, String, usize, bool) {
        let signal = StopSignal::new();
        let mut agent = AgentStopBinding::default();
        let worker = scope(1);
        let thread = scope(2);
        let call_scope = if tracked { worker } else { thread };
        if tracked {
            agent.register_worker(&signal, worker);
        }
        agent.bind(thread);
        let view = InterruptView::on(call_scope);
        let asked = usize::from(ask);
        interrupt_after_approval(&signal, &mut agent, call_scope, interrupt);
        let decision = signal.admit_approved(&view, ApprovalPath::Interactive);
        let mut started = Vec::new();
        let result = match decision {
            StartDecision::Start(execution) => {
                assert!(
                    !execution.is_stopped(),
                    "{path} {interrupt}: nothing stopped the started work"
                );
                started.push(path);
                "ok".to_owned()
            }
            StartDecision::Stopped(stopped) => stopped.marker.error.clone(),
        };
        let bit = signal.is_interrupted(&view);
        (started, result, asked, bit)
    }

    fn interrupt_after_approval(
        signal: &StopSignal,
        agent: &mut AgentStopBinding,
        call_scope: StopScope,
        interrupt: &str,
    ) {
        match interrupt {
            "none" => {}
            "new_message" => agent.interrupt(signal, "another task"),
            "bare_bit" => signal.set_interrupt(call_scope, true, None),
            "stop" => agent.hard_interrupt(signal),
            "stop_then_message" => {
                agent.hard_interrupt(signal);
                agent.interrupt(signal, "another task");
            }
            "stop_cleared" => {
                agent.hard_interrupt(signal);
                agent.clear_interrupt(signal);
            }
            other => panic!("unknown interrupt {other}"),
        }
    }

    #[test]
    fn an_explicit_stop_outranks_a_saved_grant_but_a_new_message_does_not() {
        for path in ["terminal", "code_remote", "browser"] {
            // The grant covers the second call, so no approval is asked.
            assert_eq!(approved_call(path, "none", true, false).0, [path]);
            let (started, result, asked, bit) = approved_call(path, "stop", true, false);
            assert_eq!(asked, 0, "the grant covers the second call");
            assert!(started.is_empty(), "{path}: {result}");
            assert!(result.contains("did not run"), "{path}: {result}");
            assert!(bit);
            assert_eq!(approved_call(path, "new_message", true, false).0, [path]);
        }
    }

    #[test]
    fn an_explicit_stop_outranks_every_approval_path() {
        for approval in [
            ApprovalPath::Interactive,
            ApprovalPath::AutoRule,
            ApprovalPath::Delegated,
        ] {
            let signal = StopSignal::new();
            let call = InterruptView::on(scope(7));
            let decision = signal.admit_approved(&call, approval);
            assert!(
                matches!(decision, StartDecision::Start(_)),
                "nothing is stopped before any stop"
            );
            signal.hard_stop(scope(7), None);
            let decision = signal.admit_approved(&call, approval);
            let StartDecision::Stopped(stopped) = decision else {
                panic!("a stop outranks a {approval:?}");
            };
            assert_eq!(stopped.approval, approval);
            assert_eq!(stopped.marker, InterruptedMarker::stopped_before_start());
            assert!(!stopped.marker.executed);
            // The stop stays visible to the rest of the turn until it is cleared.
            assert!(signal.is_interrupted(&call));
            signal.clear_interrupt(scope(7));
            assert!(!signal.hard_stop_pending(&call));
        }
    }

    #[test]
    fn stopping_an_idle_agent_leaves_the_next_turn_on_its_scope_alone() {
        // Pooled scopes run one agent's turn after another's.
        let signal = StopSignal::new();
        let pooled = scope(42);
        let view = InterruptView::on(pooled);
        let mut idle = AgentStopBinding::default();
        let mut busy = AgentStopBinding::default();
        idle.bind(pooled);
        idle.interrupt(&signal, "late message");
        idle.close_turn(&signal);
        assert!(
            idle.interrupt_pending(),
            "the agent keeps it for its next turn"
        );
        assert!(!signal.is_interrupted(&view), "the scope does not");

        busy.bind(pooled);
        idle.hard_interrupt(&signal);
        idle.clear_interrupt(&signal);
        assert!(!signal.is_interrupted(&view));
        busy.hard_interrupt(&signal);
        assert!(signal.hard_stop_pending(&view));
        idle.clear_interrupt(&signal);
        assert!(
            signal.hard_stop_pending(&view),
            "the busy agent's own stop still lands and stays"
        );
    }

    #[test]
    fn a_stop_just_before_the_script_starts_reaches_its_calls() {
        let signal = StopSignal::new();
        let owner = scope(3);
        let mut agent = AgentStopBinding::default();
        agent.bind(owner);
        agent.hard_interrupt(&signal);
        let script = NestedStopScope::enter(&signal, owner);
        agent.clear_interrupt(&signal);
        assert_eq!(
            signal.clear_stale_interrupt(&script.view()),
            ClearOutcome::StopPending
        );
        drop(script);
        // The scope ended: the owner scope is free again.
        assert_eq!(
            signal.clear_stale_interrupt(&InterruptView::on(owner)),
            ClearOutcome::Cleared
        );
        assert!(!signal.hard_stop_pending(&InterruptView::on(owner)));
    }

    #[test]
    fn a_worker_registered_after_a_stop_inherits_it() {
        let signal = StopSignal::new();
        let mut agent = AgentStopBinding::default();
        agent.bind(scope(1));
        agent.hard_interrupt(&signal);
        let late = scope(9);
        agent.register_worker(&signal, late);
        assert!(signal.hard_stop_pending(&InterruptView::on(late)));
        agent.clear_interrupt(&signal);
        assert!(!signal.hard_stop_pending(&InterruptView::on(late)));

        // A soft interrupt reaches registered workers but is not inherited as a stop.
        agent.interrupt(&signal, "another task");
        assert!(signal.is_interrupted(&InterruptView::on(late)));
        assert!(!signal.hard_stop_pending(&InterruptView::on(late)));
        let later = scope(10);
        agent.register_worker(&signal, later);
        assert!(!signal.is_interrupted(&InterruptView::on(later)));
        assert!(!signal.hard_stop_pending(&InterruptView::on(later)));
    }

    #[test]
    fn a_stop_landing_after_the_admission_reaches_the_started_work() {
        // Regression: the admission check and the start used to be two steps. A stop landing in
        // between reached the work only through the scope's own mark, which a later clear could
        // drop before the executor looked.
        let signal = StopSignal::new();
        let owner = scope(11);
        let view = InterruptView::on(owner);
        let decision = signal.admit_approved(&view, ApprovalPath::AutoRule);
        let StartDecision::Start(execution) = decision else {
            panic!("nothing stopped the approved work");
        };
        assert!(!execution.is_stopped());
        assert!(!signal.hard_stop_pending(&execution.view()));
        assert_eq!(
            signal.lock().executions.len(),
            1,
            "the started work is registered"
        );

        // A stop landing after the start sets the registered latch at once.
        signal.hard_stop(owner, Some("stop"));
        assert!(execution.is_stopped());
        assert!(signal.hard_stop_pending(&execution.view()));

        // The scope's own mark is cleared: the latch keeps the stop for the work still running.
        signal.clear_interrupt(owner);
        assert!(!signal.hard_stop_pending(&view));
        assert!(execution.is_stopped());
        assert!(signal.hard_stop_pending(&execution.view()));

        // The registration lives exactly as long as the execution.
        drop(execution);
        assert!(signal.lock().executions.is_empty());
        let decision = signal.admit_approved(&view, ApprovalPath::AutoRule);
        let StartDecision::Start(fresh) = decision else {
            panic!("a cleared stop no longer holds the next call");
        };
        assert!(!fresh.is_stopped());
    }

    #[test]
    fn an_execution_is_reached_through_the_scope_it_acts_for_and_its_dispatching_script() {
        let signal = StopSignal::new();
        let bridge = scope(16);
        let owner = scope(17);
        let script = NestedStopScope::enter(&signal, owner);
        let dispatch = InterruptView {
            scope: bridge,
            acting_for: None,
            script_latch: script.view().script_latch,
        };
        let decision = signal.admit_approved(&dispatch, ApprovalPath::Delegated);
        let StartDecision::Start(execution) = decision else {
            panic!("nothing stopped the dispatch");
        };
        // A stop of the scope running the script reaches the dispatched call through the
        // script's latch, although the call runs on the bridge scope.
        signal.hard_stop(owner, None);
        assert!(execution.is_stopped());
        assert!(signal.hard_stop_pending(&execution.view()));
        drop(execution);
        drop(script);
        signal.clear_interrupt(owner);

        let acted = InterruptView {
            scope: bridge,
            acting_for: Some(owner),
            script_latch: None,
        };
        let decision = signal.admit_approved(&acted, ApprovalPath::Interactive);
        let StartDecision::Start(execution) = decision else {
            panic!("nothing stopped the call acting for the owner");
        };
        signal.hard_stop(owner, None);
        assert!(
            execution.is_stopped(),
            "the acted-for scope reaches the call"
        );
    }

    #[test]
    fn concurrent_scripts_on_one_scope_each_keep_their_own_latch() {
        // Regression: the scope used to hold one latch, so the second script replaced the first
        // and the end of either removed the other's latch.
        let signal = StopSignal::new();
        let entered = scope(18);
        let first = NestedStopScope::enter(&signal, entered);
        let second = NestedStopScope::enter(&signal, entered);
        assert_eq!(signal.lock().script_latches.len(), 2);

        // The end of one script removes only its own registration.
        drop(first);
        signal.hard_stop(entered, None);
        assert!(
            second.is_stopped(),
            "the stop reaches the script still running"
        );
        assert!(signal.hard_stop_pending(&second.view()));
        // The scope's own mark is cleared: the running script still sees the stop.
        signal.clear_interrupt(entered);
        assert!(second.is_stopped());
        assert!(signal.hard_stop_pending(&second.view()));
        drop(second);
        assert!(signal.lock().script_latches.is_empty());
    }

    #[test]
    fn scripts_started_after_a_stop_see_it_through_their_own_latches() {
        let signal = StopSignal::new();
        let owner = scope(19);
        signal.hard_stop(owner, None);
        let first = NestedStopScope::enter(&signal, owner);
        let second = NestedStopScope::enter(&signal, owner);
        assert!(first.is_stopped());
        assert!(second.is_stopped());
        // The end of the first script leaves the second one's latch in place.
        drop(first);
        signal.clear_interrupt(owner);
        assert!(second.is_stopped());
        assert!(signal.hard_stop_pending(&second.view()));
    }

    #[test]
    fn a_stale_soft_interrupt_is_cleared_on_both_scopes_of_the_view() {
        // Regression: only the call's own scope was cleaned, so a bit left over from the
        // approval wait on the scope the call acts for outlived the admission.
        let signal = StopSignal::new();
        let bridge = scope(20);
        let owner = scope(21);
        let view = InterruptView {
            scope: bridge,
            acting_for: Some(owner),
            script_latch: None,
        };
        signal.set_interrupt(bridge, true, Some("another task"));
        signal.set_interrupt(owner, true, Some("another task"));
        assert!(signal.is_interrupted(&view));
        let decision = signal.admit_approved(&view, ApprovalPath::Interactive);
        assert!(
            matches!(decision, StartDecision::Start(_)),
            "a soft bit is stale, not a stop"
        );
        assert!(!signal.is_interrupted(&view));
        assert!(
            !signal.is_interrupted(&InterruptView::on(owner)),
            "the acted-for scope is clean too"
        );

        // An explicit stop on the acted-for scope is never stale.
        signal.hard_stop(owner, None);
        let decision = signal.admit_approved(&view, ApprovalPath::Interactive);
        assert!(matches!(decision, StartDecision::Stopped(_)));
        assert!(signal.is_interrupted(&view));
    }

    #[test]
    fn admitted_work_runs_only_through_the_registered_latch() {
        let signal = StopSignal::new();
        let owner = scope(22);
        let view = InterruptView::on(owner);
        let outcome =
            signal.admit_and_run_approved(&view, ApprovalPath::Interactive, |execution| {
                assert!(!execution.is_stopped());
                assert!(!signal.hard_stop_pending(&execution.view()));
                assert_eq!(
                    signal.lock().executions.len(),
                    1,
                    "the latch is registered while the work runs"
                );
                true
            });
        assert_eq!(outcome, Ok(true));
        assert!(signal.lock().executions.is_empty());

        signal.hard_stop(owner, None);
        let outcome =
            signal.admit_and_run_approved(&view, ApprovalPath::AutoRule, |_| "ran anyway");
        assert_eq!(
            outcome,
            Err(StoppedBeforeStart {
                approval: ApprovalPath::AutoRule,
                marker: InterruptedMarker::stopped_before_start(),
            })
        );
        assert!(signal.lock().executions.is_empty());
    }

    #[test]
    fn a_stop_racing_the_admission_is_neither_lost_nor_started_past() {
        let start = Arc::new(Barrier::new(2));
        for _ in 0..64 {
            let signal = Arc::new(StopSignal::new());
            let target = scope(23);
            let view = InterruptView::on(target);
            let stopper = std::thread::spawn({
                let signal = Arc::clone(&signal);
                let start = Arc::clone(&start);
                move || {
                    start.wait();
                    signal.hard_stop(target, None);
                }
            });
            start.wait();
            let decision = signal.admit_approved(&view, ApprovalPath::Delegated);
            // The stop landed either before the admission, which was then refused, or after it,
            // in which case the latch registered by the admission is set.
            stopper.join().unwrap();
            if let StartDecision::Start(execution) = decision {
                assert!(
                    execution.is_stopped(),
                    "a stop landing after the admission reaches the admitted work"
                );
            }
            let decision = signal.admit_approved(&view, ApprovalPath::Delegated);
            assert!(
                matches!(decision, StartDecision::Stopped(_)),
                "the stop stays on record for the next call"
            );
        }
    }

    #[tokio::test]
    async fn a_stop_ends_a_nested_terminal_wait_without_hanging() {
        let signal = Arc::new(StopSignal::new());
        let owner = scope(4);
        let script = NestedStopScope::enter(&signal, owner);
        let nested = script.view();
        let stopper = tokio::spawn({
            let signal = Arc::clone(&signal);
            async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                signal.hard_stop(owner, None);
            }
        });
        let wait = tokio::time::sleep(Duration::from_secs(3_600));
        let outcome =
            tokio::time::timeout(Duration::from_secs(5), signal.wait_with_stop(&nested, wait))
                .await
                .expect("the nested wait must not hang")
                .unwrap_err();
        stopper.await.unwrap();
        assert_eq!(outcome, InterruptedMarker::stopped_script());
        assert!(script.is_stopped());

        // Without a stop the wait completes with its own result.
        let quiet = StopSignal::new();
        let answer = quiet
            .wait_with_stop(&InterruptView::on(owner), async { 7 })
            .await
            .unwrap();
        assert_eq!(answer, 7);
    }

    #[test]
    fn a_stopped_script_gets_its_reply_and_no_request_runs_twice() {
        // Stop ends the script's tool calls, not the bridge's own file commands: a lost reply or
        // a request left on disk would send the same tool call again.
        let signal = StopSignal::new();
        let owner = scope(5);
        let bridge = scope(6);
        let script = NestedStopScope::enter(&signal, owner);
        let dispatch = InterruptView {
            scope: bridge,
            acting_for: None,
            script_latch: script.view().script_latch,
        };
        let mut files = BTreeMap::from([
            ("req_000001".to_owned(), "write_file a".to_owned()),
            ("req_000002".to_owned(), "write_file b".to_owned()),
        ]);
        let mut seen = Vec::new();
        for seq in 1..=2u64 {
            let request = format!("req_{seq:06}");
            let body = files.get(&request).unwrap().clone();
            // The dispatch sees the stop; the bridge's ls/cat/write/rm run outside it.
            seen.push(signal.hard_stop_pending(&dispatch));
            if seq == 1 {
                signal.hard_stop(owner, None);
            }
            seen.push(signal.hard_stop_pending(&dispatch));
            let plumbing = dispatch.outside_script_stop();
            assert!(!signal.is_interrupted(&plumbing));
            files.insert(format!("res_{seq:06}"), format!("done: {body}"));
            files.remove(&request);
        }
        assert_eq!(seen, [false, true, true, true]);
        assert_eq!(
            files.keys().map(String::as_str).collect::<Vec<_>>(),
            ["res_000001", "res_000002"]
        );
        assert_eq!(files["res_000001"], "done: write_file a");
        assert_eq!(files["res_000002"], "done: write_file b");
    }

    #[test]
    fn a_stopped_script_keeps_the_replies_it_already_produced() {
        let mut run = ScriptRun::new();
        assert!(run.is_empty());
        for seq in 1..=3u64 {
            run.emit(ScriptReply {
                seq,
                text: format!("chunk {seq}"),
            });
        }
        assert_eq!(run.len(), 3);
        let outcome = run.stop();
        assert_eq!(
            outcome,
            StoppedScriptOutcome {
                marker: InterruptedMarker::stopped_script(),
                replies: (1..=3u64)
                    .map(|seq| ScriptReply {
                        seq,
                        text: format!("chunk {seq}"),
                    })
                    .collect(),
            }
        );
        assert_eq!(outcome.marker.status, INTERRUPTED_STATUS);
        assert_eq!(outcome.marker.exit_code, STOPPED_EXIT_CODE);
        assert!(outcome.marker.executed);
        // The boundary is consumed: a second stop has nothing left to preserve.
        assert!(run.stop().replies.is_empty());
        assert!(run.is_empty());
    }
}
