//! Terminal lifecycle and the transport boundary between the TUI and the agent.
//!
//! The UI never depends on `AIAgent` internals.  It talks to any implementation
//! of [`TuiDriver`], which can be backed by the in-process agent, a gateway, a
//! test double, or a remote session manager.  [`TerminalGuard`] owns raw-mode
//! and alternate-screen restoration, including unwinding after a panic.

use std::collections::BTreeSet;
use std::future::Future;
use std::io;
use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use hermes_core::{
    AgentEvent, ApprovalChoice, HermesError, HermesResult, SessionId, is_steer_refusal,
};
use hermes_security::Redactor;
use hermes_security::redact::{ensure_owner_only_history_file, prompt_carries_credential};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::state::{
    AppState, ApprovalsCommand, CanonicalModelPayload, ModalKind, UiAction,
    sanitize_terminal_inline,
};

/// Boxed, object-safe future returned by [`TuiDriver`] methods.
pub type DriverFuture<'a, T> = Pin<Box<dyn Future<Output = HermesResult<T>> + Send + 'a>>;

/// Receiver for live [`AgentEvent`] updates.
pub type TuiEventReceiver = mpsc::Receiver<AgentEvent>;

/// Terminal input poll interval, which doubles as the redraw cadence.
const INPUT_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Bounded capacity of the terminal input channel.
const INPUT_CHANNEL_CAPACITY: usize = 16;

/// Maximum number of queued agent events drained before drawing and reading input.
pub(crate) const MAX_EVENTS_PER_FRAME: usize = 128;

/// Transport boundary between the terminal UI and an agent implementation.
///
/// Implementations should validate and queue work quickly.  All methods are
/// object-safe and use boxed futures so this crate needs neither `async-trait`
/// nor any knowledge of the concrete agent type.
pub trait TuiDriver: Send + Sync {
    /// Submit a new user prompt and begin a turn.
    fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()>;

    /// Submit a prompt with the images attached to the same submission.
    ///
    /// Drivers that cannot transport images keep the text-only behavior.
    fn submit_prompt_with_images(
        &self,
        prompt: String,
        _images: Vec<String>,
    ) -> DriverFuture<'_, ()> {
        self.submit_prompt(prompt)
    }

    /// Redirect the currently running turn without starting a new session.
    fn steer(&self, prompt: String) -> DriverFuture<'_, ()>;

    /// Redirect the running turn while carrying its attached images.
    ///
    /// Drivers that cannot transport images keep the text-only behavior.
    fn steer_with_images(&self, prompt: String, _images: Vec<String>) -> DriverFuture<'_, ()> {
        self.steer(prompt)
    }

    /// Cancel the currently running turn, if any.
    fn cancel(&self) -> DriverFuture<'_, ()>;

    /// Start a fresh session and make it active.
    fn new_session(&self) -> DriverFuture<'_, ()>;

    /// Switch to a previously persisted session.
    fn switch_session(&self, session_id: String) -> DriverFuture<'_, ()>;

    /// Answer an outstanding human-in-the-loop approval request.
    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()>;

    /// Answer a specific outstanding approval request identified by `call_id`.
    ///
    /// Defaults to failing closed so a driver that cannot route a decision to
    /// the exact gated call never silently approves or denies a different one.
    fn respond_approval_for_call(
        &self,
        _call_id: &str,
        _choice: ApprovalChoice,
    ) -> DriverFuture<'_, ()> {
        Box::pin(async {
            Err(HermesError::Validation(
                "Call-scoped approval is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Subscribe to live turn, tool, reasoning, and subagent events.
    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver>;

    /// Update the active model identifier.
    ///
    /// The default accepts the request silently for drivers that cannot
    /// change models at runtime.
    fn set_model(&self, _model: String) -> DriverFuture<'_, ()> {
        Box::pin(async { Ok(()) })
    }

    /// Update the active model, provider, and reasoning effort as one route.
    ///
    /// Drivers that know only the model id retain their existing behavior for
    /// model-only changes. Provider or reasoning options are never discarded:
    /// such a driver must either implement this method or report unsupported.
    fn change_model(&self, payload: CanonicalModelPayload) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if payload.provider.is_some() || payload.reasoning.is_some() {
                return Err(HermesError::Validation(
                    "The active driver does not support provider or reasoning model options."
                        .to_owned(),
                ));
            }
            self.set_model(payload.model).await
        })
    }

    /// Return model identifiers available for `/model` query ranking.
    ///
    /// Drivers without a catalog preserve free-form model selection by
    /// returning an empty vector.
    fn available_models(&self) -> DriverFuture<'_, Vec<String>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    /// Compact the active session's conversation context.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn compact(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Context compaction is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Roll back the workspace to the most recent checkpoint.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn undo(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Checkpoint rollback is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Take back the last user exchange and run its prompt again.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn retry(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Retrying the last exchange is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Fork the active session into a new branch, optionally titled `label`.
    ///
    /// Defaults to returning an informative unsupported notice so existing
    /// drivers remain source-compatible.
    fn fork_session(&self, _label: Option<String>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Session forking is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Enable or disable read-only plan mode.
    ///
    /// Defaults to failing closed with [`HermesError::Validation`] so the UI
    /// never presents an unenforced plan-mode indicator.
    fn set_plan_mode(&self, _enabled: bool) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Err(HermesError::Validation(
                "Plan mode is not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Apply one `/approvals` subcommand to the active session's
    /// preapproved-only approval behavior.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn approvals(&self, _command: ApprovalsCommand) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Approval commands are not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Apply a live `/reasoning [--global|--session] <effort>` to the active
    /// session through the driver's `slash.exec` route.
    ///
    /// The update must reach the live session's agent immediately - not a
    /// slash-worker copy - so the very next turn runs under the new effort.
    /// `global` names the upstream `--global` scope, which persists the pick
    /// in the profile configuration instead of the live session only.
    /// Defaults to failing closed with [`HermesError::Validation`] so the
    /// interface never records an effort the live session does not run under.
    fn set_reasoning_effort(
        &self,
        _effort: String,
        _global: bool,
    ) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Err(HermesError::Validation(
                "Reasoning effort changes are not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Return the target session's override or the configured default effort.
    fn session_reasoning_effort(&self, _session_id: &SessionId) -> Option<String> {
        None
    }

    /// Apply a live `/yolo [on|off]` to the active session through the
    /// driver's `slash.exec` route.
    ///
    /// `None` toggles the session's current approval state. The update must
    /// reach the live session's approval gate immediately - never a
    /// slash-worker copy - so the next gated call is decided under the new
    /// mode. Defaults to returning an informative notice so existing drivers
    /// remain source-compatible.
    fn set_session_yolo(&self, _enabled: Option<bool>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Approval commands are not supported by the active driver.".to_owned(),
            ))
        })
    }

    /// Return a redacted status summary for the active session, or `None` to
    /// fall back to [`AppState::status_summary`].
    fn status_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async { Ok(None) })
    }

    /// Return a summary of scheduled cron jobs.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn cron_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Cron job summary is not available from the active driver.".to_owned(),
            ))
        })
    }

    /// Return a summary of configured tool hooks.
    ///
    /// Defaults to returning an informative notice when unavailable.
    fn hooks_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Tool hook status is not available from the active driver.".to_owned(),
            ))
        })
    }

    /// Return a summary of live, queued, and recently finished delegated work.
    ///
    /// Defaults to an informative notice for drivers without a live roster.
    fn agents_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async {
            Ok(Some(
                "Subagent status is not available from the active driver.".to_owned(),
            ))
        })
    }
}

/// Restores raw mode and the alternate screen on every exit path.
///
/// `TerminalGuard` is idempotent: dropping it after an explicit
/// [`TerminalGuard::restore`] is a no-op.  Dropping during panic unwinding still
/// restores the user's terminal before the process terminates.
#[must_use = "the terminal guard must live for the duration of the interactive loop"]
pub struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    /// Enter raw mode and the alternate screen.
    ///
    /// Mouse capture is deliberately left disabled: this shell has no mouse
    /// handlers, and capture would block the terminal's native selection and
    /// copy/paste while discarding every mouse event.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the terminal cannot be placed into raw mode or
    /// the alternate screen cannot be entered.  Raw mode is rolled back when
    /// entering the alternate screen fails.
    pub fn new() -> HermesResult<Self> {
        enable_raw_mode()?;
        if let Err(error) = execute!(io::stdout(), EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(error.into());
        }
        Ok(Self { active: true })
    }

    /// Restore the terminal immediately and mark the guard inactive.
    ///
    /// # Errors
    ///
    /// Returns the first I/O error encountered while leaving the alternate
    /// screen or disabling raw mode.  All restoration steps are attempted even
    /// when an earlier step fails.
    pub fn restore(&mut self) -> HermesResult<()> {
        if !self.active {
            return Ok(());
        }
        self.active = false;
        let mut stdout = io::stdout();
        let screen = execute!(stdout, LeaveAlternateScreen);
        let raw = disable_raw_mode();
        let flushed = stdout.flush();
        screen?;
        raw?;
        flushed?;
        Ok(())
    }

    /// Whether the guard still owns the alternate screen and raw mode.
    pub fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// Run the interactive terminal loop until the user asks to quit.
///
/// The loop renders at a steady cadence, forwards keyboard intents through
/// [`TuiDriver`], and drains live event updates.  Terminal input is read on
/// the blocking pool so incoming [`AgentEvent`]s render immediately without
/// parking a Tokio worker thread, and recoverable driver errors are displayed
/// as status banners instead of exiting the interface.  Terminal state is
/// always restored, including on early return or unwind.
///
/// # Errors
///
/// Returns I/O errors from terminal setup, drawing, input reading, or terminal
/// restoration.  Driver errors produced while forwarding an action are
/// reported in-application and never abort the loop.
pub async fn run_interactive_tui(
    mut state: AppState,
    driver: Arc<dyn TuiDriver>,
) -> HermesResult<()> {
    let mut guard = TerminalGuard::new()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    state.set_available_models(driver.available_models().await?);
    let mut events = driver.subscribe_events().await?;
    let mut input = spawn_input_reader();
    let mut events_closed = false;
    let mut needs_redraw = true;

    loop {
        let (drained, session_switched) =
            drain_events_bounded_with_switch(&mut state, &mut events, MAX_EVENTS_PER_FRAME);
        if drained > 0 {
            sync_switched_reasoning(&mut state, &driver, session_switched);
            needs_redraw = true;
        }
        if flush_pending_denials(&mut state, &driver).await > 0 {
            needs_redraw = true;
        }
        if flush_queued_next_prompts(&mut state, &driver).await {
            needs_redraw = true;
        }
        state.tick_spinner();
        if state.is_busy {
            needs_redraw = true;
        }
        if needs_redraw {
            // The approval grace window starts at the first actual paint, not
            // at request arrival: a resize or slow terminal must not consume
            // it before the person has seen the command.
            state.mark_approval_drawn();
            let area = terminal.size()?;
            crate::render::prepare_frame(&mut state, area.width, area.height);
            terminal.draw(|frame| crate::render::render(frame, &state))?;
            needs_redraw = false;
        }

        if state.should_quit {
            break;
        }

        tokio::select! {
            biased;
            maybe_input = input.recv() => match maybe_input {
                Some(Ok(pressed)) => {
                    needs_redraw = true;
                    if handle_input(&mut state, &driver, pressed).await {
                        break;
                    }
                }
                Some(Err(error)) => return Err(HermesError::Io(error)),
                None => {
                    return Err(HermesError::Protocol(
                        "the terminal input reader exited unexpectedly".to_owned(),
                    ));
                }
            },
            maybe_event = events.recv(), if !events_closed => {
                if let Some(event) = maybe_event {
                    let session_switched = matches!(&event, AgentEvent::SessionSwitched { .. });
                    state.apply_agent_event(event);
                    sync_switched_reasoning(&mut state, &driver, session_switched);
                    needs_redraw = true;
                    flush_pending_denials(&mut state, &driver).await;
                } else {
                    events_closed = true;
                    handle_event_stream_closed(&mut state);
                    needs_redraw = true;
                }
            },
            () = tokio::time::sleep(INPUT_POLL_INTERVAL) => {}
        }
    }

    terminal.show_cursor()?;
    guard.restore()?;
    Ok(())
}

fn sync_switched_reasoning(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
    session_switched: bool,
) {
    if session_switched {
        state.reasoning_effort = driver.session_reasoning_effort(&state.session_id);
    }
}

/// Mark the active turn idle and surface an error banner when the agent event
/// stream closes unexpectedly, so the composer cannot stay wedged as busy.
pub(crate) fn handle_event_stream_closed(state: &mut AppState) {
    state.is_busy = false;
    report_driver_error(
        state,
        &HermesError::Protocol("the agent event stream closed unexpectedly".to_owned()),
    );
}

/// Apply one terminal key press, returning `true` when the user asked to quit.
async fn handle_input(state: &mut AppState, driver: &Arc<dyn TuiDriver>, pressed: Event) -> bool {
    let Event::Key(key) = pressed else {
        return false;
    };
    if key.kind != KeyEventKind::Press {
        return false;
    }
    let Some(action) = state.handle_key(key) else {
        return false;
    };
    dispatch_action(state, driver, action).await
}

/// Forward one UI action to its driver, reporting failures in-application.
///
/// Driver errors never exit the interface: they are surfaced as an error
/// status banner, and submit/cancel failures additionally clear the busy
/// flag so a rejected turn cannot wedge the composer.
pub(crate) async fn dispatch_action(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
    action: UiAction,
) -> bool {
    match action {
        UiAction::SubmitPrompt(prompt) => {
            if let Err(error) = driver.submit_prompt(prompt).await {
                report_driver_error(state, &error);
                state.is_busy = false;
            }
        }
        UiAction::SubmitPromptWithImages(prompt) => {
            let images = prompt.images.clone();
            if let Err(error) = driver
                .submit_prompt_with_images(prompt.text, prompt.images)
                .await
            {
                report_driver_error(state, &error);
                state.is_busy = false;
                // The turn never started, so the attachments belong back in
                // the composer instead of disappearing with the failed call.
                state.restore_attached_images(images);
            }
        }
        UiAction::Steer(prompt) => {
            // Only a provable turn-cannot-accept-steer refusal becomes the
            // next message. Validation, capacity, and transport errors stay
            // visible errors and never silently reissue the text as a prompt.
            if let Err(error) = driver.steer(prompt.clone()).await {
                if is_steer_refusal(&error) {
                    state.queue_next_prompt(prompt);
                    report_driver_notice(
                        state,
                        "info",
                        "Steer was not taken; queued as the next message.",
                    );
                } else {
                    report_driver_error(state, &error);
                }
            }
        }
        UiAction::SteerWithImages(prompt) => {
            let images = prompt.images.clone();
            if let Err(error) = driver
                .steer_with_images(prompt.text.clone(), images.clone())
                .await
            {
                if is_steer_refusal(&error) {
                    state.queue_prompt(prompt);
                    report_driver_notice(
                        state,
                        "info",
                        "Steer was not taken; queued as the next message.",
                    );
                } else {
                    report_driver_error(state, &error);
                    // A non-refusal failure leaves the turn untouched, so the
                    // attachments return to the composer instead of
                    // vanishing with the failed call.
                    state.restore_attached_images(images);
                }
            }
        }
        UiAction::CancelTurn => {
            if let Err(error) = driver.cancel().await {
                report_driver_error(state, &error);
                state.is_busy = false;
            }
        }
        UiAction::NewSession => {
            if let Err(error) = driver.new_session().await {
                report_driver_error(state, &error);
            }
        }
        UiAction::SwitchSession(session_id) => {
            if let Err(error) = driver.switch_session(session_id.0).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ApprovalDecision { call_id, choice } => {
            if let Err(error) = driver.respond_approval_for_call(&call_id, choice).await {
                report_driver_error(state, &error);
            }
        }
        UiAction::ChangeModel(payload) => {
            let reasoning = payload.reasoning.clone();
            match driver.change_model(payload).await {
                Ok(()) => {
                    if reasoning.is_some() {
                        state.reasoning_effort = reasoning;
                    }
                }
                Err(error) => report_driver_error(state, &error),
            }
        }
        UiAction::Compact => apply_optional_notice(state, driver.compact().await),
        UiAction::Undo => apply_optional_notice(state, driver.undo().await),
        UiAction::Retry => apply_optional_notice(state, driver.retry().await),
        UiAction::ForkSession(label) => {
            apply_optional_notice(state, driver.fork_session(label).await);
        }
        UiAction::SetPlanMode(enabled) => {
            apply_plan_mode(state, driver, enabled).await;
        }
        UiAction::Approvals(command) => {
            apply_optional_notice(state, driver.approvals(command).await);
        }
        UiAction::SetReasoningEffort { effort, global } => {
            apply_reasoning_effort(state, driver, effort, global).await;
        }
        UiAction::SetReasoningDisplay(_) | UiAction::ChangeTheme(_) => {
            // Interface-owned display and theme mutations are already applied to `state`.
        }
        UiAction::SetSessionYolo(enabled) => {
            apply_optional_notice(state, driver.set_session_yolo(enabled).await);
        }
        UiAction::ShowStatus => apply_status_summary(state, driver).await,
        UiAction::ShowCron => apply_optional_notice(state, driver.cron_summary().await),
        UiAction::ShowHooks => apply_optional_notice(state, driver.hooks_summary().await),
        UiAction::ShowAgents => apply_optional_notice(state, driver.agents_summary().await),
        UiAction::Quit => {
            if quit_session(state, driver).await {
                return true;
            }
        }
    }
    false
}

/// Drain at most `max_events` already-queued agent events into `state`.
///
/// Draining stops early after the first visible reply text of a turn or
/// segment, leaving later deltas for the next frame so that first paint does
/// not wait for the rest of the batch.  A paint request left by an event handled
/// directly by the select branch also defers the whole batch by one frame.
#[cfg(test)]
pub(crate) fn drain_events_bounded(
    state: &mut AppState,
    events: &mut TuiEventReceiver,
    max_events: usize,
) -> usize {
    drain_events_bounded_with_switch(state, events, max_events).0
}

fn drain_events_bounded_with_switch(
    state: &mut AppState,
    events: &mut TuiEventReceiver,
    max_events: usize,
) -> (usize, bool) {
    if state.take_immediate_paint() {
        return (0, false);
    }

    let mut drained = 0;
    let mut session_switched = false;
    while drained < max_events {
        let Ok(event) = events.try_recv() else {
            break;
        };
        session_switched |= matches!(&event, AgentEvent::SessionSwitched { .. });
        state.apply_agent_event(event);
        drained += 1;
        if state.take_immediate_paint() {
            break;
        }
    }
    (drained, session_switched)
}

/// Explicitly deny any approval prompts superseded by newer events.
///
/// Returns the number of denials processed so the frame loop can redraw only
/// when an async flush actually changed visible state.
pub(crate) async fn flush_pending_denials(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
) -> usize {
    let pending = state.take_pending_denials();
    let count = pending.len();
    for call_id in pending {
        if let Err(error) = driver
            .respond_approval_for_call(&call_id, ApprovalChoice::Deny)
            .await
        {
            report_driver_error(state, &error);
        }
    }
    count
}

/// Submit the next prompt queued after a steer the active turn refused once
/// that turn has ended.
///
/// Returns whether a queued prompt was consumed, including prompts whose
/// submission failed and surfaced an error banner.
pub(crate) async fn flush_queued_next_prompts(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
) -> bool {
    if state.is_busy {
        return false;
    }
    let mut consumed = false;
    while let Some(prompt) = state.take_next_prompt_entry() {
        consumed = true;
        let images = prompt.images.clone();
        let submitted = if prompt.images.is_empty() {
            driver.submit_prompt(prompt.text).await
        } else {
            driver
                .submit_prompt_with_images(prompt.text, prompt.images)
                .await
        };
        if let Err(error) = submitted {
            report_driver_error(state, &error);
            state.is_busy = false;
            // The queued turn never started, so its attachments return to
            // the composer instead of disappearing with the failed call.
            state.restore_attached_images(images);
            continue;
        }
        state.is_busy = true;
        state.auto_follow = true;
        break;
    }
    consumed
}

fn apply_optional_notice(state: &mut AppState, result: HermesResult<Option<String>>) {
    match result {
        Ok(Some(message)) => report_driver_notice(state, "info", &message),
        Ok(None) => {}
        Err(error) => report_driver_error(state, &error),
    }
}

/// Apply one live `/reasoning <effort>` through the driver.
///
/// The interface's own effort record moves only when the driver reports the
/// update as applied: an unsupported or failing driver must never leave the
/// interface claiming an effort the live session does not run under. A
/// `--global` pick persists for future sessions and applies on restart, so it
/// leaves the live session - and the interface's record of it - unchanged.
async fn apply_reasoning_effort(
    state: &mut AppState,
    driver: &Arc<dyn TuiDriver>,
    effort: String,
    global: bool,
) {
    match driver.set_reasoning_effort(effort.clone(), global).await {
        Ok(notice) => {
            if !global {
                state.reasoning_effort = Some(effort.clone());
            }
            let message = notice.unwrap_or_else(|| format!("Reasoning effort set to {effort}."));
            report_driver_notice(state, "info", &message);
        }
        Err(error) => report_driver_error(state, &error),
    }
}

/// Apply one `/plan` toggle through the driver.
///
/// The interface's own plan-mode record moves only when the driver reports
/// the update as applied, so the indicator never claims a mode the live
/// session does not enforce. A refusal is a warning, not an error: refusing
/// read-only mode when it cannot be enforced is the driver working.
async fn apply_plan_mode(state: &mut AppState, driver: &Arc<dyn TuiDriver>, enabled: bool) {
    match driver.set_plan_mode(enabled).await {
        Ok(notice) => {
            state.plan_mode = enabled;
            let message = notice.unwrap_or_else(|| {
                if enabled {
                    "Plan mode is ON (read-only).".to_owned()
                } else {
                    "Plan mode is OFF.".to_owned()
                }
            });
            report_driver_notice(state, "info", &message);
        }
        Err(error) => report_driver_notice(state, "warn", &error.to_string()),
    }
}

/// Display the active session's status summary, falling back to the
/// interface's own summary when the driver offers none.
async fn apply_status_summary(state: &mut AppState, driver: &Arc<dyn TuiDriver>) {
    match driver.status_summary().await {
        Ok(Some(summary)) => report_driver_notice(state, "info", &summary),
        Ok(None) => {
            let summary = state.status_summary();
            report_driver_notice(state, "info", &summary);
        }
        Err(error) => report_driver_error(state, &error),
    }
}

/// Deny the active approval, flush superseded denials, and cancel the turn.
///
/// Returns whether the session asked to quit, which alone ends the
/// interactive loop.
async fn quit_session(state: &mut AppState, driver: &Arc<dyn TuiDriver>) -> bool {
    let active_approval =
        if let ModalKind::Approval { call_id, .. } = std::mem::take(&mut state.modal) {
            Some(call_id)
        } else {
            None
        };
    let mut denial: HermesResult<()> = Ok(());
    if let Some(call_id) = active_approval {
        denial = driver
            .respond_approval_for_call(&call_id, ApprovalChoice::Deny)
            .await;
    }
    if let Err(error) = denial {
        report_driver_error(state, &error);
    }
    flush_pending_denials(state, driver).await;
    let _ = driver.cancel().await;
    true
}

/// Display a driver notice after redacting secrets and stripping C0/C1 control
/// and Unicode bidirectional formatting characters.
///
/// Redaction runs on both sides of the strip: a control or bidirectional mark
/// can split a credential-shaped value so the first pass misses it, and
/// stripping the mark then reassembles the live credential.  The second pass
/// catches every secret shape that only exists after normalization.
pub(crate) fn report_driver_notice(state: &mut AppState, level: &str, message: &str) {
    let redacted = Redactor::redact_text(message, None);
    let stripped = sanitize_terminal_inline(&redacted);
    let clean = Redactor::redact_text(&stripped, None);
    state.apply_agent_event(AgentEvent::Status {
        level: level.to_owned(),
        message: clean,
    });
}

/// Display a recoverable driver failure as an in-application error banner.
pub(crate) fn report_driver_error(state: &mut AppState, error: &HermesError) {
    report_driver_notice(state, "error", &error.to_string());
}

/// Spawn the blocking-pool terminal reader and return its event channel.
///
/// Crossterm's global event source is owned exclusively by this one task, so
/// polls never overlap and Tokio worker threads stay free for event streaming
/// and rendering.  The reader exits once the channel closes or input fails.
fn spawn_input_reader() -> mpsc::Receiver<io::Result<Event>> {
    let (input_tx, input_rx) = mpsc::channel(INPUT_CHANNEL_CAPACITY);
    tokio::task::spawn_blocking(move || {
        loop {
            if input_tx.is_closed() {
                break;
            }
            match event::poll(INPUT_POLL_INTERVAL) {
                Ok(true) => match event::read() {
                    Ok(pressed) => {
                        if input_tx.blocking_send(Ok(pressed)).is_err() {
                            break;
                        }
                    }
                    Err(error) => {
                        let _ = input_tx.blocking_send(Err(error));
                        break;
                    }
                },
                Ok(false) => {}
                Err(error) => {
                    let _ = input_tx.blocking_send(Err(error));
                    break;
                }
            }
        }
    });
    input_rx
}

// ------------------------------------------------------ credential-safe history

/// The grace window, in milliseconds, an exit waits for a gateway save before
/// falling back to a local save.
pub const HISTORY_GRACE_MS: u64 = 750;

/// The bounded wait, in milliseconds, an exit gives a dead socket before it
/// leaves.
pub const EXIT_CLOSE_TIMEOUT_MS: u64 = 1_500;

/// Whether prompt history is screened on this machine.
///
/// The dashboard TUI mode and a gateway on this machine both save prompts
/// here, so a credential-bearing prompt is screened locally. A gateway on
/// another machine saves prompts there, so this machine writes them unchecked.
#[must_use]
pub fn should_screen_prompt_history_locally(
    dashboard_tui_mode: bool,
    gateway_url: Option<&str>,
) -> bool {
    dashboard_tui_mode || gateway_url.is_none_or(|url| url.trim().is_empty())
}

/// A prompt history that holds credential-bearing prompts in memory only.
///
/// Recall (Up/Down) still sees them for this session, but they never reach the
/// persisted file and never appear in auto-suggest. The file is created
/// owner-only. No redaction preference decides: a prompt that only looks like a
/// credential is left out too.
#[derive(Debug, Default)]
pub struct CredentialSafePromptHistory {
    /// Every prompt, oldest first.
    strings: Vec<String>,
    /// Credential-bearing prompts, recalled in memory only.
    memory_only: BTreeSet<String>,
    /// The history file, when persistence is enabled.
    filename: Option<PathBuf>,
}

impl CredentialSafePromptHistory {
    /// Create an in-memory history.
    #[must_use]
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Create a history persisted to `filename`.
    #[must_use]
    pub fn file(filename: impl Into<PathBuf>) -> Self {
        Self {
            filename: Some(filename.into()),
            ..Self::default()
        }
    }

    /// Load the history from its file, skipping unreadable lines.
    ///
    /// # Errors
    ///
    /// Returns an I/O error when the file cannot be read.
    pub fn load(&mut self) -> std::io::Result<()> {
        let Some(filename) = &self.filename else {
            return Ok(());
        };
        let content = std::fs::read_to_string(filename)?;
        for line in content.lines() {
            let Some(decoded) = decode_history_line(line) else {
                continue;
            };
            if !decoded.is_empty() && self.strings.last().is_none_or(|last| last != &decoded) {
                self.strings.push(decoded);
            }
        }
        Ok(())
    }

    /// Append a prompt, keeping credential-bearing ones in memory only.
    pub fn append(&mut self, line: &str) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.strings.last().is_some_and(|last| last == trimmed) {
            return;
        }
        if prompt_carries_credential(trimmed) {
            self.memory_only.insert(trimmed.to_owned());
        } else if let Some(filename) = &self.filename {
            let _ = ensure_owner_only_history_file(filename);
            self.persist(trimmed);
        }
        self.strings.push(trimmed.to_owned());
    }

    /// What auto-suggest paints: memory-only prompts keep their slot as an
    /// empty string so identical ordinary prompts separated by a hidden prompt
    /// are not collapsed.
    #[must_use]
    pub fn get_strings(&self) -> Vec<String> {
        self.strings
            .iter()
            .map(|text| {
                if self.memory_only.contains(text) {
                    String::new()
                } else {
                    text.clone()
                }
            })
            .collect()
    }

    /// The recall list (Up/Down), including memory-only prompts.
    #[must_use]
    pub fn recall(&self) -> &[String] {
        &self.strings
    }

    /// Persist one ordinary prompt to the file.
    fn persist(&self, prompt: &str) {
        use std::io::Write as _;
        let Some(filename) = &self.filename else {
            return;
        };
        let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(filename)
        else {
            return;
        };
        for line in prompt.split('\n') {
            let _ = writeln!(file, "+{line}");
        }
    }
}

/// Decode one history file line, or `None` when it is not a prompt line.
fn decode_history_line(line: &str) -> Option<String> {
    let decoded = line.strip_prefix('+')?;
    (!decoded.is_empty()).then(|| decoded.to_owned())
}

/// A queue of prompts the gateway has not saved yet, oldest first.
///
/// The handover to a local save is synchronous, so an exit that waits for
/// nothing (a second Ctrl+C) can call it last.
#[derive(Debug, Default)]
pub struct PromptHistorySaveQueue {
    /// Prompts not known to be saved yet, oldest first.
    unsaved: Vec<String>,
    /// Whether an exit is already waiting for the gateway.
    flight: bool,
}

impl PromptHistorySaveQueue {
    /// Create an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether any prompt is still unsaved.
    #[must_use]
    pub fn has_unsaved(&self) -> bool {
        !self.unsaved.is_empty()
    }

    /// Queue a prompt the gateway has not saved yet.
    pub fn push(&mut self, prompt: String) {
        self.unsaved.push(prompt);
    }

    /// The unsaved prompts, oldest first.
    #[must_use]
    pub fn unsaved(&self) -> &[String] {
        &self.unsaved
    }

    /// Hand every unsaved prompt to the local saver, clearing the queue.
    ///
    /// The handover is synchronous, so an exit that waits for nothing (a
    /// second Ctrl+C) can call it last.
    pub fn save_locally<F>(&mut self, mut saver: F)
    where
        F: FnMut(&[String]),
    {
        if self.unsaved.is_empty() {
            return;
        }
        let prompts = std::mem::take(&mut self.unsaved);
        saver(&prompts);
    }

    /// Whether an exit should defer to the save queue.
    ///
    /// Leaves half of the exit limit for the local save to take over from a
    /// gateway that hangs. A second Ctrl+C during the wait calls
    /// [`Self::save_locally`] last.
    #[must_use]
    pub fn defer_exit_for_close(&mut self, canonical: bool) -> bool {
        if self.flight || (!canonical && !self.has_unsaved()) {
            return false;
        }
        self.flight = true;
        true
    }

    /// Finish the deferred exit after the gateway had `grace_ms` to save.
    ///
    /// Returns the prompts the gateway has not saved, so the caller can hand
    /// them to a local saver. A second Ctrl+C during the wait calls
    /// [`Self::save_locally`] directly instead.
    #[must_use]
    pub fn finish_saving(&mut self, _grace_ms: u64) -> Vec<String> {
        self.flight = false;
        std::mem::take(&mut self.unsaved)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{SessionId, ThemeName};

    use super::*;
    use crate::state::{QueuedPrompt, TranscriptEntry};

    fn notice_state() -> AppState {
        AppState::new(
            "default",
            "openai",
            "gpt-5",
            ThemeName::Dark,
            false,
            SessionId("sess-1".to_owned()),
        )
    }

    /// Assemble a credential-shaped value at runtime so the source tree never
    /// carries a literal token.
    fn split_credential() -> (String, String) {
        (
            ["s", "k-", "abcdefghij"].concat(),
            ["1234567890", "XYZ"].concat(),
        )
    }

    #[test]
    fn report_driver_notice_redacts_credentials_reassembled_by_stripping() {
        let mut state = notice_state();
        let (head, tail) = split_credential();
        let message = format!("token {head}\u{202E}{tail} leaked");
        report_driver_notice(&mut state, "info", &message);
        let (_, notice) = state.status_banner.clone().unwrap();
        assert!(notice.contains("[REDACTED]"), "{notice}");
        assert!(!notice.contains(&format!("{head}{tail}")), "{notice}");
        assert!(!notice.contains(&head), "{notice}");
        assert!(!notice.contains(&tail), "{notice}");
        assert!(!notice.contains('\u{202E}'), "{notice}");
    }

    #[test]
    fn report_driver_error_inherits_the_post_strip_redaction() {
        let mut state = notice_state();
        let (head, tail) = split_credential();
        let error = HermesError::Validation(format!("bad {head}\u{200F}{tail} value"));
        report_driver_error(&mut state, &error);
        let (level, notice) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert!(notice.contains("[REDACTED]"), "{notice}");
        assert!(!notice.contains(&format!("{head}{tail}")), "{notice}");
        assert!(!notice.contains('\u{200F}'), "{notice}");
    }

    #[derive(Default)]
    struct NoCallScopeDriver {
        fallback_calls: std::sync::Mutex<Vec<ApprovalChoice>>,
    }

    impl TuiDriver for NoCallScopeDriver {
        fn submit_prompt(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            self.fallback_calls.lock().unwrap().push(choice);
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
    }

    #[derive(Default)]
    struct QuitRecordingDriver {
        operations: std::sync::Mutex<Vec<String>>,
    }

    impl TuiDriver for QuitRecordingDriver {
        fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.operations
                .lock()
                .unwrap()
                .push(format!("submit:{prompt}"));
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            self.operations.lock().unwrap().push("cancel".to_owned());
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            self.operations
                .lock()
                .unwrap()
                .push(format!("fallback:{choice:?}"));
            Box::pin(async { Ok(()) })
        }

        fn respond_approval_for_call(
            &self,
            call_id: &str,
            choice: ApprovalChoice,
        ) -> DriverFuture<'_, ()> {
            self.operations
                .lock()
                .unwrap()
                .push(format!("{call_id}:{choice:?}"));
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
    }

    /// A driver that refuses every steer but records what it ran: the steer
    /// text must come back as the next submitted prompt.
    struct RefusingSteerDriver {
        operations: std::sync::Mutex<Vec<String>>,
    }

    impl TuiDriver for RefusingSteerDriver {
        fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.operations
                .lock()
                .unwrap()
                .push(format!("submit:{prompt}"));
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.operations
                .lock()
                .unwrap()
                .push(format!("steer:{prompt}"));
            Box::pin(async {
                Err(hermes_core::steer_refusal_error(
                    "the turn is past its last tool call",
                ))
            })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, _choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
    }

    #[tokio::test]
    async fn a_refused_steer_is_queued_as_the_next_message_until_the_turn_ends() {
        let mut state = notice_state();
        state.is_busy = true;
        let driver = std::sync::Arc::new(RefusingSteerDriver {
            operations: std::sync::Mutex::new(Vec::new()),
        });
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        let quit = dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::Steer("also check the calendar".to_owned()),
        )
        .await;
        assert!(!quit);
        // The refused steer is held for after the active turn; no prompt is
        // blindly reissued while the turn still runs.
        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["steer:also check the calendar".to_owned()]
        );
        assert!(state.has_queued_next_prompt());
        flush_queued_next_prompts(&mut state, &dyn_driver).await;
        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["steer:also check the calendar".to_owned()]
        );
        state.apply_agent_event(AgentEvent::TurnCompleted {
            session_id: SessionId("sess-1".to_owned()),
            final_response: "done".to_owned(),
            usage: hermes_core::TokenUsage::default(),
        });
        flush_queued_next_prompts(&mut state, &dyn_driver).await;
        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec![
                "steer:also check the calendar".to_owned(),
                "submit:also check the calendar".to_owned(),
            ]
        );
        assert!(!state.has_queued_next_prompt());
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "info");
        assert!(
            message.contains("queued as the next message"),
            "expected a queued notice, got: {message}"
        );
    }

    struct GenericSteerErrorDriver {
        submitted: std::sync::Mutex<Vec<String>>,
    }

    impl TuiDriver for GenericSteerErrorDriver {
        fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.submitted.lock().unwrap().push(prompt);
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async {
                Err(HermesError::Validation(
                    "session already has queued steering instructions".to_owned(),
                ))
            })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, _choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }
    }

    #[tokio::test]
    async fn a_generic_steer_error_is_not_requeued_as_a_prompt() {
        let mut state = notice_state();
        state.is_busy = true;
        let driver = std::sync::Arc::new(GenericSteerErrorDriver {
            submitted: std::sync::Mutex::new(Vec::new()),
        });
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        let quit = dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::Steer("also check the calendar".to_owned()),
        )
        .await;
        assert!(!quit);
        assert!(!state.has_queued_next_prompt());
        assert_eq!(driver.submitted.lock().unwrap().len(), 0);
        let (level, _) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
    }

    /// A driver whose live reasoning route can be made to fail.
    struct SwitchableReasoningDriver {
        fail: std::sync::atomic::AtomicBool,
    }

    impl TuiDriver for SwitchableReasoningDriver {
        fn submit_prompt(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn steer(&self, _prompt: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, _choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }

        fn change_model(&self, payload: CanonicalModelPayload) -> DriverFuture<'_, ()> {
            let fail = self.fail.load(std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                if fail {
                    Err(HermesError::Validation(format!(
                        "the live route refused model {}",
                        payload.model
                    )))
                } else {
                    Ok(())
                }
            })
        }

        fn set_reasoning_effort(
            &self,
            effort: String,
            _global: bool,
        ) -> DriverFuture<'_, Option<String>> {
            let fail = self.fail.load(std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                if fail {
                    Err(HermesError::Validation(
                        "the live route refused the effort".to_owned(),
                    ))
                } else {
                    Ok(Some(format!("applied {effort}")))
                }
            })
        }
    }

    #[tokio::test]
    async fn the_effort_record_moves_only_when_the_driver_applies_the_update() {
        let mut state = notice_state();
        let driver = std::sync::Arc::new(SwitchableReasoningDriver {
            fail: std::sync::atomic::AtomicBool::new(true),
        });
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        // A failing live route is an error banner, and the interface never
        // records an effort the session does not run under.
        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SetReasoningEffort {
                effort: "high".to_owned(),
                global: false,
            },
        )
        .await;
        assert_eq!(state.reasoning_effort, None);
        let (level, _) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");

        // The same driver succeeding records the pick.
        driver
            .fail
            .store(false, std::sync::atomic::Ordering::SeqCst);
        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SetReasoningEffort {
                effort: "high".to_owned(),
                global: false,
            },
        )
        .await;
        assert_eq!(state.reasoning_effort, Some("high".to_owned()));

        // A driver without live reasoning support fails closed and changes
        // nothing either.
        let unsupported: std::sync::Arc<dyn TuiDriver> =
            std::sync::Arc::new(NoCallScopeDriver::default());
        dispatch_action(
            &mut state,
            &unsupported,
            UiAction::SetReasoningEffort {
                effort: "low".to_owned(),
                global: false,
            },
        )
        .await;
        assert_eq!(state.reasoning_effort, Some("high".to_owned()));
    }

    #[tokio::test]
    async fn refused_model_reasoning_does_not_leave_a_phantom_effort() {
        let mut state = notice_state();
        state.reasoning_effort = Some("low".to_owned());
        let driver = std::sync::Arc::new(SwitchableReasoningDriver {
            fail: std::sync::atomic::AtomicBool::new(true),
        });
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();
        let refused = state
            .execute_slash_command("/model refused-model --reasoning high")
            .expect("the model mutation is dispatched");
        dispatch_action(&mut state, &dyn_driver, refused).await;
        assert_eq!(state.reasoning_effort, Some("low".to_owned()));
        assert_eq!(
            state
                .status_banner
                .as_ref()
                .map(|(level, _)| level.as_str()),
            Some("error")
        );

        driver
            .fail
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let accepted = state
            .execute_slash_command("/model accepted-model --reasoning high")
            .expect("the accepted model mutation is dispatched");
        dispatch_action(&mut state, &dyn_driver, accepted).await;
        assert_eq!(state.reasoning_effort, Some("high".to_owned()));
    }

    #[tokio::test]
    async fn default_respond_approval_for_call_fails_closed() {
        let mut state = notice_state();
        let driver = std::sync::Arc::new(NoCallScopeDriver::default());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        let quit = dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::ApprovalDecision {
                call_id: "call-1".to_owned(),
                choice: ApprovalChoice::ApproveOnce,
            },
        )
        .await;
        assert!(!quit);
        assert_eq!(driver.fallback_calls.lock().unwrap().len(), 0);
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert!(
            message.contains("Call-scoped approval is not supported by the active driver."),
            "{message}"
        );

        let error = dyn_driver
            .respond_approval_for_call("call-2", ApprovalChoice::Deny)
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Validation(ref message)
                if message == "Call-scoped approval is not supported by the active driver."
        ));
    }

    #[tokio::test]
    async fn quit_denies_active_approval_before_cancel_and_flushes_pending() {
        let mut state = notice_state();
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-active".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf /tmp/a".to_owned(),
            risk: "high".to_owned(),
            reason: "destructive".to_owned(),
            optional: false,
        });
        state.apply_agent_event(AgentEvent::ApprovalRequested {
            call_id: "call-current".to_owned(),
            tool: "terminal".to_owned(),
            command_preview: "rm -rf /tmp/b".to_owned(),
            risk: "high".to_owned(),
            reason: "destructive".to_owned(),
            optional: false,
        });

        let driver = std::sync::Arc::new(QuitRecordingDriver::default());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();
        let quit = dispatch_action(&mut state, &dyn_driver, UiAction::Quit).await;
        assert!(quit);
        assert_eq!(state.modal, ModalKind::None);
        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec![
                "call-current:Deny".to_owned(),
                "call-active:Deny".to_owned(),
                "cancel".to_owned(),
            ]
        );
    }

    #[tokio::test]
    async fn a_cancellation_notice_is_never_submitted_as_the_next_prompt() {
        let mut state = notice_state();
        state.composer = "keep this draft".to_owned();
        let driver = std::sync::Arc::new(QuitRecordingDriver::default());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        let quit = dispatch_action(&mut state, &dyn_driver, UiAction::CancelTurn).await;
        assert!(!quit);
        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["cancel".to_owned()]
        );
        assert_eq!(state.composer, "keep this draft");
        assert_eq!(state.input_history, Vec::<String>::new());
        assert!(
            !state
                .transcript
                .iter()
                .any(|entry| matches!(entry, TranscriptEntry::User { .. }))
        );
    }

    #[test]
    fn event_stream_closure_clears_busy_and_sets_error_banner() {
        let mut state = notice_state();
        state.is_busy = true;
        handle_event_stream_closed(&mut state);
        assert!(!state.is_busy);
        let (level, message) = state.status_banner.clone().unwrap();
        assert_eq!(level, "error");
        assert!(message.contains("event stream"), "{message}");
    }

    #[test]
    fn prompt_history_screening_follows_the_gateway_location() {
        assert!(should_screen_prompt_history_locally(true, None));
        assert!(should_screen_prompt_history_locally(false, None));
        assert!(should_screen_prompt_history_locally(false, Some("")));
        assert!(should_screen_prompt_history_locally(false, Some("  ")));
        assert!(should_screen_prompt_history_locally(
            true,
            Some("wss://elsewhere")
        ));
        assert!(!should_screen_prompt_history_locally(
            false,
            Some("wss://elsewhere")
        ));
    }

    #[test]
    fn credential_safe_history_keeps_credentials_in_memory_only() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join(".hermes_history");
        let mut history = CredentialSafePromptHistory::file(&path);
        history.append("ordinary prompt");
        history.append("password: hunter2");
        history.append("another ordinary prompt");

        // Recall (Up/Down) sees every prompt, including the hidden one.
        assert_eq!(
            history.recall(),
            &[
                "ordinary prompt".to_owned(),
                "password: hunter2".to_owned(),
                "another ordinary prompt".to_owned(),
            ]
        );
        // Auto-suggest keeps the hidden prompt's slot as an empty string.
        assert_eq!(
            history.get_strings(),
            &[
                "ordinary prompt".to_owned(),
                String::new(),
                "another ordinary prompt".to_owned(),
            ]
        );
        // The hidden prompt never reaches the file.
        let written = std::fs::read_to_string(&path).unwrap();
        assert!(written.contains("+ordinary prompt"));
        assert!(!written.contains("hunter2"), "{written}");

        // A reload keeps the ordinary prompts and drops the hidden one.
        let mut reloaded = CredentialSafePromptHistory::file(&path);
        reloaded.load().unwrap();
        assert_eq!(
            reloaded.recall(),
            &[
                "ordinary prompt".to_owned(),
                "another ordinary prompt".to_owned()
            ]
        );
    }

    #[test]
    fn credential_safe_history_does_not_collapse_identical_prompts() {
        let mut history = CredentialSafePromptHistory::in_memory();
        history.append("same prompt");
        history.append("password: hunter2");
        history.append("same prompt");
        assert_eq!(
            history.get_strings(),
            &[
                "same prompt".to_owned(),
                String::new(),
                "same prompt".to_owned()
            ]
        );
    }

    #[test]
    fn prompt_history_save_queue_defers_and_falls_back() {
        let mut queue = PromptHistorySaveQueue::new();
        assert!(!queue.has_unsaved());
        assert!(!queue.defer_exit_for_close(false));

        queue.push("ordinary prompt".to_owned());
        queue.push("password: hunter2".to_owned());
        assert!(queue.has_unsaved());
        assert!(queue.defer_exit_for_close(true));
        assert!(
            !queue.defer_exit_for_close(true),
            "a second Ctrl+C is not a second flight"
        );

        let mut saved = Vec::new();
        queue.save_locally(|prompts| saved.extend_from_slice(prompts));
        assert_eq!(saved, ["ordinary prompt", "password: hunter2"]);
        assert!(!queue.has_unsaved());

        let mut queue = PromptHistorySaveQueue::new();
        queue.push("ordinary prompt".to_owned());
        assert!(queue.defer_exit_for_close(true));
        let left = queue.finish_saving(HISTORY_GRACE_MS);
        assert_eq!(left, ["ordinary prompt"]);
        assert!(!queue.has_unsaved());
    }

    struct ImageDriver {
        operations: std::sync::Mutex<Vec<String>>,
        refuse_steer: bool,
        fail_image_calls: bool,
    }

    impl ImageDriver {
        fn new(refuse_steer: bool) -> Self {
            Self {
                operations: std::sync::Mutex::new(Vec::new()),
                refuse_steer,
                fail_image_calls: false,
            }
        }

        fn failing_images(mut self) -> Self {
            self.fail_image_calls = true;
            self
        }

        fn record(&self, operation: String) {
            if let Ok(mut operations) = self.operations.lock() {
                operations.push(operation);
            }
        }
    }

    fn image_operation(prefix: &str, prompt: &str, images: &[String]) -> String {
        format!("{prefix}:{prompt}|{}", images.join(","))
    }

    impl TuiDriver for ImageDriver {
        fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.record(format!("submit:{prompt}"));
            Box::pin(async { Ok(()) })
        }

        fn submit_prompt_with_images(
            &self,
            prompt: String,
            images: Vec<String>,
        ) -> DriverFuture<'_, ()> {
            self.record(image_operation("submit-images", &prompt, &images));
            let fail = self.fail_image_calls;
            Box::pin(async move {
                if fail {
                    Err(HermesError::Validation(
                        "image transport unavailable".to_owned(),
                    ))
                } else {
                    Ok(())
                }
            })
        }

        fn steer(&self, prompt: String) -> DriverFuture<'_, ()> {
            self.record(format!("steer:{prompt}"));
            let refuse = self.refuse_steer;
            Box::pin(async move {
                if refuse {
                    Err(hermes_core::steer_refusal_error("turn finished"))
                } else {
                    Ok(())
                }
            })
        }

        fn steer_with_images(&self, prompt: String, images: Vec<String>) -> DriverFuture<'_, ()> {
            self.record(image_operation("steer-images", &prompt, &images));
            let refuse = self.refuse_steer;
            let fail = self.fail_image_calls;
            Box::pin(async move {
                if refuse {
                    Err(hermes_core::steer_refusal_error("turn finished"))
                } else if fail {
                    Err(HermesError::Validation(
                        "image transport unavailable".to_owned(),
                    ))
                } else {
                    Ok(())
                }
            })
        }

        fn cancel(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn new_session(&self) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn switch_session(&self, _session_id: String) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn respond_approval(&self, _choice: ApprovalChoice) -> DriverFuture<'_, ()> {
            Box::pin(async { Ok(()) })
        }

        fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
            let (_tx, rx) = mpsc::channel(1);
            Box::pin(async move { Ok(rx) })
        }

        fn session_reasoning_effort(&self, _session_id: &SessionId) -> Option<String> {
            Some("medium".to_owned())
        }
    }

    #[test]
    fn a_same_session_switch_refreshes_reasoning_effort() {
        let mut state = notice_state();
        state.reasoning_effort = Some("low".to_owned());
        let (event_tx, mut events) = mpsc::channel(1);
        event_tx
            .try_send(AgentEvent::SessionSwitched {
                session_id: state.session_id.clone(),
                title: "Same session".to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
            .unwrap();
        let driver = std::sync::Arc::new(ImageDriver::new(false));
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        let (drained, session_switched) =
            drain_events_bounded_with_switch(&mut state, &mut events, MAX_EVENTS_PER_FRAME);
        assert_eq!(drained, 1);
        assert!(session_switched);
        sync_switched_reasoning(&mut state, &dyn_driver, session_switched);
        assert_eq!(state.reasoning_effort.as_deref(), Some("medium"));
    }

    #[tokio::test]
    async fn queued_and_direct_prompt_images_reach_the_driver() {
        let mut state = notice_state();
        state.queue_prompt(QueuedPrompt {
            text: "next".to_owned(),
            images: vec!["queue-image".to_owned()],
            literal: true,
        });
        let driver = std::sync::Arc::new(ImageDriver::new(false));
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();
        assert!(flush_queued_next_prompts(&mut state, &dyn_driver).await);

        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SubmitPromptWithImages(QueuedPrompt {
                text: "direct".to_owned(),
                images: vec!["direct-image".to_owned()],
                literal: false,
            }),
        )
        .await;

        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec![
                "submit-images:next|queue-image".to_owned(),
                "submit-images:direct|direct-image".to_owned(),
            ]
        );
    }

    #[tokio::test]
    async fn a_refused_image_steer_keeps_its_image_for_the_next_turn() {
        let mut state = notice_state();
        state.is_busy = true;
        let driver = std::sync::Arc::new(ImageDriver::new(true));
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SteerWithImages(QueuedPrompt {
                text: "redirect".to_owned(),
                images: vec!["steer-image".to_owned()],
                literal: true,
            }),
        )
        .await;

        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["steer-images:redirect|steer-image".to_owned()]
        );
        let Some(queued) = state.take_next_prompt_entry() else {
            panic!("a refused steer must queue its text and image");
        };
        assert_eq!(queued.text, "redirect");
        assert_eq!(queued.images, vec!["steer-image"]);
        assert!(queued.literal);
    }

    #[tokio::test]
    async fn a_failed_image_submit_returns_its_images_to_the_composer() {
        let mut state = notice_state();
        let driver = std::sync::Arc::new(ImageDriver::new(false).failing_images());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SubmitPromptWithImages(QueuedPrompt {
                text: "inspect".to_owned(),
                images: vec!["submit-image".to_owned()],
                literal: false,
            }),
        )
        .await;

        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["submit-images:inspect|submit-image".to_owned()]
        );
        assert!(!state.is_busy, "a failed submit must release the composer");
        assert_eq!(
            state.attached_images,
            vec!["submit-image"],
            "a failed submit must not drop its attachments"
        );
    }

    #[tokio::test]
    async fn a_failed_image_steer_returns_its_images_to_the_composer() {
        let mut state = notice_state();
        state.is_busy = true;
        let driver = std::sync::Arc::new(ImageDriver::new(false).failing_images());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        dispatch_action(
            &mut state,
            &dyn_driver,
            UiAction::SteerWithImages(QueuedPrompt {
                text: "redirect".to_owned(),
                images: vec!["steer-image".to_owned()],
                literal: true,
            }),
        )
        .await;

        assert_eq!(
            *driver.operations.lock().unwrap(),
            vec!["steer-images:redirect|steer-image".to_owned()]
        );
        // A non-refusal failure neither reissues the text nor drops the
        // attachments: the images return to the composer.
        assert!(state.take_next_prompt_entry().is_none());
        assert_eq!(state.attached_images, vec!["steer-image"]);
    }

    #[tokio::test]
    async fn a_failed_queued_image_submit_returns_its_images_to_the_composer() {
        let mut state = notice_state();
        state.queue_prompt(QueuedPrompt {
            text: "queued".to_owned(),
            images: vec!["queue-image".to_owned()],
            literal: true,
        });
        let driver = std::sync::Arc::new(ImageDriver::new(false).failing_images());
        let dyn_driver: std::sync::Arc<dyn TuiDriver> = driver.clone();

        assert!(flush_queued_next_prompts(&mut state, &dyn_driver).await);

        assert!(!state.is_busy);
        assert!(state.take_next_prompt_entry().is_none());
        assert_eq!(
            state.attached_images,
            vec!["queue-image"],
            "a failed queued submit must not drop its attachments"
        );
    }
}
