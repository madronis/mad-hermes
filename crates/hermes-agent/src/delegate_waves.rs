//! Rolling-window fan-out scheduling with durable, explicitly indexed outcomes.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use hermes_core::{
    DelegationFanoutLimits, HermesConfig, HermesError, HermesResult, MAX_FANOUT_LANE_WIDTH,
    MAX_FANOUT_TASKS,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::Instant;

/// Maximum UTF-8 bytes in a task key, group, or cache-cohort identifier.
pub const MAX_FANOUT_IDENTIFIER_BYTES: usize = 128;
/// Maximum UTF-8 bytes in one task goal.
pub const MAX_FANOUT_GOAL_BYTES: usize = 64 * 1024;
/// Maximum characters retained from a terminal summary or error.
pub const MAX_FANOUT_TEXT_CHARS: usize = 4_000;
/// How long a timed-out worker may keep its slot after cooperative cancel
/// before the scheduler abandons it, matching the upstream
/// `agent/subagents/waves.py` `_ABANDONED_SLOT_HOLD_S` of 120 seconds.
pub const ABANDONED_SLOT_HOLD: Duration = Duration::from_secs(120);

/// One unvalidated task in a fan-out manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FanoutTaskSpec {
    /// Goal passed to the worker.
    pub goal: String,
    /// Optional caller key, unique within the call.
    pub key: Option<String>,
    /// Optional fail-fast delivery group. Ungrouped tasks are independent.
    pub group: Option<String>,
    /// Optional prompt-cache cohort shared with lower-indexed siblings.
    pub cache_cohort: Option<String>,
    /// Optional inactivity limit, started only when the worker is admitted.
    pub stall_timeout: Option<Duration>,
}

impl FanoutTaskSpec {
    /// Construct a task with no key, group, cohort, or timeout.
    #[must_use]
    pub fn new(goal: impl Into<String>) -> Self {
        Self {
            goal: goal.into(),
            ..Self::default()
        }
    }
}

/// A complete fan-out request before validation.
#[derive(Debug, Clone, Default)]
pub struct FanoutManifest {
    /// Optional stable call identity used by durable outcome records.
    pub call_id: Option<String>,
    /// Tasks in their permanent zero-based index order.
    pub tasks: Vec<FanoutTaskSpec>,
    /// Whether a failed task cancels its delivery group's remaining work.
    pub fail_fast: bool,
    /// Optional bound on a cache leader's first-response wait.
    pub cache_open_timeout: Option<Duration>,
}

/// Validated identity and scheduling policy of one task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanoutTaskIdentity {
    /// Permanent index from the input manifest.
    pub task_index: usize,
    /// Call-local identifier accepted by stop-by-id.
    pub child_id: String,
    /// Optional caller key.
    pub key: Option<String>,
    /// Effective fail-fast group. Ungrouped tasks each have a unique group.
    pub group: String,
    /// Original task goal.
    pub goal: String,
    /// Optional cache cohort.
    pub cache_cohort: Option<String>,
    /// Optional timeout measured from worker admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stall_timeout: Option<Duration>,
}

impl FanoutTaskIdentity {
    /// Create a recovery identity without scheduling it.
    #[must_use]
    pub fn recovered(task_index: usize, key: Option<String>, group: String, goal: String) -> Self {
        Self {
            task_index,
            child_id: format!("task-{task_index}"),
            key,
            group,
            goal,
            cache_cohort: None,
            stall_timeout: None,
        }
    }
}

/// A validated fan-out, immutable for the duration of its call.
#[derive(Debug, Clone)]
pub struct ValidatedFanout {
    call_id: String,
    tasks: Vec<FanoutTaskIdentity>,
    fail_fast: bool,
    cache_open_timeout: Option<Duration>,
}

impl ValidatedFanout {
    /// Stable call identity.
    #[must_use]
    pub fn call_id(&self) -> &str {
        &self.call_id
    }

    /// Validated tasks in permanent index order.
    #[must_use]
    pub fn tasks(&self) -> &[FanoutTaskIdentity] {
        &self.tasks
    }

    /// Whether fail-fast groups are active.
    #[must_use]
    pub fn fail_fast(&self) -> bool {
        self.fail_fast
    }
}

impl FanoutManifest {
    /// Validate the complete manifest before any worker can be constructed.
    pub fn validate(self, limits: DelegationFanoutLimits) -> HermesResult<ValidatedFanout> {
        validate_limits(limits)?;
        if self.tasks.is_empty() || self.tasks.len() > limits.max_tasks {
            return Err(HermesError::Validation(format!(
                "fan-out requires 1..={} tasks (got {})",
                limits.max_tasks,
                self.tasks.len()
            )));
        }
        if self
            .cache_open_timeout
            .is_some_and(|timeout| timeout.is_zero())
        {
            return Err(HermesError::Validation(
                "fan-out cache timeout must be positive".to_owned(),
            ));
        }
        let call_id = match self.call_id {
            Some(value) => normalize_identifier("call id", &value)?,
            None => uuid::Uuid::new_v4().to_string(),
        };
        let mut keys = BTreeSet::new();
        let mut tasks = Vec::with_capacity(self.tasks.len());
        for (task_index, task) in self.tasks.iter().enumerate() {
            tasks.push(validate_task(task, task_index, &mut keys)?);
        }
        Ok(ValidatedFanout {
            call_id,
            tasks,
            fail_fast: self.fail_fast,
            cache_open_timeout: self.cache_open_timeout,
        })
    }
}

fn validate_limits(limits: DelegationFanoutLimits) -> HermesResult<()> {
    if limits.lane_width == 0
        || limits.lane_width > MAX_FANOUT_LANE_WIDTH
        || limits.max_tasks < limits.lane_width
        || limits.max_tasks > MAX_FANOUT_TASKS
    {
        return Err(HermesError::Validation(
            "fan-out limits require a positive lane no wider than the bounded task cap".to_owned(),
        ));
    }
    Ok(())
}

fn validate_task(
    task: &FanoutTaskSpec,
    task_index: usize,
    keys: &mut BTreeSet<String>,
) -> HermesResult<FanoutTaskIdentity> {
    let goal = task.goal.trim().to_owned();
    if goal.is_empty() || goal.len() > MAX_FANOUT_GOAL_BYTES {
        return Err(HermesError::Validation(format!(
            "fan-out task {task_index} goal must contain 1..={MAX_FANOUT_GOAL_BYTES} bytes"
        )));
    }
    if task.stall_timeout.is_some_and(|timeout| timeout.is_zero()) {
        return Err(HermesError::Validation(format!(
            "fan-out task {task_index} timeout must be positive"
        )));
    }
    let key = task
        .key
        .as_deref()
        .map(|value| normalize_identifier("task key", value))
        .transpose()?;
    if let Some(value) = key.as_ref()
        && !keys.insert(value.clone())
    {
        return Err(HermesError::Validation(format!(
            "fan-out task key '{value}' is duplicated"
        )));
    }
    let group = task
        .group
        .as_deref()
        .map(|value| normalize_identifier("task group", value))
        .transpose()?
        .unwrap_or_else(|| format!("task-{task_index}"));
    let cache_cohort = task
        .cache_cohort
        .as_deref()
        .map(|value| normalize_identifier("cache cohort", value))
        .transpose()?;
    Ok(FanoutTaskIdentity {
        task_index,
        child_id: format!("task-{task_index}"),
        key,
        group,
        goal,
        cache_cohort,
        stall_timeout: task.stall_timeout,
    })
}

fn normalize_identifier(kind: &str, value: &str) -> HermesResult<String> {
    let value = value.trim();
    if value.is_empty()
        || value.len() > MAX_FANOUT_IDENTIFIER_BYTES
        || value.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(format!(
            "fan-out {kind} must contain 1..={MAX_FANOUT_IDENTIFIER_BYTES} non-control bytes"
        )));
    }
    Ok(value.to_owned())
}

/// Terminal lifecycle state shown by rosters and durable outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FanoutTaskStatus {
    /// Accepted but not admitted to a worker.
    Queued,
    /// Admitted and still executing.
    Running,
    /// Finished successfully.
    Completed,
    /// Finished with a task or startup failure.
    Failed,
    /// Reported timed out; its worker may still occupy a slot.
    TimedOut,
    /// Cancelled before start or cooperatively while running.
    Cancelled,
    /// Refused by its backend or admission policy.
    Refused,
    /// No trustworthy terminal entry could be recovered.
    Unknown,
}

impl FanoutTaskStatus {
    fn triggers_fail_fast(self) -> bool {
        matches!(self, Self::Failed | Self::TimedOut | Self::Refused)
    }
}

/// Successful or unsuccessful value returned by one worker future.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FanoutTerminal {
    /// Worker completed with a bounded summary.
    Completed(String),
    /// Worker failed with a bounded error.
    Failed(String),
    /// Backend or admission refused the task.
    Refused(String),
    /// Worker stopped cooperatively.
    Cancelled(String),
}

/// Worker return value and its cumulative spend snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanoutWorkerOutcome {
    /// Terminal task result.
    pub terminal: FanoutTerminal,
    /// Cumulative whole-micro-dollar spend by this worker.
    pub spend_micros: u64,
    /// Whether an automatic resume, rather than fail-fast, owns the next report.
    pub waiting_on_resume: bool,
}

impl FanoutWorkerOutcome {
    /// Construct a terminal result without an automatic-resume marker.
    #[must_use]
    pub fn new(terminal: FanoutTerminal, spend_micros: u64) -> Self {
        Self {
            terminal,
            spend_micros,
            waiting_on_resume: false,
        }
    }
}

/// Exactly one accepted task's durable result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanoutTaskOutcome {
    /// Permanent manifest index; never inferred from result position.
    pub task_index: usize,
    /// Call-local child identifier.
    pub child_id: String,
    /// Optional manifest key retained even for synthetic outcomes.
    pub key: Option<String>,
    /// Effective fail-fast group.
    pub group: String,
    /// Terminal state.
    pub status: FanoutTaskStatus,
    /// Bounded success summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Bounded failure, cancellation, or never-started reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Final cumulative whole-micro-dollar spend charged for this task.
    pub spend_micros: u64,
    /// Whether no worker was ever admitted.
    pub not_started: bool,
    /// Task index that requested fail-fast cancellation, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_requested_by: Option<usize>,
    /// Whether fail-fast must defer to an automatic-resume report.
    #[serde(default)]
    pub waiting_on_resume: bool,
}

impl FanoutTaskOutcome {
    /// Build an outcome without losing its explicit manifest identity.
    #[must_use]
    pub fn from_terminal(
        identity: &FanoutTaskIdentity,
        terminal: FanoutTerminal,
        spend_micros: u64,
        waiting_on_resume: bool,
    ) -> Self {
        let (status, summary, error) = split_terminal(terminal);
        Self {
            task_index: identity.task_index,
            child_id: identity.child_id.clone(),
            key: identity.key.clone(),
            group: identity.group.clone(),
            status,
            summary,
            error,
            spend_micros,
            not_started: false,
            cancel_requested_by: None,
            waiting_on_resume,
        }
    }

    /// Build a terminal entry for a task that never left the queue.
    #[must_use]
    pub fn never_started(
        identity: &FanoutTaskIdentity,
        status: FanoutTaskStatus,
        reason: &str,
    ) -> Self {
        Self {
            task_index: identity.task_index,
            child_id: identity.child_id.clone(),
            key: identity.key.clone(),
            group: identity.group.clone(),
            status,
            summary: None,
            error: Some(bounded_text(reason)),
            spend_micros: 0,
            not_started: true,
            cancel_requested_by: None,
            waiting_on_resume: false,
        }
    }
}

fn split_terminal(terminal: FanoutTerminal) -> (FanoutTaskStatus, Option<String>, Option<String>) {
    match terminal {
        FanoutTerminal::Completed(summary) => (
            FanoutTaskStatus::Completed,
            Some(bounded_text(&summary)),
            None,
        ),
        FanoutTerminal::Failed(error) => {
            (FanoutTaskStatus::Failed, None, Some(bounded_text(&error)))
        }
        FanoutTerminal::Refused(reason) => {
            (FanoutTaskStatus::Refused, None, Some(bounded_text(&reason)))
        }
        FanoutTerminal::Cancelled(reason) => (
            FanoutTaskStatus::Cancelled,
            None,
            Some(bounded_text(&reason)),
        ),
    }
}

fn bounded_text(text: &str) -> String {
    text.chars().take(MAX_FANOUT_TEXT_CHARS).collect()
}

/// A consistent fail-fast trigger for one delivery group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailFastTrigger {
    /// Zero-based triggering task index.
    pub trigger_task_index: usize,
    /// Optional triggering task key.
    pub trigger_key: Option<String>,
    /// Status that triggered cancellation.
    pub trigger_status: FanoutTaskStatus,
    /// Bounded triggering goal.
    pub trigger_goal: String,
}

/// Public lifecycle snapshot of one task.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FanoutRosterEntry {
    /// Permanent manifest index.
    pub task_index: usize,
    /// Call-local stop identifier.
    pub child_id: String,
    /// Optional manifest key.
    pub key: Option<String>,
    /// Current lifecycle state.
    pub status: FanoutTaskStatus,
    /// Monotonic time from call start to admission, absent while queued.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<Duration>,
    /// Monotonic time from call start to terminal report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<Duration>,
    /// Whether no worker was admitted.
    pub not_started: bool,
    /// Exact terminal refusal or stop reason, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Fail-fast task that requested cancellation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancel_requested_by: Option<usize>,
}

impl FanoutRosterEntry {
    fn queued(identity: &FanoutTaskIdentity) -> Self {
        Self {
            task_index: identity.task_index,
            child_id: identity.child_id.clone(),
            key: identity.key.clone(),
            status: FanoutTaskStatus::Queued,
            started_at: None,
            finished_at: None,
            not_started: false,
            reason: None,
            cancel_requested_by: None,
        }
    }
}

/// Complete call outcome, returned only after every accepted task settled and
/// every occupied worker slot observed its worker's real exit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FanoutCallOutcome {
    /// Stable call identity.
    pub call_id: String,
    /// Validated task identities for reload and recovery.
    pub task_identities: Vec<FanoutTaskIdentity>,
    /// Exactly one terminal result per accepted task, in manifest order.
    pub results: Vec<FanoutTaskOutcome>,
    /// Exact sum of all task spend, including late spend charged at slot release.
    pub total_spend_micros: u64,
    /// First fail-fast trigger, when one occurred.
    pub fail_fast: Option<FailFastTrigger>,
    complete: bool,
}

impl FanoutCallOutcome {
    /// Return results only when this is a complete durable call outcome.
    #[must_use]
    pub fn durable_results(&self) -> Option<&[FanoutTaskOutcome]> {
        self.complete.then_some(self.results.as_slice())
    }
}

/// Inputs needed by one admitted worker.
pub struct FanoutWorkerContext {
    /// Validated task identity.
    pub task: FanoutTaskIdentity,
    /// Cooperative cancellation receiver.
    pub cancel: watch::Receiver<bool>,
    spend_micros: Arc<AtomicU64>,
    events: mpsc::UnboundedSender<SchedulerEvent>,
}

impl FanoutWorkerContext {
    /// Record a new cumulative spend snapshot, never a delta.
    pub fn charge_spend(&self, cumulative_micros: u64) {
        self.spend_micros
            .fetch_max(cumulative_micros, Ordering::AcqRel);
    }

    /// Open this task's cache cohort after its first response evidence.
    pub fn mark_cache_ready(&self) {
        let _ = self
            .events
            .send(SchedulerEvent::CacheReady(self.task.task_index));
    }

    /// Whether cancellation was requested for this worker.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self.cancel.borrow()
    }
}

/// Result of stopping one call-local child identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanoutStop {
    /// Queued work was settled as cancelled and will never start.
    CancelledBeforeStart,
    /// A running or timed-out worker received cooperative cancellation.
    StopRequested,
    /// The task already has a terminal result.
    AlreadySettled,
    /// No task with this identifier belongs to the call.
    NotFound,
}

/// Control plane for a running fan-out call.
#[derive(Debug, Clone)]
pub struct FanoutControl {
    commands: mpsc::UnboundedSender<SchedulerCommand>,
}

impl FanoutControl {
    /// Stop a queued or running task by its roster `child_id`.
    pub async fn stop_by_id(&self, child_id: &str, reason: &str) -> HermesResult<FanoutStop> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(SchedulerCommand::Stop {
                child_id: child_id.to_owned(),
                reason: reason.to_owned(),
                reply,
            })
            .map_err(|_| scheduler_unavailable())?;
        response.await.map_err(|_| scheduler_unavailable())
    }

    /// Cancel every unfinished task and return how many changed state.
    pub async fn cancel_all(&self, reason: &str) -> HermesResult<usize> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(SchedulerCommand::CancelAll {
                reason: reason.to_owned(),
                reply,
            })
            .map_err(|_| scheduler_unavailable())?;
        response.await.map_err(|_| scheduler_unavailable())
    }

    /// Read one scheduler-consistent roster snapshot.
    pub async fn roster(&self) -> HermesResult<Vec<FanoutRosterEntry>> {
        let (reply, response) = oneshot::channel();
        self.commands
            .send(SchedulerCommand::Roster { reply })
            .map_err(|_| scheduler_unavailable())?;
        response.await.map_err(|_| scheduler_unavailable())
    }
}

fn scheduler_unavailable() -> HermesError {
    HermesError::Cancelled("fan-out scheduler stopped before answering control".to_owned())
}

/// A spawned call and its control plane.
#[derive(Debug)]
pub struct FanoutCall {
    control: FanoutControl,
    completion: JoinHandle<HermesResult<FanoutCallOutcome>>,
}

impl FanoutCall {
    /// Cloneable stop and roster controls.
    #[must_use]
    pub fn control(&self) -> FanoutControl {
        self.control.clone()
    }

    /// Wait for the complete durable outcome, never a partial prefix.
    pub async fn join(self) -> HermesResult<FanoutCallOutcome> {
        self.completion.await.map_err(|error| {
            HermesError::Tool(format!(
                "fan-out scheduler failed before completion: {error}"
            ))
        })?
    }
}

/// Validate and spawn a fan-out using already frozen limits.
pub fn spawn_fanout<F, Fut>(
    manifest: FanoutManifest,
    limits: DelegationFanoutLimits,
    factory: F,
) -> HermesResult<FanoutCall>
where
    F: Fn(FanoutWorkerContext) -> HermesResult<Fut> + Send + Sync + 'static,
    Fut: Future<Output = FanoutWorkerOutcome> + Send + 'static,
{
    let manifest = manifest.validate(limits)?;
    let runtime = tokio::runtime::Handle::try_current()
        .map_err(|_| HermesError::Tool("fan-out requires a Tokio runtime".to_owned()))?;
    let (commands, command_rx) = mpsc::unbounded_channel();
    let scheduler = Scheduler::new(manifest, limits, Arc::new(factory), command_rx);
    Ok(FanoutCall {
        control: FanoutControl { commands },
        completion: runtime.spawn(scheduler.run()),
    })
}

/// Read configuration once, refuse unreadable limits, and spawn the fan-out.
pub fn spawn_fanout_with_config<F, Fut, R>(
    manifest: FanoutManifest,
    read: R,
    factory: F,
) -> HermesResult<FanoutCall>
where
    F: Fn(FanoutWorkerContext) -> HermesResult<Fut> + Send + Sync + 'static,
    Fut: Future<Output = FanoutWorkerOutcome> + Send + 'static,
    R: FnOnce() -> HermesResult<HermesConfig>,
{
    spawn_fanout(manifest, hermes_core::read_fanout_limits(read)?, factory)
}

/// Spawn a fan-out with a test-overridable abandoned-slot hold.
#[cfg(test)]
fn spawn_fanout_with_abandon_hold<F, Fut>(
    manifest: FanoutManifest,
    limits: DelegationFanoutLimits,
    abandon_hold: Duration,
    factory: F,
) -> HermesResult<FanoutCall>
where
    F: Fn(FanoutWorkerContext) -> HermesResult<Fut> + Send + Sync + 'static,
    Fut: Future<Output = FanoutWorkerOutcome> + Send + 'static,
{
    let manifest = manifest.validate(limits)?;
    let runtime = tokio::runtime::Handle::try_current()
        .map_err(|_| HermesError::Tool("fan-out requires a Tokio runtime".to_owned()))?;
    let (commands, command_rx) = mpsc::unbounded_channel();
    let scheduler = Scheduler::new(manifest, limits, Arc::new(factory), command_rx)
        .with_abandon_hold(abandon_hold);
    Ok(FanoutCall {
        control: FanoutControl { commands },
        completion: runtime.spawn(scheduler.run()),
    })
}

#[derive(Debug)]
enum SchedulerCommand {
    Stop {
        child_id: String,
        reason: String,
        reply: oneshot::Sender<FanoutStop>,
    },
    CancelAll {
        reason: String,
        reply: oneshot::Sender<usize>,
    },
    Roster {
        reply: oneshot::Sender<Vec<FanoutRosterEntry>>,
    },
}

#[derive(Debug)]
enum SchedulerEvent {
    Timeout(usize),
    Abandon(usize),
    CacheDeadline(usize),
    CacheReady(usize),
}

#[derive(Debug)]
struct RunningWorker {
    cancel: watch::Sender<bool>,
    spend_micros: Arc<AtomicU64>,
    watchdogs: Vec<JoinHandle<()>>,
    handle: tokio::task::AbortHandle,
    cancel_requested_by: Option<usize>,
    timed_out: bool,
}

#[derive(Debug)]
struct Scheduler<F> {
    manifest: ValidatedFanout,
    limits: DelegationFanoutLimits,
    factory: Arc<F>,
    commands: mpsc::UnboundedReceiver<SchedulerCommand>,
    events: mpsc::UnboundedSender<SchedulerEvent>,
    event_rx: mpsc::UnboundedReceiver<SchedulerEvent>,
    pending: VecDeque<usize>,
    running: BTreeMap<usize, RunningWorker>,
    /// Timed-out workers whose slot stays occupied after their abandon hold
    /// expired; their outcomes are settled, so completion ignores them.
    held: BTreeSet<usize>,
    worker_indexes: BTreeMap<tokio::task::Id, usize>,
    workers: JoinSet<(usize, Arc<AtomicU64>, FanoutWorkerOutcome)>,
    outcomes: BTreeMap<usize, FanoutTaskOutcome>,
    roster: BTreeMap<usize, FanoutRosterEntry>,
    charged: BTreeMap<usize, u64>,
    total_spend_micros: u64,
    cache_open: BTreeSet<String>,
    triggers: BTreeMap<String, FailFastTrigger>,
    first_trigger: Option<FailFastTrigger>,
    call_started: Instant,
    abandon_hold: Duration,
}

impl<F> Scheduler<F> {
    fn new(
        manifest: ValidatedFanout,
        limits: DelegationFanoutLimits,
        factory: Arc<F>,
        commands: mpsc::UnboundedReceiver<SchedulerCommand>,
    ) -> Self {
        let (events, event_rx) = mpsc::unbounded_channel();
        let pending = manifest.tasks.iter().map(|task| task.task_index).collect();
        let roster = manifest
            .tasks
            .iter()
            .map(|task| (task.task_index, FanoutRosterEntry::queued(task)))
            .collect();
        Self {
            manifest,
            limits,
            factory,
            commands,
            events,
            event_rx,
            pending,
            running: BTreeMap::new(),
            held: BTreeSet::new(),
            worker_indexes: BTreeMap::new(),
            workers: JoinSet::new(),
            outcomes: BTreeMap::new(),
            roster,
            charged: BTreeMap::new(),
            total_spend_micros: 0,
            cache_open: BTreeSet::new(),
            triggers: BTreeMap::new(),
            first_trigger: None,
            call_started: Instant::now(),
            abandon_hold: ABANDONED_SLOT_HOLD,
        }
    }
}

#[cfg(test)]
impl<F, Fut> Scheduler<F>
where
    F: Fn(FanoutWorkerContext) -> HermesResult<Fut> + Send + Sync + 'static,
    Fut: Future<Output = FanoutWorkerOutcome> + Send + 'static,
{
    /// Override the abandoned-slot hold so tests stay deterministic.
    fn with_abandon_hold(mut self, abandon_hold: Duration) -> Self {
        self.abandon_hold = abandon_hold;
        self
    }
}

impl<F, Fut> Scheduler<F>
where
    F: Fn(FanoutWorkerContext) -> HermesResult<Fut> + Send + Sync + 'static,
    Fut: Future<Output = FanoutWorkerOutcome> + Send + 'static,
{
    async fn run(mut self) -> HermesResult<FanoutCallOutcome> {
        let mut commands_closed = false;
        loop {
            self.admit_ready();
            if self.is_complete() {
                return Ok(self.complete_outcome());
            }
            tokio::select! {
                maybe_command = self.commands.recv(), if !commands_closed => {
                    if let Some(command) = maybe_command {
                        self.handle_command(command);
                    } else {
                        commands_closed = true;
                        self.cancel_everything("fan-out control closed");
                    }
                }
                event = self.event_rx.recv() => {
                    let Some(event) = event else { continue };
                    self.handle_event(&event);
                }
                joined = self.workers.join_next(), if !self.workers.is_empty() => {
                    if let Some(joined) = joined {
                        self.handle_worker_exit(joined);
                    }
                }
            }
        }
    }

    fn is_complete(&self) -> bool {
        self.pending.is_empty()
            && self.running.is_empty()
            && self.outcomes.len() == self.manifest.tasks.len()
    }

    fn complete_outcome(self) -> FanoutCallOutcome {
        FanoutCallOutcome {
            call_id: self.manifest.call_id,
            task_identities: self.manifest.tasks,
            results: self.outcomes.into_values().collect(),
            total_spend_micros: self.total_spend_micros,
            fail_fast: self.first_trigger,
            complete: true,
        }
    }

    fn admit_ready(&mut self) {
        loop {
            if self.spend_ceiling_reached() {
                self.refuse_queued_for_spend();
                return;
            }
            if self.running.len() + self.held.len() >= self.limits.lane_width {
                self.fail_closed_for_held_slots();
                return;
            }
            let position = self
                .pending
                .iter()
                .position(|index| self.cache_ready(*index));
            let Some(position) = position else { return };
            let Some(index) = self.pending.remove(position) else {
                return;
            };
            self.start_worker(index);
        }
    }

    /// Settle every queued task when every slot is held by an abandoned
    /// timed-out worker, so the call can still finish instead of hanging.
    fn fail_closed_for_held_slots(&mut self) {
        if !self.running.is_empty() || self.pending.is_empty() {
            return;
        }
        let reason = "timed-out workers still occupy every slot in this call".to_owned();
        let queued: Vec<usize> = self.pending.drain(..).collect();
        for index in queued {
            if let Some(identity) = self.identity(index).cloned() {
                self.settle(
                    index,
                    FanoutTaskOutcome::never_started(&identity, FanoutTaskStatus::Failed, &reason),
                );
            }
        }
    }

    fn spend_ceiling_reached(&self) -> bool {
        self.limits
            .max_spend_micros
            .is_some_and(|ceiling| self.total_spend_micros >= ceiling)
    }

    fn refuse_queued_for_spend(&mut self) {
        let Some(ceiling) = self.limits.max_spend_micros else {
            return;
        };
        let reason = format!(
            "Not started: finished subagents spent {} micro-dollars, reaching the {ceiling} micro-dollar ceiling.",
            self.total_spend_micros
        );
        let queued: Vec<usize> = self.pending.drain(..).collect();
        for index in queued {
            if let Some(identity) = self.identity(index).cloned() {
                self.settle(
                    index,
                    FanoutTaskOutcome::never_started(
                        &identity,
                        FanoutTaskStatus::Cancelled,
                        &reason,
                    ),
                );
            }
        }
    }

    fn cache_ready(&self, index: usize) -> bool {
        let Some(identity) = self.identity(index) else {
            return false;
        };
        let Some(cohort) = identity.cache_cohort.as_ref() else {
            return true;
        };
        self.cache_open.contains(cohort) || self.cache_leader(index) == index
    }

    fn cache_leader(&self, index: usize) -> usize {
        let Some(cohort) = self
            .identity(index)
            .and_then(|task| task.cache_cohort.as_ref())
        else {
            return index;
        };
        self.manifest
            .tasks
            .iter()
            .filter(|task| task.cache_cohort.as_ref() == Some(cohort))
            .map(|task| task.task_index)
            .min()
            .unwrap_or(index)
    }

    fn open_cache_for(&mut self, index: usize) {
        if self.cache_leader(index) != index {
            return;
        }
        if let Some(cohort) = self
            .identity(index)
            .and_then(|task| task.cache_cohort.clone())
        {
            let _ = self.cache_open.insert(cohort);
        }
    }

    fn start_worker(&mut self, index: usize) {
        let Some(identity) = self.identity(index).cloned() else {
            return;
        };
        self.mark_running(&identity);
        let (cancel, cancel_rx) = watch::channel(false);
        let spend_micros = Arc::new(AtomicU64::new(0));
        let context = FanoutWorkerContext {
            task: identity.clone(),
            cancel: cancel_rx,
            spend_micros: Arc::clone(&spend_micros),
            events: self.events.clone(),
        };
        let future = match (self.factory)(context) {
            Ok(future) => future,
            Err(error) => {
                let spend = spend_micros.load(Ordering::Acquire);
                self.settle_worker(
                    index,
                    FanoutWorkerOutcome::new(FanoutTerminal::Failed(error.to_string()), spend),
                    None,
                );
                return;
            }
        };
        let watchdogs = self.spawn_watchdogs(&identity);
        let worker_spend = Arc::clone(&spend_micros);
        let handle = self.workers.spawn(async move {
            let outcome = future.await;
            (index, worker_spend, outcome)
        });
        let _ = self.worker_indexes.insert(handle.id(), index);
        let _ = self.running.insert(
            index,
            RunningWorker {
                cancel,
                spend_micros,
                watchdogs,
                handle,
                cancel_requested_by: None,
                timed_out: false,
            },
        );
    }

    fn mark_running(&mut self, identity: &FanoutTaskIdentity) {
        if let Some(entry) = self.roster.get_mut(&identity.task_index) {
            entry.status = FanoutTaskStatus::Running;
            entry.started_at = Some(self.call_started.elapsed());
            entry.finished_at = None;
            entry.not_started = false;
        }
    }

    fn spawn_watchdogs(&self, identity: &FanoutTaskIdentity) -> Vec<JoinHandle<()>> {
        let mut watchdogs = Vec::new();
        if let Some(timeout) = identity.stall_timeout {
            watchdogs.push(spawn_timer(
                self.events.clone(),
                identity.task_index,
                timeout,
                SchedulerEvent::Timeout(identity.task_index),
            ));
        }
        if self.cache_leader(identity.task_index) == identity.task_index
            && identity.cache_cohort.is_some()
            && let Some(timeout) = self.manifest.cache_open_timeout
        {
            watchdogs.push(spawn_timer(
                self.events.clone(),
                identity.task_index,
                timeout,
                SchedulerEvent::CacheDeadline(identity.task_index),
            ));
        }
        watchdogs
    }

    fn handle_command(&mut self, command: SchedulerCommand) {
        match command {
            SchedulerCommand::Stop {
                child_id,
                reason,
                reply,
            } => {
                let _ = reply.send(self.stop_by_id(&child_id, &reason));
            }
            SchedulerCommand::CancelAll { reason, reply } => {
                let _ = reply.send(self.cancel_everything(&reason));
            }
            SchedulerCommand::Roster { reply } => {
                let _ = reply.send(self.roster.values().cloned().collect());
            }
        }
    }

    fn stop_by_id(&mut self, child_id: &str, reason: &str) -> FanoutStop {
        let Some(index) = self
            .manifest
            .tasks
            .iter()
            .find(|task| task.child_id == child_id)
            .map(|task| task.task_index)
        else {
            return FanoutStop::NotFound;
        };
        if self.running.contains_key(&index) {
            return self.stop_running(index, reason);
        }
        if self.outcomes.contains_key(&index) {
            return FanoutStop::AlreadySettled;
        }
        let Some(position) = self.pending.iter().position(|queued| *queued == index) else {
            return FanoutStop::AlreadySettled;
        };
        let _ = self.pending.remove(position);
        let Some(identity) = self.identity(index).cloned() else {
            return FanoutStop::NotFound;
        };
        let reason = if reason.trim().is_empty() {
            "Stopped before it started: it was still waiting for a free slot."
        } else {
            reason
        };
        self.settle(
            index,
            FanoutTaskOutcome::never_started(&identity, FanoutTaskStatus::Cancelled, reason),
        );
        FanoutStop::CancelledBeforeStart
    }

    fn stop_running(&mut self, index: usize, reason: &str) -> FanoutStop {
        let Some(worker) = self.running.get_mut(&index) else {
            return FanoutStop::AlreadySettled;
        };
        worker.cancel.send_replace(true);
        if let Some(entry) = self.roster.get_mut(&index) {
            entry.reason = Some(bounded_text(reason));
        }
        FanoutStop::StopRequested
    }

    fn cancel_everything(&mut self, reason: &str) -> usize {
        let mut changed = 0_usize;
        let queued: Vec<usize> = self.pending.drain(..).collect();
        for index in queued {
            let Some(identity) = self.identity(index).cloned() else {
                continue;
            };
            self.settle(
                index,
                FanoutTaskOutcome::never_started(&identity, FanoutTaskStatus::Cancelled, reason),
            );
            changed = changed.saturating_add(1);
        }
        let running: Vec<usize> = self.running.keys().copied().collect();
        for index in running {
            if self.stop_running(index, reason) == FanoutStop::StopRequested {
                changed = changed.saturating_add(1);
            }
        }
        changed
    }

    fn handle_event(&mut self, event: &SchedulerEvent) {
        match event {
            SchedulerEvent::CacheReady(index) | SchedulerEvent::CacheDeadline(index) => {
                self.open_cache_for(*index);
            }
            SchedulerEvent::Timeout(index) => self.timeout_worker(*index),
            SchedulerEvent::Abandon(index) => self.abandon_worker(*index),
        }
    }

    fn timeout_worker(&mut self, index: usize) {
        let Some(worker) = self.running.get_mut(&index) else {
            return;
        };
        if worker.timed_out || self.outcomes.contains_key(&index) {
            return;
        }
        worker.timed_out = true;
        let spend = worker.spend_micros.load(Ordering::Acquire);
        let Some(identity) = self.identity(index).cloned() else {
            return;
        };
        self.charge(index, spend);
        let outcome = FanoutTaskOutcome {
            task_index: index,
            child_id: identity.child_id.clone(),
            key: identity.key.clone(),
            group: identity.group.clone(),
            status: FanoutTaskStatus::TimedOut,
            summary: None,
            error: Some("worker exceeded its admission stall clock".to_owned()),
            spend_micros: spend,
            not_started: false,
            cancel_requested_by: None,
            waiting_on_resume: false,
        };
        self.settle(index, outcome);
        let abandon_watchdog = spawn_timer(
            self.events.clone(),
            index,
            self.abandon_hold,
            SchedulerEvent::Abandon(index),
        );
        if let Some(worker) = self.running.get_mut(&index) {
            worker.cancel.send_replace(true);
            worker.watchdogs.push(abandon_watchdog);
        }
    }

    /// Abandon a timed-out worker that ignored cooperative cancel past the
    /// abandon hold deadline.
    ///
    /// Its outcome is already settled as timed out, so the slot is removed from
    /// `running` (completion no longer waits for it) and recorded as held: the
    /// lane treats it as occupied for the rest of the call, and queued work
    /// fails closed once every slot is held. The hung worker task is aborted so
    /// a dropped future cannot keep burning runtime capacity.
    fn abandon_worker(&mut self, index: usize) {
        if self
            .running
            .get(&index)
            .is_none_or(|worker| !worker.timed_out)
        {
            return;
        }
        let Some(worker) = self.running.remove(&index) else {
            return;
        };
        for watchdog in worker.watchdogs {
            watchdog.abort();
        }
        let _ = self.held.insert(index);
        worker.handle.abort();
    }

    fn handle_worker_exit(
        &mut self,
        joined: Result<(usize, Arc<AtomicU64>, FanoutWorkerOutcome), tokio::task::JoinError>,
    ) {
        let (index, outcome) = match joined {
            Ok((index, _, outcome)) => (index, outcome),
            Err(error) => {
                let Some(index) = self.worker_indexes.get(&error.id()).copied() else {
                    return;
                };
                let outcome = FanoutWorkerOutcome::new(
                    FanoutTerminal::Failed(format!("worker exited without a result: {error}")),
                    0,
                );
                (index, outcome)
            }
        };
        self.worker_indexes.retain(|_, worker| *worker != index);
        let Some(worker) = self.running.remove(&index) else {
            return;
        };
        for watchdog in worker.watchdogs {
            watchdog.abort();
        }
        let spend = outcome
            .spend_micros
            .max(worker.spend_micros.load(Ordering::Acquire));
        let cancel_requested_by = worker.cancel_requested_by;
        let mut outcome = outcome;
        outcome.spend_micros = spend;
        self.settle_worker(index, outcome, cancel_requested_by);
    }

    fn settle_worker(
        &mut self,
        index: usize,
        outcome: FanoutWorkerOutcome,
        cancel_requested_by: Option<usize>,
    ) {
        self.charge(index, outcome.spend_micros);
        if self.outcomes.contains_key(&index) {
            return;
        }
        let Some(identity) = self.identity(index).cloned() else {
            return;
        };
        let mut outcome = FanoutTaskOutcome::from_terminal(
            &identity,
            outcome.terminal,
            outcome.spend_micros,
            outcome.waiting_on_resume,
        );
        if outcome.cancel_requested_by.is_none() {
            outcome.cancel_requested_by = cancel_requested_by;
        }
        self.settle(index, outcome);
    }

    fn settle(&mut self, index: usize, mut outcome: FanoutTaskOutcome) {
        if self.outcomes.contains_key(&index) {
            return;
        }
        self.charge(index, outcome.spend_micros);
        if let Some(worker) = self.running.get(&index)
            && outcome.cancel_requested_by.is_none()
        {
            outcome.cancel_requested_by = worker.cancel_requested_by;
        }
        if let Some(entry) = self.roster.get_mut(&index) {
            entry.status = outcome.status;
            entry.finished_at = Some(self.call_started.elapsed());
            entry.not_started = outcome.not_started;
            if outcome.not_started {
                entry.started_at = None;
            }
            entry.reason.clone_from(&outcome.error);
            entry.cancel_requested_by = outcome.cancel_requested_by;
        }
        let trigger = self.fail_fast_trigger(index, &outcome);
        let _ = self.outcomes.insert(index, outcome);
        self.open_cache_for(index);
        if let Some(trigger) = trigger {
            self.trigger_group(&trigger);
        }
    }

    fn fail_fast_trigger(
        &self,
        index: usize,
        outcome: &FanoutTaskOutcome,
    ) -> Option<FailFastTrigger> {
        if !self.manifest.fail_fast
            || outcome.waiting_on_resume
            || !outcome.status.triggers_fail_fast()
        {
            return None;
        }
        let identity = self.identity(index)?;
        if self.triggers.contains_key(&identity.group) {
            return None;
        }
        Some(FailFastTrigger {
            trigger_task_index: index,
            trigger_key: identity.key.clone(),
            trigger_status: outcome.status,
            trigger_goal: identity.goal.chars().take(120).collect(),
        })
    }

    fn trigger_group(&mut self, trigger: &FailFastTrigger) {
        let Some(group) = self
            .identity(trigger.trigger_task_index)
            .map(|task| task.group.clone())
        else {
            return;
        };
        let _ = self.triggers.insert(group.clone(), trigger.clone());
        if self.first_trigger.is_none() {
            self.first_trigger = Some(trigger.clone());
        }
        let reason = format!(
            "Not started: task {} in this group failed and fail_fast cancelled its siblings.",
            trigger.trigger_task_index.saturating_add(1)
        );
        let queued: Vec<usize> = self
            .pending
            .iter()
            .copied()
            .filter(|index| {
                self.identity(*index)
                    .is_some_and(|task| task.group == group)
            })
            .collect();
        self.pending.retain(|index| !queued.contains(index));
        for index in queued {
            if let Some(identity) = self.identity(index).cloned() {
                let mut outcome = FanoutTaskOutcome::never_started(
                    &identity,
                    FanoutTaskStatus::Cancelled,
                    &reason,
                );
                outcome.cancel_requested_by = Some(trigger.trigger_task_index);
                self.settle(index, outcome);
            }
        }
        self.cancel_running_group(&group, trigger, &reason);
    }

    fn cancel_running_group(&mut self, group: &str, trigger: &FailFastTrigger, reason: &str) {
        let indexes: Vec<usize> = self
            .running
            .keys()
            .copied()
            .filter(|index| {
                *index != trigger.trigger_task_index
                    && self
                        .identity(*index)
                        .is_some_and(|task| task.group == group)
            })
            .collect();
        for index in indexes {
            if let Some(worker) = self.running.get_mut(&index) {
                if worker.cancel_requested_by.is_none() {
                    worker.cancel_requested_by = Some(trigger.trigger_task_index);
                }
                worker.cancel.send_replace(true);
            }
            if let Some(entry) = self.roster.get_mut(&index) {
                if entry.cancel_requested_by.is_none() {
                    entry.cancel_requested_by = Some(trigger.trigger_task_index);
                }
                entry.reason = Some(reason.to_owned());
            }
            if let Some(outcome) = self.outcomes.get_mut(&index)
                && outcome.cancel_requested_by.is_none()
            {
                outcome.cancel_requested_by = Some(trigger.trigger_task_index);
            }
        }
    }

    fn charge(&mut self, index: usize, cumulative_micros: u64) {
        let paid = self.charged.get(&index).copied().unwrap_or(0);
        if cumulative_micros <= paid {
            return;
        }
        let delta = cumulative_micros.saturating_sub(paid);
        let _ = self.charged.insert(index, cumulative_micros);
        self.total_spend_micros = self.total_spend_micros.saturating_add(delta);
        if let Some(outcome) = self.outcomes.get_mut(&index) {
            outcome.spend_micros = outcome.spend_micros.max(cumulative_micros);
        }
    }

    fn identity(&self, index: usize) -> Option<&FanoutTaskIdentity> {
        self.manifest.tasks.get(index)
    }
}

fn spawn_timer(
    events: mpsc::UnboundedSender<SchedulerEvent>,
    _index: usize,
    timeout: Duration,
    event: SchedulerEvent,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        tokio::time::sleep(timeout).await;
        let _ = events.send(event);
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
