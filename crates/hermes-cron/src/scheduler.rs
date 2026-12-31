//! Persistent cron scheduling with bounded asynchronous job dispatch.

use std::collections::{HashSet, VecDeque};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;
use std::time::Duration;

use hermes_core::{CronConfig, HermesError, HermesHome, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_storage::{CronJobRecord, CronRunRecord, CronUnreachableRetryRecord, StateStore};
use hermes_terminal::worker_limits::effective_worker_memory_max;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime};
use tokio::sync::{Semaphore, watch};
use tokio::task::{JoinError, JoinSet};
use uuid::Uuid;

use crate::delivery::{DeliveryItem, DeliveryPresentation, DeliveryQueue};
use crate::session_events::CronSessionEventHost;
use crate::unreachable_retry::{
    FailedTurn, FailedTurnError, PlannedRetry, RETRY_DELAYS_SECONDS, RetryPlan,
    UnreachableRetryLadder, UnreachableRetryState, failed_turn_error, is_model_unreachable_failure,
    retry_enabled,
};
use crate::{CronExpr, parse_schedule_input};

/// Default maximum runtime allowed for a single cron job execution.
pub const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum number of cron jobs that may be persisted in the store.
pub const MAX_CRON_JOBS: usize = 1024;

/// Maximum byte length of a cron job name.
pub const MAX_CRON_NAME_BYTES: usize = 128;

/// Maximum byte length of a cron job platform.
pub const MAX_CRON_PLATFORM_BYTES: usize = 64;

/// Maximum byte length of a cron job target.
pub const MAX_CRON_TARGET_BYTES: usize = 512;

/// Maximum byte length of a cron schedule input or normalized expression.
pub const MAX_CRON_SCHEDULE_BYTES: usize = 256;

/// Maximum byte length of a cron job prompt.
pub const MAX_CRON_PROMPT_BYTES: usize = 8192;

/// Maximum byte length of a sanitized cron run summary.
pub const MAX_CRON_SUMMARY_BYTES: usize = 4096;

/// Maximum byte length of sanitized scheduler log text.
pub const MAX_CRON_LOG_TEXT_BYTES: usize = 8192;

/// Maximum byte length of a cron run summary before redaction.
///
/// Larger executor output is bounded at a UTF-8 character boundary before
/// redaction so multi-megabyte summaries cannot exhaust CPU or memory. A
/// dynamic lookahead window covers the longest scoped secret, so a credential
/// straddling the bound is still seen whole by the redactor.
pub const MAX_CRON_SUMMARY_PRE_REDACT_BYTES: usize = 64 * 1024;

/// Minimum lookahead past a pre-redaction bound for built-in credential shapes.
const MIN_SECRET_LOOKAHEAD_BYTES: usize = 4096;

/// Upper bound on the dynamic lookahead so an enormous scope cannot exhaust
/// memory during redaction.
const MAX_SECRET_LOOKAHEAD_BYTES: usize = 256 * 1024;

/// Upper bound on raw bytes scanned while stripping controls before redaction.
const MAX_REDACTION_RAW_SCAN_BYTES: usize = 1024 * 1024;

/// Upper bound for the scheduler poll interval (24 hours).
pub const MAX_POLL_INTERVAL: Duration = Duration::from_hours(24);

/// Upper bound for a single job execution timeout (24 hours).
pub const MAX_JOB_TIMEOUT: Duration = Duration::from_hours(24);

const MIN_JOB_TIMEOUT: Duration = Duration::from_secs(1);
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(10);
const INITIAL_TICK_BACKOFF: Duration = Duration::from_secs(1);
const MAX_TICK_BACKOFF: Duration = Duration::from_secs(60);
const CANCEL_SETTLE_GRACE: Duration = Duration::from_millis(200);
// Keep two seconds of headroom beyond the cancel-settle window so a cancelled
// task can finish its blocking store persistence before the drain aborts it.
const SHUTDOWN_DRAIN_GRACE: Duration = Duration::from_millis(2_200);

/// Text that tells the scheduler a run had nothing to report.
pub const CRON_SILENT_MARKER: &str = "[SILENT]";

/// Guidance a cron task carries about reporting a failed check.
pub const CRON_CHECK_FAILURE_HINT: &str = "Report a check that failed or could not be verified instead of answering [SILENT], unless the job sets its own rule for failures.";

/// Whether `summary` is the cron silence marker in any bracket or case spelling.
#[must_use]
pub fn is_cron_silent_summary(summary: &str) -> bool {
    let trimmed = summary.trim();
    let canonical = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed)
        .trim();
    canonical.eq_ignore_ascii_case("silent")
}

/// Replace a failed run's silence with an explicit failed-check report.
///
/// A check that failed or could not be verified must reach the user, so the
/// scheduler never records or delivers `[SILENT]` for a failed run. A job that
/// already set its own failure rule keeps its own text.
#[must_use]
pub fn failed_run_summary(summary: &str) -> String {
    if is_cron_silent_summary(summary) {
        "The scheduled check failed or could not be verified; no result was reported.".to_owned()
    } else {
        summary.to_owned()
    }
}

/// Future returned by a [`JobExecutor`].
pub type JobFuture<'a> = Pin<Box<dyn Future<Output = HermesResult<JobDispatchResult>> + Send + 'a>>;

/// Result of executing a scheduled job.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobDispatchResult {
    /// Whether execution completed successfully.
    pub ok: bool,
    /// Human-readable execution output or failure detail.
    pub summary: String,
    /// What the executor knows about a failed turn, when it classified the failure.
    ///
    /// `None` leaves the run unclassified. A failure only rides the automatic
    /// re-run ladder of [`crate::unreachable_retry`] when the executor
    /// positively reports a transient outage that completed no model call.
    /// The field is omitted while it is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailedTurn>,
}

/// Asynchronous job execution interface used by [`CronScheduler`].
///
/// Implementations return a boxed future so the crate does not require an
/// async-trait dependency. The future may borrow the executor.
pub trait JobExecutor: Send + Sync {
    /// Execute `job` and return its dispatch outcome.
    ///
    /// Returning an error records a failed cron run; it does not bypass run
    /// history or prevent other due jobs from executing.
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_>;

    /// Execute `job` with a cancellation watch that flips to `true` (or closes)
    /// when the job exceeds [`CronScheduler::job_timeout`] or the scheduler
    /// shuts down.
    ///
    /// The default implementation delegates to [`JobExecutor::execute`].
    fn execute_with_cancel(
        &self,
        job: CronJobRecord,
        _cancel: watch::Receiver<bool>,
    ) -> JobFuture<'_> {
        self.execute(job)
    }

    /// The session-event host this executor rides with, when it owns one.
    ///
    /// Production executors that resolve a gateway-owned session authority
    /// (the live progress of `crate::session_events`) carry their host with
    /// them, so a scheduler built with `with_executor` alone still wires its
    /// claimed runs without a separate builder step. The scheduler consults
    /// this only for claimed scheduled runs - a manual run has no owning
    /// execution and never wires events. The default resolves nothing.
    fn session_event_host(&self) -> Option<&dyn CronSessionEventHost> {
        None
    }
}

impl<F> JobExecutor for F
where
    F: Fn(CronJobRecord) -> JobFuture<'static> + Send + Sync,
{
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
        self(job)
    }
}

/// Policy for a job whose stored occurrence is followed by additional
/// occurrences that are also in the past.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissedRunPolicy {
    /// Skip stale occurrences and advance to the first future occurrence.
    ///
    /// An occurrence in the current wall-clock minute is not stale, so a
    /// backlog never starves the slot that is due right now.
    Skip,
    /// Execute one catch-up run, then advance to the first future occurrence.
    #[default]
    RunOnce,
}

/// Persistent cron scheduler with bounded concurrent dispatch.
pub struct CronScheduler {
    store: Arc<StateStore>,
    semaphore: Arc<Semaphore>,
    create_lock: Arc<Mutex<()>>,
    in_flight_jobs: Arc<Mutex<HashSet<String>>>,
    /// Serializes `delete_job` with the post-execution critical section in
    /// `execute_and_record` (final job-existence check, run persistence, and
    /// delivery enqueue) so a delete can never interleave between recording
    /// a run and enqueuing its outbound delivery.
    delivery_delete_lock: Arc<Mutex<()>>,
    max_concurrency: usize,
    missed_run_policy: MissedRunPolicy,
    job_timeout: Duration,
    secrets: Option<SecretScope>,
    delivery_queue: Option<Arc<DeliveryQueue>>,
    default_executor: Option<Arc<dyn JobExecutor>>,
    /// Profile home whose built-in ticker heartbeat this scheduler refreshes.
    heartbeat_home: Option<std::path::PathBuf>,
    /// Host that wires a claimed run's live progress into its gateway-owned
    /// session (`crate::session_events`). Only claimed scheduled runs wire
    /// events; a manual run has no owning execution.
    session_event_host: Option<Arc<dyn CronSessionEventHost>>,
    /// The automatic re-run ladder for jobs whose model was unreachable
    /// (`cron.retry_unreachable`, on unless disabled). The ladder itself keeps
    /// no state: what each job has parked is persisted in `store`, so a
    /// scheduler that restarts resumes the ladder at the next rung.
    unreachable_retries: UnreachableRetryLadder,
    #[cfg(test)]
    fail_next_ticks: std::sync::atomic::AtomicUsize,
}

#[derive(Debug, Error)]
enum SchedulerConfigError {
    #[error("max_concurrency must be greater than zero")]
    ZeroConcurrency,
    #[error("max_concurrency exceeds the semaphore permit limit")]
    ExcessiveConcurrency,
    #[error("cron poll interval must be greater than zero")]
    ZeroPollInterval,
}

impl SchedulerConfigError {
    fn into_hermes(self) -> HermesError {
        HermesError::Validation(self.to_string())
    }
}

/// Resolve the profile home whose built-in ticker heartbeat the scheduler
/// refreshes by default.
///
/// Resolution is best effort: an unavailable `HERMES_HOME` or user home simply
/// leaves the heartbeat disabled, exactly like any other best-effort marker
/// write. Explicit [`CronScheduler::with_hermes_home`] /
/// [`CronScheduler::with_heartbeat_home`] builders still win.
fn default_heartbeat_home() -> Option<std::path::PathBuf> {
    HermesHome::resolve(None, None)
        .ok()
        .map(|home| home.root().to_path_buf())
}

impl CronScheduler {
    /// Construct a scheduler backed by `store`.
    ///
    /// `max_concurrency` must be non-zero and within the semaphore permit limit.
    /// The semaphore is shared by all due jobs dispatched by this scheduler.
    pub fn new(
        store: Arc<StateStore>,
        max_concurrency: usize,
        missed_run_policy: MissedRunPolicy,
    ) -> HermesResult<Self> {
        if max_concurrency == 0 {
            return Err(SchedulerConfigError::ZeroConcurrency.into_hermes());
        }
        if max_concurrency > Semaphore::MAX_PERMITS {
            return Err(SchedulerConfigError::ExcessiveConcurrency.into_hermes());
        }
        Ok(Self {
            store,
            semaphore: Arc::new(Semaphore::new(max_concurrency)),
            create_lock: Arc::new(Mutex::new(())),
            in_flight_jobs: Arc::new(Mutex::new(HashSet::new())),
            delivery_delete_lock: Arc::new(Mutex::new(())),
            max_concurrency,
            missed_run_policy,
            job_timeout: DEFAULT_JOB_TIMEOUT,
            secrets: None,
            delivery_queue: None,
            default_executor: None,
            heartbeat_home: default_heartbeat_home(),
            session_event_host: None,
            unreachable_retries: UnreachableRetryLadder::default(),
            #[cfg(test)]
            fail_next_ticks: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Apply the cron reliability settings.
    ///
    /// `cron.retry_unreachable` decides whether a scheduled run that failed
    /// because its model was unreachable, before any model call completed, is
    /// re-run on the automatic ladder of [`crate::unreachable_retry`] instead of
    /// waiting for its next occurrence. The setting is on unless it is `false`.
    pub fn with_cron_config(mut self, cron: &CronConfig) -> Self {
        self.unreachable_retries = UnreachableRetryLadder::new(retry_enabled(Some(cron)));
        self
    }

    /// Add the profile-scoped secret scope used to redact every persisted run
    /// summary and to resolve the profile's `TERMINAL_LOCAL_MEMORY_MAX_MB`
    /// worker memory bound.
    pub fn with_secret_scope(mut self, secrets: SecretScope) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Override the per-job execution timeout (clamped to between one second
    /// and [`MAX_JOB_TIMEOUT`]).
    pub fn with_job_timeout(mut self, timeout: Duration) -> Self {
        self.job_timeout = timeout.clamp(MIN_JOB_TIMEOUT, MAX_JOB_TIMEOUT);
        self
    }

    /// Refresh the built-in ticker heartbeat below `home/cron/` on every loop
    /// iteration.
    ///
    /// The dashboard reads the same marker through
    /// [`crate::external::ticker_heartbeat_age`]. Heartbeat writes stay best
    /// effort; a read-only profile home never stops scheduling.
    pub fn with_heartbeat_home(mut self, home: impl Into<std::path::PathBuf>) -> Self {
        self.heartbeat_home = Some(home.into());
        self
    }

    /// Refresh the built-in ticker heartbeat below this resolved profile home.
    ///
    /// Equivalent to `with_heartbeat_home(home.root())`, kept as a typed form so
    /// callers never have to strip the profile root themselves.
    pub fn with_hermes_home(self, home: &HermesHome) -> Self {
        self.with_heartbeat_home(home.root().to_path_buf())
    }

    /// Refresh the ticker heartbeat without blocking a Tokio worker.
    ///
    /// The marker write performs a file create, `write_all`, and rename, with
    /// no fsync: the stamp is rewritten on every tick and costs nothing to
    /// lose. Those are synchronous filesystem calls, so they run on the
    /// blocking pool rather than parking an async worker between ticks.
    async fn record_heartbeat(&self) {
        let Some(home) = self.heartbeat_home.clone() else {
            return;
        };
        match tokio::task::spawn_blocking(move || crate::external::record_ticker_heartbeat(&home))
            .await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::debug!(%error, "cron ticker heartbeat write failed");
            }
            Err(error) => {
                tracing::debug!(%error, "cron ticker heartbeat task failed");
            }
        }
    }

    /// Persist the latest failed tick for status readers.
    ///
    /// `detail` has already been redacted through this scheduler's secret
    /// scope; the marker writer bounds and cleans it again before persisting,
    /// so neither a provider error nor a command line can outlive the tick as
    /// cleartext. Failure to write the marker never stops scheduling.
    async fn record_ticker_failure(&self, detail: String) {
        let Some(home) = self.heartbeat_home.clone() else {
            return;
        };
        match tokio::task::spawn_blocking(move || {
            crate::external::record_ticker_error(&home, &detail)
        })
        .await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::debug!(%error, "cron ticker error marker write failed");
            }
            Err(error) => {
                tracing::debug!(%error, "cron ticker error marker task failed");
            }
        }
    }

    /// Clear the persisted tick failure after a healthy iteration.
    ///
    /// A missing marker is success, so a scheduler that never failed pays only
    /// one failed `remove_file` per tick, on the blocking pool.
    async fn clear_ticker_failure(&self) {
        let Some(home) = self.heartbeat_home.clone() else {
            return;
        };
        match tokio::task::spawn_blocking(move || crate::external::clear_ticker_error(&home)).await
        {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::debug!(%error, "cron ticker error marker clear failed");
            }
            Err(error) => {
                tracing::debug!(%error, "cron ticker error marker clear task failed");
            }
        }
    }

    /// Attach a durable delivery queue that records one outbound
    /// [`crate::delivery::DeliveryItem`] per completed run of jobs configured
    /// with both a non-empty `platform` and `target`.
    ///
    /// Enqueue failures are logged without failing the recorded run. The queue
    /// is also bound to this scheduler's [`StateStore`] so a complete
    /// redelivery records durable settlement beside the durable run record.
    pub fn with_delivery_queue(mut self, queue: Arc<DeliveryQueue>) -> Self {
        queue.attach_state_store_settlement(Arc::clone(&self.store));
        self.delivery_queue = Some(queue);
        self
    }

    /// Attach the executor used by [`CronScheduler::run_now`].
    pub fn with_executor(mut self, executor: Arc<dyn JobExecutor>) -> Self {
        self.default_executor = Some(executor);
        self
    }

    /// Attach the host that wires a claimed run's live progress into its
    /// gateway-owned session.
    ///
    /// Only claimed scheduled runs wire events, mirroring the upstream
    /// `wire_cron_session_events` call an owned execution makes before the
    /// agent runs; a manual run has no owning execution and wires nothing.
    /// Wiring is best effort and never gates the run: an observer failure or
    /// a viewer detaching mid-run cannot alter, block, or mutate the job's
    /// execution or outcome.
    pub fn with_session_event_host(mut self, host: Arc<dyn CronSessionEventHost>) -> Self {
        self.session_event_host = Some(host);
        self
    }

    /// Configured maximum runtime for a single job execution.
    pub fn job_timeout(&self) -> Duration {
        self.job_timeout
    }

    #[cfg(test)]
    fn with_test_job_timeout(mut self, timeout: Duration) -> Self {
        self.job_timeout = timeout;
        self
    }

    /// Maximum number of jobs that may execute concurrently.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Configured policy for stale occurrences.
    pub fn missed_run_policy(&self) -> MissedRunPolicy {
        self.missed_run_policy
    }

    /// Per-worker memory bound for jobs dispatched by this scheduler.
    ///
    /// The bound follows the host's RAM and any cgroup limit enclosing this
    /// process, and `TERMINAL_LOCAL_MEMORY_MAX_MB` is honored from the attached
    /// profile scope: the plain `.env` values already held in memory. Resolving
    /// it reads only that in-memory scope - no secret source is hydrated, so a
    /// refusing or slow source can neither lose a failure record nor delay a
    /// job - plus small, bounded, read-only queries of the host's RAM and
    /// cgroup limits, and executors may consult it only once a job's claim
    /// exists (the dispatch path does).
    pub fn worker_memory_max_bytes(&self) -> u64 {
        effective_worker_memory_max(self.secrets.as_ref())
    }

    /// Validate and persist a new enabled cron job.
    ///
    /// Authorization note: [`CronJobRecord`] carries no session or origin
    /// identifier, so this scheduler-level CRUD method cannot scope access on
    /// its own. Callers must enforce session/origin authorization at the
    /// gateway or tool boundary before invoking it (the cron tool, for
    /// example, binds every job to the caller's session target and rejects
    /// subagent mutations).
    pub fn create_job(
        &self,
        name: &str,
        schedule: &str,
        prompt: &str,
        platform: &str,
        target: Option<String>,
    ) -> HermesResult<CronJobRecord> {
        if name.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job name must not be empty".to_owned(),
            ));
        }
        if name.len() > MAX_CRON_NAME_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job name exceeds maximum length of {MAX_CRON_NAME_BYTES} bytes"
            )));
        }
        if name.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "cron job name must not contain control characters".to_owned(),
            ));
        }
        if schedule.len() > MAX_CRON_SCHEDULE_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job schedule exceeds maximum length of {MAX_CRON_SCHEDULE_BYTES} bytes"
            )));
        }
        if prompt.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job prompt must not be empty".to_owned(),
            ));
        }
        if prompt.len() > MAX_CRON_PROMPT_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job prompt exceeds maximum length of {MAX_CRON_PROMPT_BYTES} bytes"
            )));
        }
        validate_prompt_text(prompt)?;
        if platform.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job platform must not be empty".to_owned(),
            ));
        }
        if platform.len() > MAX_CRON_PLATFORM_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job platform exceeds maximum length of {MAX_CRON_PLATFORM_BYTES} bytes"
            )));
        }
        if platform.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "cron job platform must not contain control characters".to_owned(),
            ));
        }
        let platform = platform.trim();
        validate_platform_charset("cron job", platform)?;
        let target = match target {
            Some(target) => {
                if target.trim().is_empty() {
                    return Err(HermesError::Validation(
                        "cron job target must not be empty".to_owned(),
                    ));
                }
                if target.len() > MAX_CRON_TARGET_BYTES {
                    return Err(HermesError::Validation(format!(
                        "cron job target exceeds maximum length of {MAX_CRON_TARGET_BYTES} bytes"
                    )));
                }
                if target.chars().any(char::is_control) {
                    return Err(HermesError::Validation(
                        "cron job target must not contain control characters".to_owned(),
                    ));
                }
                let trimmed = target.trim();
                validate_target_format("cron job", trimmed)?;
                Some(trimmed.to_owned())
            }
            None => None,
        };

        let schedule = parse_schedule_input(schedule)?;
        if schedule.len() > MAX_CRON_SCHEDULE_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job schedule exceeds maximum length of {MAX_CRON_SCHEDULE_BYTES} bytes"
            )));
        }
        let expression = CronExpr::parse(&schedule)?;
        let now = OffsetDateTime::now_utc();
        let next_run_at = expression.next_after(now).ok_or_else(|| {
            HermesError::Validation("schedule has no future occurrence".to_owned())
        })?;
        let job = CronJobRecord {
            id: Uuid::new_v4().to_string(),
            name: name.trim().to_owned(),
            schedule,
            prompt: prompt.to_owned(),
            platform: platform.to_owned(),
            target,
            enabled: true,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        let _create_guard = lock_mutex(&self.create_lock);
        self.store.upsert_cron_job_bounded(
            &job,
            MAX_CRON_JOBS,
            hermes_storage::store::DEFAULT_MAX_CRON_JOBS_PER_SESSION,
        )?;
        Ok(job)
    }

    /// Pause or resume a job.
    ///
    /// Pausing clears `next_run_at`; resuming computes a fresh occurrence
    /// strictly after the current UTC time. Enabling an already enabled job
    /// leaves its existing schedule intact. Lookup, update, and final reload
    /// are serialized with deletion by `delivery_delete_lock` so stale job
    /// snapshots cannot overwrite a concurrent mutation.
    ///
    /// Authorization note: job records carry no session/origin identifier, so
    /// callers must enforce session/origin authorization at the gateway or tool
    /// boundary before mutating a job.
    pub fn set_enabled(&self, id: &str, enabled: bool) -> HermesResult<CronJobRecord> {
        let _mutation_guard = lock_mutex(&self.delivery_delete_lock);
        let job = self.get_job(id)?;
        if job.enabled == enabled && (!enabled || job.next_run_at.is_some()) {
            return Ok(job);
        }

        let next_run_at = if enabled {
            let expression = CronExpr::parse(&job.schedule)?;
            Some(
                expression
                    .next_after(OffsetDateTime::now_utc())
                    .ok_or_else(|| {
                        HermesError::Validation("schedule has no future occurrence".to_owned())
                    })?,
            )
        } else {
            None
        };
        if !self.store.set_cron_job_enabled(id, enabled, next_run_at)? {
            return Err(HermesError::NotFound(format!("cron job '{id}'")));
        }
        // A paused job is left alone and a resumed job starts on a fresh
        // occurrence, so a re-run parked before this change neither applies
        // nor counts as an attempt anymore.
        self.clear_unreachable_retry(id);
        self.get_job(id)
    }

    /// Delete a job, returning whether it existed.
    ///
    /// Deletion is serialized against the post-execution record-and-deliver
    /// critical section in `execute_and_record` through `delivery_delete_lock`:
    /// a delete either commits before that section starts (the in-flight
    /// completion then observes the missing job and skips both run
    /// persistence and the delivery enqueue) or waits until the run is
    /// recorded and its delivery enqueued. The lock is held only around the
    /// fast synchronous store delete and never together with `create_lock`
    /// or `in_flight_jobs`. The job's parked automatic re-run goes with it:
    /// its row references the job with `ON DELETE CASCADE`.
    ///
    /// Authorization note: job records carry no session/origin identifier, so
    /// callers must enforce session/origin authorization at the gateway or tool
    /// boundary before deleting a job.
    pub fn delete_job(&self, id: &str) -> HermesResult<bool> {
        let _delete_guard = lock_mutex(&self.delivery_delete_lock);
        self.store.delete_cron_job(id)
    }

    /// List all persisted jobs, including paused jobs.
    ///
    /// Authorization note: this returns every stored job regardless of session
    /// or origin. Callers must filter or authorize results at the gateway or
    /// tool boundary.
    pub fn list_jobs(&self) -> HermesResult<Vec<CronJobRecord>> {
        self.store.list_cron_jobs()
    }

    /// Execute all enabled jobs whose `next_run_at` is at or before `now`.
    ///
    /// Dispatches run concurrently, bounded by the scheduler semaphore. A
    /// stale job with additional past occurrences is either skipped or run
    /// once according to [`MissedRunPolicy`]. Every dispatched job advances
    /// its next occurrence strictly beyond `now`, regardless of success. An
    /// unusable stored schedule records a failed run for only that job and
    /// does not prevent healthy due jobs from executing.
    pub async fn tick_once(
        &self,
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
    ) -> HermesResult<Vec<CronRunRecord>> {
        self.tick_once_inner(now, executor, None, None).await
    }

    async fn collect_due_jobs(
        &self,
        now: OffsetDateTime,
        shutdown: Option<&watch::Receiver<bool>>,
    ) -> HermesResult<DueScan> {
        self.collect_due_jobs_with_spread(now, shutdown, None).await
    }

    async fn collect_due_jobs_with_spread(
        &self,
        now: OffsetDateTime,
        shutdown: Option<&watch::Receiver<bool>>,
        spread: Option<&CronSpreadConfig>,
    ) -> HermesResult<DueScan> {
        #[cfg(test)]
        {
            let remaining = self
                .fail_next_ticks
                .load(std::sync::atomic::Ordering::SeqCst);
            if remaining > 0
                && self
                    .fail_next_ticks
                    .compare_exchange(
                        remaining,
                        remaining - 1,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    )
                    .is_ok()
            {
                return Err(HermesError::Storage(
                    "simulated transient cron storage failure".to_owned(),
                ));
            }
        }
        let jobs = run_blocking_store(&self.store, StateStore::list_cron_jobs).await?;
        let mut ready = Vec::new();
        let mut failed_schedules = Vec::new();

        for job in jobs {
            if shutdown_requested(shutdown) {
                break;
            }
            let Some(scheduled_at) = job.next_run_at else {
                continue;
            };
            if !job.enabled
                || scheduled_at > now
                || lock_mutex(&self.in_flight_jobs).contains(&job.id)
            {
                continue;
            }
            match is_due_with_spread(&job, now, spread) {
                Ok(true) => {}
                Ok(false) => continue,
                Err(error) => {
                    if let Some(run) = self
                        .record_schedule_failure(
                            &job,
                            now,
                            &format!("invalid cron spread for stored occurrence: {error}"),
                        )
                        .await?
                    {
                        failed_schedules.push(run);
                    }
                    continue;
                }
            }

            let expression = match CronExpr::parse(&job.schedule) {
                Ok(expression) => expression,
                Err(error) => {
                    if let Some(run) = self
                        .record_schedule_failure(
                            &job,
                            now,
                            &format!("invalid stored cron schedule: {error}"),
                        )
                        .await?
                    {
                        failed_schedules.push(run);
                    }
                    continue;
                }
            };
            let (next_run_at, missed) = match evaluate_occurrence(&expression, scheduled_at, now) {
                Ok(evaluated) => evaluated,
                Err(reason) => {
                    if let Some(run) = self.record_schedule_failure(&job, now, &reason).await? {
                        failed_schedules.push(run);
                    }
                    continue;
                }
            };

            if missed && self.missed_run_policy == MissedRunPolicy::Skip {
                self.skip_stale_occurrence(&job.id, scheduled_at, next_run_at, now)
                    .await?;
                continue;
            }
            ready.push(ReadyJob {
                job,
                expression,
                scheduled_at,
            });
        }

        Ok(DueScan {
            ready,
            failed_schedules,
        })
    }

    fn claim_lease_secs(&self) -> u64 {
        self.job_timeout
            .min(MAX_JOB_TIMEOUT)
            .as_secs()
            .saturating_add(60)
            .max(hermes_storage::store::DEFAULT_CRON_LEASE_SECS)
    }

    async fn skip_stale_occurrence(
        &self,
        job_id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
        now: OffsetDateTime,
    ) -> HermesResult<()> {
        let id = job_id.to_owned();
        if run_blocking_store(&self.store, move |store| {
            store.claim_scheduled_cron_job_with_lease(&id, scheduled_at, next_run_at, now, 0)
        })
        .await?
        .is_some()
        {
            let event = serde_json::json!({
                "event": "cron_run_skipped",
                "job_id": redact_log_text(job_id, self.secrets.as_ref()),
                "scheduled_at": format_time(scheduled_at),
                "next_run_at": format_time(next_run_at),
            });
            tracing::info!(event = %event, "stale cron occurrence skipped");
        }
        Ok(())
    }

    async fn claim_if_current(
        &self,
        ready: &ReadyJob,
        now: OffsetDateTime,
        effective_now: OffsetDateTime,
    ) -> HermesResult<ClaimOutcome> {
        let (next_run_at, missed) =
            match evaluate_occurrence(&ready.expression, ready.scheduled_at, effective_now) {
                Ok(evaluated) => evaluated,
                Err(reason) => {
                    let run = self
                        .record_schedule_failure(&ready.job, now, &reason)
                        .await?;
                    return Ok(ClaimOutcome::Done(run));
                }
            };
        if missed && self.missed_run_policy == MissedRunPolicy::Skip {
            self.skip_stale_occurrence(
                &ready.job.id,
                ready.scheduled_at,
                next_run_at,
                effective_now,
            )
            .await?;
            return Ok(ClaimOutcome::Done(None));
        }
        let job_id = ready.job.id.clone();
        let scheduled_at = ready.scheduled_at;
        let lease_secs = self.claim_lease_secs();
        let Some(claim_generation) = run_blocking_store(&self.store, move |store| {
            store.claim_scheduled_cron_job_with_lease(
                &job_id,
                scheduled_at,
                next_run_at,
                effective_now,
                lease_secs,
            )
        })
        .await?
        else {
            return Ok(ClaimOutcome::Done(None));
        };
        Ok(ClaimOutcome::Claimed(ClaimedOccurrence {
            generation: claim_generation,
            scheduled_at: ready.scheduled_at,
            natural_next: next_run_at,
        }))
    }

    async fn run_ready_job(
        &self,
        ready: ReadyJob,
        now: OffsetDateTime,
        queued_at: tokio::time::Instant,
        executor: &dyn JobExecutor,
        mut shutdown: Option<watch::Receiver<bool>>,
    ) -> HermesResult<Option<CronRunRecord>> {
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(None);
        }
        let semaphore = Arc::clone(&self.semaphore);
        let permit = if let Some(receiver) = shutdown.as_mut() {
            tokio::select! {
                biased;
                () = wait_for_shutdown(receiver) => return Ok(None),
                permit = semaphore.acquire_owned() => permit.map_err(|error| {
                    HermesError::Cancelled(format!(
                        "cron execution semaphore closed unexpectedly: {error}"
                    ))
                })?,
            }
        } else {
            semaphore.acquire_owned().await.map_err(|error| {
                HermesError::Cancelled(format!(
                    "cron execution semaphore closed unexpectedly: {error}"
                ))
            })?
        };
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(None);
        }
        let Some(in_flight) = InFlightJobGuard::try_acquire(&self.in_flight_jobs, &ready.job.id)
        else {
            return Ok(None);
        };
        let effective_now = advance_time(now, queued_at.elapsed());
        let claim = match self.claim_if_current(&ready, now, effective_now).await? {
            ClaimOutcome::Claimed(claim) => Some(claim),
            ClaimOutcome::Done(run) => return Ok(run),
        };
        let result = self
            .execute_and_record(ready.job, now, claim, executor, shutdown)
            .await;
        drop(in_flight);
        drop(permit);
        result
    }

    async fn tick_once_inner(
        &self,
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
        shutdown: Option<watch::Receiver<bool>>,
        spread: Option<&CronSpreadConfig>,
    ) -> HermesResult<Vec<CronRunRecord>> {
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(Vec::new());
        }
        let queued_at = tokio::time::Instant::now();
        let scan = self
            .collect_due_jobs_with_spread(now, shutdown.as_ref(), spread)
            .await?;
        let executions: Vec<ExecutionFuture<'_>> = scan
            .ready
            .into_iter()
            .map(|ready| {
                let execution_shutdown = shutdown.clone();
                Box::pin(self.run_ready_job(ready, now, queued_at, executor, execution_shutdown))
                    as ExecutionFuture<'_>
            })
            .collect();

        let mut runs = scan.failed_schedules;
        for outcome in run_bounded(executions, self.max_concurrency).await {
            match outcome {
                Ok(Some(run)) => runs.push(run),
                Ok(None) => {}
                Err(error) => {
                    let detail = self.sanitize_summary(&error.to_string());
                    tracing::warn!(error = %detail, "cron job execution/persistence failed");
                }
            }
        }
        Ok(runs)
    }

    async fn dispatch_due_jobs(
        self: &Arc<Self>,
        now: OffsetDateTime,
        executor: &Arc<dyn JobExecutor>,
        shutdown: &watch::Receiver<bool>,
        running_jobs: &mut JoinSet<HermesResult<Option<CronRunRecord>>>,
    ) -> HermesResult<DispatchOutcome> {
        if shutdown_requested(Some(shutdown)) {
            return Ok(DispatchOutcome::default());
        }
        let queued_at = tokio::time::Instant::now();
        let scan = self.collect_due_jobs(now, Some(shutdown)).await?;
        let mut started = 0_usize;
        let mut failed_schedules = scan.failed_schedules.len();
        let mut deferred = false;
        for ready in scan.ready {
            if shutdown_requested(Some(shutdown)) {
                break;
            }
            if lock_mutex(&self.in_flight_jobs).contains(&ready.job.id) {
                continue;
            }
            let Ok(permit) = Arc::clone(&self.semaphore).try_acquire_owned() else {
                deferred = true;
                break;
            };
            let Some(in_flight) =
                InFlightJobGuard::try_acquire(&self.in_flight_jobs, &ready.job.id)
            else {
                continue;
            };
            let effective_now = advance_time(now, queued_at.elapsed());
            let claim = match self.claim_if_current(&ready, now, effective_now).await? {
                ClaimOutcome::Claimed(claim) => claim,
                ClaimOutcome::Done(run) => {
                    if run.is_some() {
                        failed_schedules += 1;
                    }
                    continue;
                }
            };
            let scheduler = Arc::clone(self);
            let executor = Arc::clone(executor);
            let job_shutdown = shutdown.clone();
            running_jobs.spawn(async move {
                let _permit = permit;
                let _in_flight = in_flight;
                scheduler
                    .execute_and_record(
                        ready.job,
                        now,
                        Some(claim),
                        executor.as_ref(),
                        Some(job_shutdown),
                    )
                    .await
            });
            started += 1;
        }
        Ok(DispatchOutcome {
            started,
            failed_schedules,
            deferred,
        })
    }

    /// Execute a job immediately, including when it is paused.
    ///
    /// A manual run updates execution metadata but preserves the periodic
    /// `next_run_at` value.
    ///
    /// Authorization note: job records carry no session/origin identifier, so
    /// callers must enforce session/origin authorization at the gateway or tool
    /// boundary before running a job manually.
    pub async fn run_job_now(
        &self,
        id: &str,
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
    ) -> HermesResult<CronRunRecord> {
        // Acquire the in-flight guard before fetching the job so a concurrent
        // run or delete cannot interleave between the lookup and the claim.
        let in_flight = InFlightJobGuard::try_acquire(&self.in_flight_jobs, id)
            .ok_or_else(|| HermesError::Conflict(format!("cron job '{id}' is already running")))?;
        let lookup_id = id.to_owned();
        let job = run_blocking_store(&self.store, move |store| store.get_cron_job(&lookup_id))
            .await?
            .ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))?;
        let permit = self.semaphore.acquire().await.map_err(|error| {
            HermesError::Cancelled(format!(
                "cron execution semaphore closed unexpectedly: {error}"
            ))
        })?;
        let result = {
            let _permit = permit;
            let _in_flight = in_flight;
            self.execute_and_record(job, now, None, executor, None)
                .await
        };
        result?.ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))
    }

    /// Execute an existing job immediately through the scheduler's configured
    /// executor, so manual runs reuse the exact scheduled-execution path.
    ///
    /// Requires an executor attached via [`CronScheduler::with_executor`];
    /// without one the call fails closed instead of silently skipping the
    /// run. See [`CronScheduler::run_job_now`] for the execution semantics.
    pub async fn run_now(&self, job_id: &str) -> HermesResult<CronRunRecord> {
        let executor = self.default_executor.as_ref().ok_or_else(|| {
            HermesError::Tool("manual cron run requires an active scheduler executor".to_owned())
        })?;
        self.run_job_now(job_id, OffsetDateTime::now_utc(), executor.as_ref())
            .await
    }

    /// Poll and dispatch jobs until `shutdown` becomes `true` or its sender is
    /// dropped.
    ///
    /// Due jobs are spawned into a `JoinSet` bounded by the scheduler semaphore
    /// so slow executions never block subsequent ticks or shutdown. Transient
    /// storage/tick errors are logged and retried with exponential backoff
    /// (1 s to 60 s, reset on success) instead of terminating the loop.
    /// `poll_interval` must be non-zero; it is clamped to between 10
    /// milliseconds and [`MAX_POLL_INTERVAL`] so poll sleeps can never
    /// overflow or silently halt the loop.
    pub async fn run_loop(
        self: Arc<Self>,
        executor: Arc<dyn JobExecutor>,
        poll_interval: Duration,
        shutdown: watch::Receiver<bool>,
    ) -> HermesResult<()> {
        if poll_interval.is_zero() {
            return Err(SchedulerConfigError::ZeroPollInterval.into_hermes());
        }
        self.run_loop_with_backoff(
            executor,
            clamp_poll_interval(poll_interval),
            shutdown,
            INITIAL_TICK_BACKOFF,
            MAX_TICK_BACKOFF,
            SHUTDOWN_DRAIN_GRACE,
        )
        .await
    }

    async fn run_loop_with_backoff(
        self: Arc<Self>,
        executor: Arc<dyn JobExecutor>,
        poll_interval: Duration,
        mut shutdown: watch::Receiver<bool>,
        initial_backoff: Duration,
        max_backoff: Duration,
        drain_grace: Duration,
    ) -> HermesResult<()> {
        if poll_interval.is_zero() {
            return Err(SchedulerConfigError::ZeroPollInterval.into_hermes());
        }
        let poll_interval = clamp_poll_interval(poll_interval);
        if *shutdown.borrow() || shutdown.has_changed().is_err() {
            return Ok(());
        }

        let base_backoff = initial_backoff.min(max_backoff);
        let mut backoff = base_backoff;
        let mut has_error_backoff = false;
        let mut deferred = false;
        let mut next_poll = tokio::time::Instant::now();
        let mut running_jobs = JoinSet::new();

        tracing::info!(
            poll_interval_ms = %poll_interval.as_millis(),
            max_concurrency = self.max_concurrency,
            job_timeout_secs = %self.job_timeout.as_secs(),
            "cron scheduler started"
        );

        // Stamp the initial heartbeat as soon as the built-in ticker starts, so
        // the dashboard never has to wait for the first poll interval.
        self.record_heartbeat().await;

        loop {
            let sleep = tokio::time::sleep_until(next_poll);
            tokio::pin!(sleep);
            tokio::select! {
                biased;
                () = wait_for_shutdown(&mut shutdown) => break,
                completed = running_jobs.join_next(), if !running_jobs.is_empty() => {
                    log_completed_job(completed, self.secrets.as_ref());
                    if deferred && !has_error_backoff {
                        next_poll = tokio::time::Instant::now();
                    }
                }
                () = &mut sleep => {
                    match self.dispatch_due_jobs(OffsetDateTime::now_utc(), &executor, &shutdown, &mut running_jobs).await {
                        Ok(dispatched) => {
                            backoff = base_backoff;
                            has_error_backoff = false;
                            self.clear_ticker_failure().await;
                            deferred = dispatched.deferred;
                            if dispatched.started > 0 || dispatched.failed_schedules > 0 {
                                tracing::debug!(
                                    started = dispatched.started,
                                    failed_schedules = dispatched.failed_schedules,
                                    deferred = dispatched.deferred,
                                    "cron tick dispatched"
                                );
                            }
                            next_poll = poll_deadline(poll_interval);
                        }
                        Err(error) => {
                            let detail = redact_log_text(&error.to_string(), self.secrets.as_ref());
                            tracing::warn!(
                                error = %detail,
                                backoff_ms = %backoff.as_millis(),
                                "cron scheduler tick failed; backing off"
                            );
                            self.record_ticker_failure(detail).await;
                            next_poll = poll_deadline(backoff);
                            has_error_backoff = true;
                            backoff = backoff
                                .checked_mul(2)
                                .unwrap_or(max_backoff)
                                .min(max_backoff);
                        }
                    }
                    self.record_heartbeat().await;
                }
            }
        }

        drain_running_jobs(&mut running_jobs, drain_grace, self.secrets.as_ref()).await;
        tracing::info!("cron scheduler stopped");
        Ok(())
    }

    fn get_job(&self, id: &str) -> HermesResult<CronJobRecord> {
        self.store
            .get_cron_job(id)?
            .ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))
    }

    fn sanitize_summary(&self, raw: &str) -> String {
        sanitize_summary(raw, self.secrets.as_ref())
    }

    /// Drop the automatic re-run a job has parked.
    ///
    /// The reset is best effort: a store that refuses it never blocks the
    /// pause or resume being settled, and a row left behind is harmless
    /// because a later fire only continues the ladder when it is the parked
    /// re-run the row names.
    fn clear_unreachable_retry(&self, id: &str) {
        if let Err(error) = clear_parked_retry(&self.store, id) {
            tracing::warn!(
                job_id = %redact_log_text(id, self.secrets.as_ref()),
                error = %self.sanitize_summary(&error.to_string()),
                "the automatic re-run state could not be cleared"
            );
        }
    }

    async fn record_schedule_failure(
        &self,
        job: &CronJobRecord,
        now: OffsetDateTime,
        raw_summary: &str,
    ) -> HermesResult<Option<CronRunRecord>> {
        let scheduled_at = job.next_run_at.ok_or_else(|| {
            HermesError::Storage(format!(
                "cron job '{}' has no occurrence to fail",
                redact_log_text(&job.id, self.secrets.as_ref())
            ))
        })?;
        let summary = self.sanitize_summary(raw_summary);
        tracing::warn!(
            job_id = %redact_log_text(&job.id, self.secrets.as_ref()),
            job_name = %redact_log_text(&job.name, self.secrets.as_ref()),
            reason = %summary,
            "cron job has an unusable stored schedule"
        );
        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: "failed".to_owned(),
            summary,
        };
        let to_store = duplicate_run(&run);
        let Some(run_id) = run_blocking_store(&self.store, move |store| {
            store.fail_scheduled_cron_job(&to_store, scheduled_at)
        })
        .await?
        else {
            return Ok(None);
        };
        run.id = run_id;
        Ok(Some(run))
    }

    #[allow(clippy::too_many_lines)]
    async fn execute_and_record(
        &self,
        job: CronJobRecord,
        now: OffsetDateTime,
        claim: Option<ClaimedOccurrence>,
        executor: &dyn JobExecutor,
        shutdown: Option<watch::Receiver<bool>>,
    ) -> HermesResult<Option<CronRunRecord>> {
        let secrets = self.secrets.as_ref();
        // Resolved on the post-claim dispatch path only: the firing profile's
        // plain .env values bound the worker, never a fresh secret-source load.
        let worker_memory_max_bytes = self.worker_memory_max_bytes();
        let started = serde_json::json!({
            "event": "cron_run_started",
            "job_id": redact_log_text(&job.id, secrets),
            "job_name": redact_log_text(&job.name, secrets),
            "platform": redact_log_text(&job.platform, secrets),
            "target": job.target.as_deref().map(|target| redact_log_text(target, secrets)),
            "started_at": format_time(now),
            "worker_memory_max_bytes": worker_memory_max_bytes,
        });
        tracing::info!(event = %started, "cron job dispatch started");

        // A claimed run publishes live progress to its session's viewers when
        // a host is attached - explicitly, or through the executor the run is
        // about to ride with. The call happens before the agent runs, mirrors
        // the upstream owned-execution wiring, and is best effort: a host that
        // refuses or panics, or a viewer detaching mid-run, never alters,
        // blocks, or mutates the scheduled job's execution or outcome.
        if let Some(claim) = claim.as_ref() {
            let host = self
                .session_event_host
                .as_deref()
                .or_else(|| executor.session_event_host());
            if let Some(host) = host {
                let wiring = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    host.wire_claimed_run(&job, claim.generation);
                }));
                if wiring.is_err() {
                    tracing::warn!(
                        job_id = %redact_log_text(&job.id, secrets),
                        generation = claim.generation,
                        "cron session event host panicked while wiring the claimed run; \
                         the observer failure is dropped"
                    );
                }
            }
        }

        let dispatch_job = duplicate_job(&job);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let job_timeout = self.job_timeout.min(MAX_JOB_TIMEOUT);
        let run_start = tokio::time::Instant::now();
        let (ok, raw_summary, failure) = {
            let mut exec_future = executor.execute_with_cancel(dispatch_job, cancel_rx);
            let sleep = tokio::time::sleep(job_timeout);
            tokio::pin!(sleep);
            if let Some(mut shutdown_rx) = shutdown {
                tokio::select! {
                    biased;
                    result = &mut exec_future => match result {
                        Ok(result) => (result.ok, result.summary, result.failure),
                        Err(error) => (false, error.to_string(), None),
                    },
                    () = wait_for_shutdown(&mut shutdown_rx) => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (false, "cron job cancelled by scheduler shutdown".to_owned(), None)
                    }
                    () = &mut sleep => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (
                            false,
                            format!("cron job timed out after {}ms", job_timeout.as_millis()),
                            None,
                        )
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    result = &mut exec_future => match result {
                        Ok(result) => (result.ok, result.summary, result.failure),
                        Err(error) => (false, error.to_string(), None),
                    },
                    () = &mut sleep => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (
                            false,
                            format!("cron job timed out after {}ms", job_timeout.as_millis()),
                            None,
                        )
                    }
                }
            }
        };
        let finished_at = advance_time(now, run_start.elapsed());
        // A failed check must reach the user: a silent marker is replaced before
        // the failure text is recorded or delivered.
        let raw_summary = if ok {
            raw_summary
        } else {
            failed_run_summary(&raw_summary)
        };
        // A failed run raises one failed-turn error: the same text a person read
        // before, plus the executor's classification for the automatic re-run ladder.
        let failed_turn = (!ok).then(|| failed_turn_error(&raw_summary, failure.as_ref()));
        let summary = self.sanitize_summary(
            failed_turn
                .as_ref()
                .map_or(raw_summary.as_str(), |error| error.message.as_str()),
        );
        let status = if ok { "success" } else { "failed" }.to_owned();

        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(finished_at),
            status,
            summary,
        };
        let to_store = duplicate_run(&run);
        let liveness_job_id = job.id.clone();
        let delivery_job_id = job.id.clone();
        let delivery_queue = self.delivery_queue.clone();
        let delivery_delete_lock = Arc::clone(&self.delivery_delete_lock);
        let ladder = self.unreachable_retries;
        // The job snapshot the ladder is settled for; the original stays with
        // the caller for the closing log line.
        let settled_job = duplicate_job(&job);
        let recorded = run_blocking_store(&self.store, move |store| {
            // Delete-serialized critical section: `delete_job` holds the same
            // lock around `delete_cron_job`, so a concurrent delete either
            // commits before this section (the checks below observe the
            // missing job and skip both run persistence and the delivery
            // enqueue) or waits until the run is recorded and its delivery
            // enqueued - it can never interleave between the two. The guard
            // spans only fast synchronous store/queue calls and is never
            // held across an await, and neither `in_flight_jobs` nor
            // `create_lock` is ever acquired while it is held.
            let _delete_guard = lock_mutex(&delivery_delete_lock);
            let run_id = match claim {
                Some(claim) => store.complete_scheduled_cron_run(&to_store, claim.generation)?,
                // Manual runs have no claim generation, so verify the job still
                // exists before recording a run or enqueueing a delivery; a job
                // deleted mid-execution must not produce a stray post-delete run.
                None => {
                    if store.get_cron_job(&liveness_job_id)?.is_some() {
                        Some(store.record_cron_run(&to_store)?)
                    } else {
                        None
                    }
                }
            };
            let Some(run_id) = run_id else {
                // The claim is gone: the job's occurrence changed while the run
                // was in flight. A stale run no longer owns the job, so it must
                // not clear the ladder row: a newer claim may already have
                // parked a valid retry there under its own generation.
                return Ok(PostExecutionOutcome::Skipped);
            };
            // Settle the automatic re-run ladder in the same critical
            // section, so the parked attempt is persisted together with the
            // run it belongs to and never for a job that changed meanwhile.
            let retry = match claim {
                Some(claim) => settle_unreachable_retry(
                    store,
                    ladder,
                    &settled_job,
                    claim,
                    failed_turn.as_ref(),
                    finished_at,
                ),
                // A manual run never rides the ladder, and any outcome of it
                // resets the ladder.
                None => reset_unreachable_retry(store, &settled_job.id),
            };
            let retry_scheduled = matches!(retry, RetrySettlement::Parked(_));
            let mut delivered_run = duplicate_run(&to_store);
            delivered_run.id = run_id;
            // Build the outbound delivery from the freshly re-read job rather
            // than the pre-execution snapshot, so a routing update that landed
            // while the job ran is honored. Only a still-present, enabled job
            // is deliverable; a failed re-read simply skips delivery instead of
            // failing the already-recorded run. While an automatic re-run is
            // pending the interim failure notice is held, so the person hears
            // the re-run's real result, or this failure once the ladder runs out.
            let delivery = if retry_scheduled {
                None
            } else {
                delivery_queue.as_ref().and_then(|queue| {
                    match store.get_cron_job(&delivery_job_id) {
                        Ok(Some(current)) if current.enabled => {
                            build_run_delivery(&current, &delivered_run)
                                .map(|item| queue.enqueue(item))
                        }
                        Ok(_) | Err(_) => None,
                    }
                })
            };
            Ok(PostExecutionOutcome::Persisted {
                run_id,
                delivery,
                retry,
            })
        })
        .await?;
        let PostExecutionOutcome::Persisted {
            run_id,
            delivery,
            retry,
        } = recorded
        else {
            tracing::info!(
                job_id = %redact_log_text(&run.job_id, secrets),
                status = %run.status,
                "cron job was deleted, paused, or superseded while in flight; skipping run persistence"
            );
            return Ok(None);
        };
        run.id = run_id;
        self.log_retry_settlement(&job, &retry);
        match delivery {
            Some(Ok(true)) => tracing::debug!(
                job_id = %redact_log_text(&run.job_id, secrets),
                run_id = %run.id,
                "cron run delivery enqueued"
            ),
            Some(Ok(false)) => tracing::debug!(
                job_id = %redact_log_text(&run.job_id, secrets),
                run_id = %run.id,
                "cron run delivery already queued"
            ),
            Some(Err(error)) => tracing::warn!(
                job_id = %redact_log_text(&run.job_id, secrets),
                run_id = %run.id,
                error = %redact_log_text(&error.to_string(), secrets),
                "cron run delivery enqueue failed"
            ),
            None => {}
        }

        let finished = serde_json::json!({
            "event": "cron_run_finished",
            "run_id": run.id,
            "job_id": redact_log_text(&run.job_id, secrets),
            "status": &run.status,
            "summary": &run.summary,
            "finished_at": run.finished_at.map(format_time),
        });
        tracing::info!(event = %finished, "cron job dispatch finished");
        Ok(Some(run))
    }

    /// Report how a recorded run left the automatic re-run ladder of its job.
    fn log_retry_settlement(&self, job: &CronJobRecord, retry: &RetrySettlement) {
        let secrets = self.secrets.as_ref();
        let job_id = redact_log_text(&job.id, secrets);
        let job_name = redact_log_text(&job.name, secrets);
        match retry {
            RetrySettlement::Parked(retry) => tracing::info!(
                job_id = %job_id,
                job_name = %job_name,
                attempt = retry.attempt,
                rungs = RETRY_DELAYS_SECONDS.len(),
                delay_secs = retry.delay.whole_seconds(),
                retry_at = %format_time(retry.at),
                "model unreachable with zero completed model calls; automatic re-run scheduled"
            ),
            RetrySettlement::Exhausted {
                attempts,
                natural_next,
            } => tracing::warn!(
                job_id = %job_id,
                job_name = %job_name,
                attempts,
                next_run_at = %format_time(*natural_next),
                "model unreachable after the automatic re-runs; waiting for the scheduled occurrence"
            ),
            RetrySettlement::Superseded => tracing::debug!(
                job_id = %job_id,
                "cron job changed while it ran; the automatic re-run was not parked"
            ),
            RetrySettlement::Refused(error) => tracing::warn!(
                job_id = %job_id,
                error = %self.sanitize_summary(&error.to_string()),
                "the automatic re-run could not be settled; the scheduled occurrence stands"
            ),
            RetrySettlement::Reset => {}
        }
    }
}

/// How a recorded run left the automatic re-run ladder of its job.
#[derive(Debug)]
enum RetrySettlement {
    /// No re-run is parked: the run got past the transient gate, the ladder
    /// does not apply to it, or its next rung comes no later than the
    /// schedule's own next occurrence.
    Reset,
    /// Every rung of this occurrence was used, so the failure is reported and
    /// the job waits for its own next occurrence at `natural_next`.
    Exhausted {
        /// Re-runs that were scheduled before the ladder ran out.
        attempts: usize,
        /// The schedule's own next occurrence the job waits for.
        natural_next: OffsetDateTime,
    },
    /// The job's occurrence was pulled ahead to the next rung, and that rung is
    /// persisted so a scheduler that restarts resumes the ladder after it.
    Parked(PlannedRetry),
    /// A rung was planned but the job changed while it ran, so the attempt was
    /// not parked and the scheduled occurrence stands. Any ladder row already
    /// owned by a newer claim is left untouched.
    Superseded,
    /// The store refused the ladder, so no re-run is parked and the scheduled
    /// occurrence stands. Any ladder row already stored is left with its owner.
    Refused(HermesError),
}

/// Settle the automatic re-run ladder for a scheduled run whose claim is
/// still current.
///
/// A run that got past the transient gate, whether it succeeded or failed for
/// a reason the executor did not classify as a transient outage with no
/// completed model call, resets the ladder. A transient outage parks the next
/// rung when that comes before the occurrence the claim already wrote.
fn settle_unreachable_retry(
    store: &StateStore,
    ladder: UnreachableRetryLadder,
    job: &CronJobRecord,
    claim: ClaimedOccurrence,
    failed_turn: Option<&FailedTurnError>,
    settled_at: OffsetDateTime,
) -> RetrySettlement {
    if !failed_turn.is_some_and(is_model_unreachable_failure) {
        return reset_unreachable_retry(store, &job.id);
    }
    // The attempt parked earlier continues the ladder only when this fire is
    // that parked re-run itself. A job whose schedule, pause state, or
    // occurrence changed underneath a parked re-run starts over at the first
    // rung, so an attempt never leaks into an occurrence it was not planned
    // for. A store that cannot answer parks nothing.
    let parked = match store.load_cron_unreachable_retry(&job.id) {
        Ok(Some(record)) => UnreachableRetryState::from_record(&record),
        Ok(None) => None,
        Err(error) => {
            drop_parked_retry(store, &job.id);
            return RetrySettlement::Refused(error);
        }
    };
    let parked = parked.filter(|state| state.parks(claim.scheduled_at));
    match ladder.plan(job.enabled, parked.as_ref(), claim.natural_next, settled_at) {
        RetryPlan::Scheduled(retry) => {
            park_unreachable_retry(store, &job.id, claim, retry, settled_at)
        }
        RetryPlan::Exhausted { attempts } => match clear_parked_retry(store, &job.id) {
            Ok(()) => RetrySettlement::Exhausted {
                attempts,
                natural_next: claim.natural_next,
            },
            Err(error) => RetrySettlement::Refused(error),
        },
        RetryPlan::Skipped => reset_unreachable_retry(store, &job.id),
    }
}

/// Park the next rung of the automatic re-run ladder for a job.
///
/// The schedule pull and the parked attempt row are one SQLite transaction, so
/// a failed save or a crash between the two writes can never leave the
/// occurrence pulled ahead without the durable attempt that resumes the ladder.
/// The pull only lands while the job is still enabled and still points at the
/// occurrence its claim wrote. A refusal lands neither write and leaves any
/// existing ladder row untouched: it may belong to a newer claim that already
/// took the job, and this stale attempt must not delete it.
fn park_unreachable_retry(
    store: &StateStore,
    job_id: &str,
    claim: ClaimedOccurrence,
    retry: PlannedRetry,
    settled_at: OffsetDateTime,
) -> RetrySettlement {
    let record = CronUnreachableRetryRecord {
        job_id: job_id.to_owned(),
        attempt: i64::try_from(retry.attempt).unwrap_or(i64::MAX),
        next_retry_at: Some(retry.at),
        natural_next_run_at: Some(claim.natural_next),
        updated_at: settled_at,
    };
    match store.park_cron_unreachable_retry(job_id, claim.natural_next, retry.at, &record) {
        Ok(true) => RetrySettlement::Parked(retry),
        // The job changed while it ran: the transaction wrote neither table.
        // Leave any existing row alone; a newer claim may own it.
        Ok(false) => RetrySettlement::Superseded,
        // The transaction rolled back cleanly. Existing durable ladder state
        // belongs to whoever last wrote it, not to this refused attempt.
        Err(error) => RetrySettlement::Refused(error),
    }
}

/// Reset the automatic re-run ladder of a job.
fn reset_unreachable_retry(store: &StateStore, job_id: &str) -> RetrySettlement {
    clear_parked_retry(store, job_id)
        .map_or_else(RetrySettlement::Refused, |()| RetrySettlement::Reset)
}

/// Drop whatever re-run `job_id` has parked.
fn clear_parked_retry(store: &StateStore, job_id: &str) -> Result<(), HermesError> {
    store.clear_cron_unreachable_retry(job_id)?;
    Ok(())
}

/// Drop whatever re-run `job_id` has parked after a failure that already
/// carries its own error.
///
/// A row this best-effort clear leaves behind is harmless: a later fire only
/// continues the ladder when it is the parked re-run the row names.
fn drop_parked_retry(store: &StateStore, job_id: &str) {
    let _ = clear_parked_retry(store, job_id);
}

struct ReadyJob {
    job: CronJobRecord,
    expression: CronExpr,
    scheduled_at: OffsetDateTime,
}

/// A claimed scheduled occurrence: the generation token that proves the claim,
/// the occurrence the claim consumed, and the job's own next occurrence that
/// the claim already wrote.
#[derive(Debug, Clone, Copy)]
struct ClaimedOccurrence {
    generation: i64,
    scheduled_at: OffsetDateTime,
    natural_next: OffsetDateTime,
}

enum ClaimOutcome {
    Claimed(ClaimedOccurrence),
    Done(Option<CronRunRecord>),
}

/// Outcome of the delete-serialized post-execution critical section.
enum PostExecutionOutcome {
    /// The job was deleted, paused, or superseded while in flight, so
    /// neither a run nor a delivery was recorded.
    Skipped,
    /// The run was persisted with `run_id`; `delivery` holds the enqueue
    /// outcome when the job was eligible for an outbound delivery and
    /// `None` otherwise. `retry` says how the automatic re-run ladder was
    /// left for the job.
    Persisted {
        run_id: i64,
        delivery: Option<HermesResult<bool>>,
        retry: RetrySettlement,
    },
}

struct DueScan {
    ready: Vec<ReadyJob>,
    failed_schedules: Vec<CronRunRecord>,
}

struct InFlightJobGuard {
    in_flight: Arc<Mutex<HashSet<String>>>,
    job_id: String,
}

impl InFlightJobGuard {
    fn try_acquire(in_flight: &Arc<Mutex<HashSet<String>>>, job_id: &str) -> Option<Self> {
        let mut active = lock_mutex(in_flight);
        if active.insert(job_id.to_owned()) {
            Some(Self {
                in_flight: Arc::clone(in_flight),
                job_id: job_id.to_owned(),
            })
        } else {
            None
        }
    }
}

impl Drop for InFlightJobGuard {
    fn drop(&mut self) {
        lock_mutex(&self.in_flight).remove(&self.job_id);
    }
}

fn lock_mutex<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

async fn run_blocking_store<T, F>(store: &Arc<StateStore>, operation: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce(&StateStore) -> HermesResult<T> + Send + 'static,
{
    let store = Arc::clone(store);
    tokio::task::spawn_blocking(move || operation(&store))
        .await
        .map_err(|error| {
            if error.is_cancelled() {
                HermesError::Cancelled(format!("cron storage task cancelled: {error}"))
            } else {
                HermesError::Storage(format!("cron storage task failed: {error}"))
            }
        })?
}

/// Build one durable delivery for a completed run, or `None` when the job
/// has no non-empty `platform` and `target` pair.
///
/// The `replay_marker` is deterministic (`cron:{job_id}:{run_id}`) so replays
/// deduplicate on the queue. The item is enqueued inside the blocking
/// record-and-deliver critical section in `execute_and_record` (it performs
/// file I/O under a process-local queue lock); enqueue failures are logged
/// with `secrets`-redacted errors and never fail the recorded run.
fn build_run_delivery(job: &CronJobRecord, run: &CronRunRecord) -> Option<DeliveryItem> {
    let platform = job.platform.trim();
    if platform.is_empty() {
        return None;
    }
    let target = job
        .target
        .as_deref()
        .map(str::trim)
        .filter(|target| !target.is_empty())?;
    let created_at_epoch_secs = run
        .finished_at
        .unwrap_or_else(OffsetDateTime::now_utc)
        .unix_timestamp();
    if run.summary.trim().is_empty() {
        return None;
    }
    let item = DeliveryItem::new_run_delivery(
        job.id.clone(),
        run.id.to_string(),
        platform.to_owned(),
        target.to_owned(),
        run.summary.clone(),
        format!("cron:{}:{}", job.id, run.id),
        created_at_epoch_secs,
    )
    .with_presentation(DeliveryPresentation::Notice);
    // A failed or error run is a terminal outcome too: its one notice is the
    // run's whole outbound delivery, so a successful redelivery must be able
    // to settle the run instead of leaving the obligation forever open.
    Some(
        if matches!(run.status.as_str(), "success" | "failed" | "error") {
            item.with_complete_run_delivery()
        } else {
            item
        },
    )
}

/// Maximum late-only start spread for a cron occurrence (one hour).
pub const MAX_CRON_SPREAD_SECS: i64 = 3600;

/// Opt-in deterministic delay applied to a job's nominal cron slot.
///
/// The spread affects only due-time filtering; it does not replace `next_run_at`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronSpreadConfig {
    /// Maximum delay in seconds, inclusive.
    max_spread_secs: i64,
    /// Stable salt used to derive each job's delay.
    salt: String,
}

impl CronSpreadConfig {
    /// Construct a validated spread configuration.
    ///
    /// `max_spread_secs` must be within `0..=MAX_CRON_SPREAD_SECS`; zero
    /// disables spreading.
    pub fn new(max_spread_secs: i64, salt: impl Into<String>) -> HermesResult<Self> {
        validate_cron_spread_secs(max_spread_secs)?;
        Ok(Self {
            max_spread_secs,
            salt: salt.into(),
        })
    }

    /// Return the maximum delay in seconds, inclusive.
    ///
    /// A zero value disables spreading.
    #[must_use]
    pub const fn max_spread_secs(&self) -> i64 {
        self.max_spread_secs
    }

    /// Return the stable salt used to derive each job's delay.
    #[must_use]
    pub fn salt(&self) -> &str {
        &self.salt
    }
}

/// Validate an opt-in per-job start spread in seconds.
///
/// Zero disables spreading. Values outside `0..=MAX_CRON_SPREAD_SECS` are
/// rejected rather than clamped.
pub fn validate_cron_spread_secs(max_spread_secs: i64) -> HermesResult<()> {
    if (0..=MAX_CRON_SPREAD_SECS).contains(&max_spread_secs) {
        Ok(())
    } else {
        Err(invalid_cron_spread_secs(max_spread_secs))
    }
}

/// Return a deterministic late-only offset for one job's nominal cron slot.
///
/// The result is in `0..=max_spread_secs` and depends only on the normalized
/// salt, job ID, and UTC slot identity, so recreating process state does not
/// change it. A zero spread always returns zero.
pub fn cron_spread_offset_secs(
    job_id: &str,
    nominal_slot: OffsetDateTime,
    max_spread_secs: i64,
    salt: &str,
) -> HermesResult<u64> {
    validate_cron_spread_secs(max_spread_secs)?;
    if max_spread_secs == 0 {
        return Ok(0);
    }
    let bucket_count = u64::try_from(max_spread_secs)
        .ok()
        .and_then(|bound| bound.checked_add(1))
        .ok_or_else(|| invalid_cron_spread_secs(max_spread_secs))?;
    Ok(cron_spread_hash(job_id, nominal_slot, salt) % bucket_count)
}

/// Return the effective due instant without changing the nominal cron slot.
///
/// This is the nominal slot plus [`cron_spread_offset_secs`]. Timestamp or
/// duration overflow is returned as a validation error.
pub fn effective_due_at(
    nominal_slot: OffsetDateTime,
    job_id: &str,
    max_spread_secs: i64,
    salt: &str,
) -> HermesResult<OffsetDateTime> {
    let offset = cron_spread_offset_secs(job_id, nominal_slot, max_spread_secs, salt)?;
    let delay = TimeDuration::try_from(Duration::from_secs(offset))
        .map_err(|error| HermesError::Validation(format!("invalid cron spread delay: {error}")))?;
    nominal_slot.checked_add(delay).ok_or_else(|| {
        HermesError::Validation("effective cron due time exceeds the timestamp range".to_owned())
    })
}

fn is_due_with_spread(
    job: &CronJobRecord,
    now: OffsetDateTime,
    spread: Option<&CronSpreadConfig>,
) -> HermesResult<bool> {
    let Some(nominal_slot) = job.next_run_at else {
        return Ok(false);
    };
    if !job.enabled || nominal_slot > now {
        return Ok(false);
    }
    match spread {
        Some(spread) => Ok(effective_due_at(
            nominal_slot,
            &job.id,
            spread.max_spread_secs(),
            spread.salt(),
        )? <= now),
        None => Ok(true),
    }
}

fn invalid_cron_spread_secs(max_spread_secs: i64) -> HermesError {
    HermesError::Validation(format!(
        "cron spread must be between 0 and {MAX_CRON_SPREAD_SECS} seconds, got {max_spread_secs}"
    ))
}

fn normalize_spread_salt(mut salt: &str) -> &str {
    loop {
        let trimmed = salt.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        if trimmed == salt {
            return salt;
        }
        salt = trimmed;
    }
}

fn cron_spread_hash(job_id: &str, nominal_slot: OffsetDateTime, salt: &str) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const SEPARATOR: &[u8] = b"\x1f";
    const COLON: &[u8] = b":";

    let salt = normalize_spread_salt(salt);
    let mut seconds_buffer = [0_u8; 20];
    let mut nanoseconds_buffer = [0_u8; 9];
    let seconds = format_i64_stack(nominal_slot.unix_timestamp(), &mut seconds_buffer);
    let nanoseconds = format_nanoseconds_stack(nominal_slot.nanosecond(), &mut nanoseconds_buffer);
    let mut hash = FNV_OFFSET_BASIS;
    for bytes in [
        salt.as_bytes(),
        SEPARATOR,
        job_id.as_bytes(),
        SEPARATOR,
        seconds,
        COLON,
        nanoseconds,
    ] {
        hash = fnv1a_update(hash, bytes);
    }
    hash
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    for byte in bytes {
        hash = (hash ^ u64::from(*byte)).wrapping_mul(FNV_PRIME);
    }
    hash
}

fn format_i64_stack(value: i64, buffer: &mut [u8; 20]) -> &[u8] {
    let negative = value < 0;
    let mut magnitude = value.unsigned_abs();
    let mut cursor = buffer.len();
    loop {
        cursor -= 1;
        buffer[cursor] = b'0' + u8::try_from(magnitude % 10).unwrap_or(0);
        magnitude /= 10;
        if magnitude == 0 {
            break;
        }
    }
    if negative {
        cursor -= 1;
        buffer[cursor] = b'-';
    }
    &buffer[cursor..]
}

fn format_nanoseconds_stack(value: u32, buffer: &mut [u8; 9]) -> &[u8] {
    let mut magnitude = value;
    for digit in buffer.iter_mut().rev() {
        *digit = b'0' + u8::try_from(magnitude % 10).unwrap_or(0);
        magnitude /= 10;
    }
    buffer
}

fn evaluate_occurrence(
    expression: &CronExpr,
    scheduled_at: OffsetDateTime,
    reference_now: OffsetDateTime,
) -> Result<(OffsetDateTime, bool), String> {
    let next_run_at = expression
        .next_after(reference_now)
        .ok_or_else(|| format!("stored cron schedule has no occurrence after {reference_now}"))?;
    let following = expression.next_after(scheduled_at);
    // An occurrence that falls in the current minute is not stale. Comparing
    // against the minute floor rather than `now` keeps the current slot due
    // even when the poll runs at second 30, so `MissedRunPolicy::Skip` cannot
    // silently drop the only occurrence for this minute. Checking the floor
    // itself, rather than only the first occurrence after `scheduled_at`, also
    // keeps the current slot when a dense schedule accumulated a multi-minute
    // backlog between those two instants.
    let current_minute = start_of_minute(reference_now);
    let current_slot_due = expression.matches(current_minute);
    let missed = !current_slot_due && following.is_none_or(|following| following < current_minute);
    Ok((next_run_at, missed))
}

/// Floor one timestamp to its minute, preserving the UTC offset.
fn start_of_minute(value: OffsetDateTime) -> OffsetDateTime {
    value
        .replace_second(0)
        .and_then(|value| value.replace_nanosecond(0))
        .unwrap_or(value)
}

fn advance_time(base: OffsetDateTime, elapsed: Duration) -> OffsetDateTime {
    TimeDuration::try_from(elapsed)
        .ok()
        .and_then(|delta| base.checked_add(delta))
        .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc())
}

fn format_time(value: OffsetDateTime) -> String {
    value.format(&Rfc3339).unwrap_or_else(|_| value.to_string())
}

/// Redact and bound one cron run summary, keeping framed run documents readable.
fn sanitize_summary(raw: &str, secrets: Option<&SecretScope>) -> String {
    sanitize_framed_run_document(raw, secrets).unwrap_or_else(|| {
        sanitize_redacted_text(
            raw,
            secrets,
            MAX_CRON_SUMMARY_BYTES,
            MAX_CRON_SUMMARY_PRE_REDACT_BYTES,
        )
    })
}

/// Return the lookahead needed to keep the longest scoped secret whole across
/// a pre-redaction bound, with the built-in-shape floor and a memory-safe cap.
fn redaction_lookahead(secrets: Option<&SecretScope>) -> usize {
    secrets
        .map_or(0, SecretScope::max_secret_len)
        .clamp(MIN_SECRET_LOOKAHEAD_BYTES, MAX_SECRET_LOOKAHEAD_BYTES)
}

/// Strip control, bidi, and invisible characters while collecting at most
/// `max_bytes` visible bytes. Returns the cleaned prefix and whether more
/// visible input remained beyond it.
fn collect_visible_text(raw: &str, max_bytes: usize) -> (String, bool) {
    let mut cleaned = String::with_capacity(raw.len().min(max_bytes));
    for character in raw.chars() {
        let mapped = match character {
            '\r' | '\n' | '\t' => ' ',
            other if other.is_control() || is_forbidden_format_char(other) => continue,
            other => other,
        };
        if cleaned.len() + mapped.len_utf8() > max_bytes {
            return (cleaned, true);
        }
        cleaned.push(mapped);
    }
    (cleaned, false)
}

/// Redact, strip controls/invisibles, and redact again before applying the
/// final cap.
///
/// The cleanup is performed before the final truncation so leading controls
/// cannot consume the output budget. When the raw or visible input had to be
/// bounded, the trailing lookahead-sized suffix is discarded so a credential
/// straddling the pre-redaction cliff can never reach the returned string.
/// If a scoped secret is longer than the bounded lookahead and the input was
/// truncated, the result fails closed because no whole-secret window fits.
pub(crate) fn sanitize_redacted_text(
    raw: &str,
    secrets: Option<&SecretScope>,
    final_cap: usize,
    pre_redact_cap: usize,
) -> String {
    let max_secret_len = secrets.map_or(0, SecretScope::max_secret_len);
    let lookahead = redaction_lookahead(secrets);
    let effective_pre_cap = pre_redact_cap.max(final_cap.saturating_add(lookahead));
    let scan_cap = effective_pre_cap.max(MAX_REDACTION_RAW_SCAN_BYTES);
    let raw_truncated = raw.len() > scan_cap;
    let raw_prefix = truncate_char_boundary(raw, scan_cap);
    // Pass 1 catches credentials whose own body contains characters that the
    // cleanup would otherwise normalize away.
    let pre_redacted = Redactor::redact_text(raw_prefix, secrets);
    let (cleaned, clean_truncated) =
        collect_visible_text(&pre_redacted, final_cap.saturating_add(lookahead));
    if (raw_truncated || clean_truncated) && max_secret_len > lookahead {
        // The longest scoped secret cannot fit inside the lookahead window, so
        // a truncated prefix could contain an unredactable secret fragment.
        return truncate_char_boundary("[REDACTED]", final_cap).to_owned();
    }
    // Pass 2 catches credentials that only became contiguous after cleanup.
    // It sees the whole collected prefix so a credential starting before the
    // safe region is redacted even when its tail crosses into the lookahead.
    let redacted = Redactor::redact_text(&cleaned, secrets);
    let output_cap = if raw_truncated || clean_truncated {
        // A partially collected credential can only be a trailing prefix, so
        // discard the lookahead-sized suffix after redaction as well.
        final_cap.min(redacted.len().saturating_sub(lookahead))
    } else {
        final_cap
    };
    truncate_char_boundary(&redacted, output_cap).to_owned()
}

/// Truncate `value` to at most `max_bytes` without splitting a UTF-8 character.
pub(crate) fn truncate_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(value.len());
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Whether `character` is a Unicode bidi control or line-separator formatting
/// character that can visually reorder or split routing and log text.
pub(crate) fn is_forbidden_format_char(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{2029}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

/// Validate that a platform label uses only a safe identifier character set:
/// ASCII letters and digits plus `-`, `_`, and `.`, without `..`.
pub fn validate_platform_charset(label: &str, platform: &str) -> HermesResult<()> {
    let unsafe_character = platform.chars().any(|character| {
        !character.is_ascii_alphanumeric() && !matches!(character, '-' | '_' | '.')
    });
    if unsafe_character || platform.contains("..") {
        return Err(HermesError::Validation(format!(
            "{label} platform must contain only ASCII letters, digits, '-', '_', and '.', and must \
             not contain '..'"
        )));
    }
    Ok(())
}

/// Validate that a delivery target has no control or Unicode formatting
/// characters and no path-traversal sequences.
///
/// Common routing targets such as Slack channel IDs (`C123`), Telegram chat IDs
/// (`-100123`), Matrix room IDs (`!room:server.org`), and email-like or chat
/// identifiers intentionally remain valid.
pub fn validate_target_format(label: &str, target: &str) -> HermesResult<()> {
    if target
        .chars()
        .any(|character| character.is_control() || is_forbidden_format_char(character))
    {
        return Err(HermesError::Validation(format!(
            "{label} target must not contain control or Unicode formatting characters"
        )));
    }
    if target.split(['/', '\\']).any(|segment| segment == "..") {
        return Err(HermesError::Validation(format!(
            "{label} target must not contain path traversal sequences"
        )));
    }
    Ok(())
}

/// Reject prompt text carrying non-whitespace control characters or Unicode
/// bidi formatting characters while permitting ordinary `\t`, `\n`, and `\r`.
pub(crate) fn validate_prompt_text(prompt: &str) -> HermesResult<()> {
    let forbidden_control = prompt.chars().any(|character| {
        matches!(
            character,
            '\u{0000}'..='\u{0008}'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{000e}'..='\u{001f}'
                | '\u{007f}'
                | '\u{0080}'..='\u{009f}'
        )
    });
    if forbidden_control {
        return Err(HermesError::Validation(
            "cron job prompt must not contain control characters".to_owned(),
        ));
    }
    if prompt.chars().any(is_forbidden_format_char) {
        return Err(HermesError::Validation(
            "cron job prompt must not contain Unicode bidi or formatting characters".to_owned(),
        ));
    }
    Ok(())
}

/// Redact `text` for structured tracing fields and strip control or Unicode
/// bidi/line-separator characters (`\r`, `\n`, tabs, other non-printables, and
/// bidi overrides) so secrets never reach logs and log-injection payloads
/// cannot forge or reorder log lines. Input is capped before redaction so an
/// oversized field cannot exhaust CPU or memory.
fn redact_log_text(text: &str, secrets: Option<&SecretScope>) -> String {
    sanitize_redacted_text(
        text,
        secrets,
        MAX_CRON_LOG_TEXT_BYTES,
        MAX_CRON_SUMMARY_PRE_REDACT_BYTES,
    )
}

#[derive(Default)]
struct DispatchOutcome {
    started: usize,
    failed_schedules: usize,
    deferred: bool,
}

fn log_completed_job(
    completed: Option<Result<HermesResult<Option<CronRunRecord>>, JoinError>>,
    secrets: Option<&SecretScope>,
) {
    match completed {
        Some(Err(error)) => tracing::warn!(
            error = %redact_log_text(&error.to_string(), secrets),
            "cron job task panicked"
        ),
        Some(Ok(Err(error))) => tracing::warn!(
            error = %redact_log_text(&error.to_string(), secrets),
            "cron job failed while persisting outcome"
        ),
        Some(Ok(Ok(_))) | None => {}
    }
}

async fn drain_running_jobs(
    running_jobs: &mut JoinSet<HermesResult<Option<CronRunRecord>>>,
    drain_grace: Duration,
    secrets: Option<&SecretScope>,
) {
    if running_jobs.is_empty() {
        return;
    }
    let deadline = tokio::time::Instant::now().checked_add(drain_grace);
    while !running_jobs.is_empty() {
        let next = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, running_jobs.join_next())
                .await
                .ok(),
            None => Some(running_jobs.join_next().await),
        };
        match next {
            Some(completed @ Some(_)) => log_completed_job(completed, secrets),
            Some(None) => break,
            None => {
                tracing::warn!(
                    remaining = running_jobs.len(),
                    "aborting cron jobs still running after shutdown drain grace"
                );
                running_jobs.abort_all();
                while running_jobs.join_next().await.is_some() {}
                break;
            }
        }
    }
}

type ExecutionFuture<'a> =
    Pin<Box<dyn Future<Output = HermesResult<Option<CronRunRecord>>> + Send + 'a>>;

fn shutdown_requested(shutdown: Option<&watch::Receiver<bool>>) -> bool {
    shutdown.is_some_and(|receiver| *receiver.borrow() || receiver.has_changed().is_err())
}

/// Clamp a scheduler poll interval into `MIN_POLL_INTERVAL..=MAX_POLL_INTERVAL`
/// so poll sleeps can never overflow or silently halt the loop.
fn clamp_poll_interval(poll_interval: Duration) -> Duration {
    poll_interval.clamp(MIN_POLL_INTERVAL, MAX_POLL_INTERVAL)
}

/// Compute the next poll deadline for `wait` without ever yielding `None`.
///
/// A `checked_add` overflow (only possible with a near-`Duration::MAX` wait,
/// which callers clamp anyway) falls back to one second in the future so the
/// poll loop can never silently halt on `std::future::pending()`.
fn poll_deadline(wait: Duration) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    now.checked_add(wait)
        .or_else(|| now.checked_add(Duration::from_secs(1)))
        .unwrap_or(now)
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() || shutdown.has_changed().is_err() {
        return;
    }
    let _ = shutdown.wait_for(|requested| *requested).await;
}

/// Poll at most `max_active` futures concurrently while preserving input order.
///
/// Unlike an unbounded `join_all` (which re-polls all `N` futures on every wakeup,
/// `O(N^2)`), waiting futures stay unpinned in a `VecDeque` until a slot opens in
/// the active window of size `<= max_active.max(1)`. This supports borrowed
/// non-`'static` futures (such as `&dyn JobExecutor`) without extra dependencies.
async fn run_bounded<F>(futures: Vec<F>, max_active: usize) -> Vec<F::Output>
where
    F: Future,
{
    let total = futures.len();
    let window = max_active.max(1).min(total);
    let mut pending: VecDeque<(usize, F)> = futures.into_iter().enumerate().collect();
    let mut active: Vec<(usize, Pin<Box<F>>)> = Vec::with_capacity(window);
    let mut completed = Vec::with_capacity(total);

    let mut ordered = poll_fn(move |context| {
        while active.len() < window {
            let Some((index, future)) = pending.pop_front() else {
                break;
            };
            active.push((index, Box::pin(future)));
        }

        let mut index = 0_usize;
        while index < active.len() {
            match active[index].1.as_mut().poll(context) {
                Poll::Ready(output) => {
                    let (slot, _) = active.swap_remove(index);
                    completed.push((slot, output));
                    if let Some((next_slot, next_future)) = pending.pop_front() {
                        active.push((next_slot, Box::pin(next_future)));
                    }
                }
                Poll::Pending => index += 1,
            }
        }

        if active.is_empty() {
            Poll::Ready(std::mem::take(&mut completed))
        } else {
            Poll::Pending
        }
    })
    .await;

    ordered.sort_unstable_by_key(|(index, _)| *index);
    ordered.into_iter().map(|(_, output)| output).collect()
}

fn duplicate_run(run: &CronRunRecord) -> CronRunRecord {
    CronRunRecord {
        id: run.id,
        job_id: run.job_id.clone(),
        started_at: run.started_at,
        finished_at: run.finished_at,
        status: run.status.clone(),
        summary: run.summary.clone(),
    }
}

fn duplicate_job(job: &CronJobRecord) -> CronJobRecord {
    CronJobRecord {
        id: job.id.clone(),
        name: job.name.clone(),
        schedule: job.schedule.clone(),
        prompt: job.prompt.clone(),
        platform: job.platform.clone(),
        target: job.target.clone(),
        enabled: job.enabled,
        next_run_at: job.next_run_at,
        last_run_at: job.last_run_at,
        last_status: job.last_status.clone(),
        created_at: job.created_at,
    }
}

/// Length frame the run-document writer stamps above the prompt.
const RUN_PROMPT_FRAME: &str = "**Prompt Characters:** ";
/// Length frame the run-document writer stamps above the response.
const RUN_RESPONSE_FRAME: &str = "**Response Characters:** ";
/// Heading that opens the stored prompt.
const RUN_PROMPT_HEADING: &str = "## Prompt\n\n";
/// Heading that opens the stored response.
const RUN_RESPONSE_HEADING: &str = "## Response\n\n";
/// Blank line between the prompt body and the response frame.
const RUN_PROMPT_SEPARATOR: &str = "\n\n";
/// Newline that terminates the stored response.
const RUN_RESPONSE_TERMINATOR: &str = "\n";

/// One intact pair of length frames in a cron run document.
struct RunDocumentFrames {
    /// Offset where the prompt frame line starts.
    prompt_frame_start: usize,
    /// Offset just past the prompt frame and its heading, where the prompt body starts.
    prompt_body_start: usize,
    /// Offset just past the prompt body, where the separator before the response frame starts.
    prompt_body_end: usize,
    /// Offset just past the response frame and its heading, where the response body starts.
    response_body_start: usize,
    /// Offset where the response body ends, where the terminator starts.
    response_body_end: usize,
    /// The prompt frame's original stamp, as written.
    prompt_stamp: String,
    /// The response frame's original stamp, as written.
    response_stamp: String,
}

/// Mask a cron run document part by part, recounting its length frames.
///
/// The run-document writer stamps `**Prompt Characters:** N` and
/// `**Response Characters:** N` above the `## Prompt` and `## Response`
/// headings. Masking changes lengths, so frames stamped before it no longer
/// fit and [`archive_answer`](crate::dst_schedule::archive_answer) would find
/// no answer. Text without intact frames is masked as a whole.
pub fn redact_run_document(document: &str, redact: impl Fn(&str) -> String) -> String {
    let Some(frames) = run_document_frames(document) else {
        return redact(document);
    };
    let title = redact(&document[..frames.prompt_frame_start]);
    let prompt = redact(&document[frames.prompt_body_start..frames.prompt_body_end]);
    let response = redact(&document[frames.response_body_start..frames.response_body_end]);
    let whole = redact(document);
    let original = frame_run_document(
        &title,
        &prompt,
        &response,
        &frames.prompt_stamp,
        &frames.response_stamp,
    );
    if whole != original {
        // A secret spans two parts (a private key cut by the prompt's end).
        return whole;
    }
    let prompt_stamp = prompt.len().to_string();
    let response_stamp = response.len().to_string();
    frame_run_document(&title, &prompt, &response, &prompt_stamp, &response_stamp)
}

/// Redact a framed run document before it is persisted as a run summary.
///
/// The document is masked part by part, then every part is cleaned and bounded
/// with the same rules a summary gets, and its length frames are recounted so
/// [`archive_answer`](crate::dst_schedule::archive_answer) still reads the
/// response. `None` means the caller must fall back to masking the whole text.
fn sanitize_framed_run_document(document: &str, secrets: Option<&SecretScope>) -> Option<String> {
    run_document_frames(document)?;
    if document.len() > MAX_CRON_SUMMARY_PRE_REDACT_BYTES {
        return None;
    }
    let redacted = redact_run_document(document, |part| Redactor::redact_text(part, secrets));
    let frames = run_document_frames(&redacted)?;
    let title = sanitize_run_document_part(
        &redacted[..frames.prompt_frame_start],
        secrets,
        MAX_CRON_SUMMARY_BYTES,
    );
    let prompt = sanitize_run_document_part(
        &redacted[frames.prompt_body_start..frames.prompt_body_end],
        secrets,
        MAX_CRON_SUMMARY_BYTES,
    );
    let response = sanitize_run_document_part(
        &redacted[frames.response_body_start..frames.response_body_end],
        secrets,
        MAX_CRON_SUMMARY_BYTES,
    );
    let rebuilt = frame_run_document(
        &title,
        &prompt,
        &response,
        &prompt.len().to_string(),
        &response.len().to_string(),
    );
    (rebuilt.len() <= MAX_CRON_SUMMARY_BYTES && run_document_frames(&rebuilt).is_some())
        .then_some(rebuilt)
}

/// Redact one run-document part, keeping newlines so its frames stay readable.
fn sanitize_run_document_part(
    raw: &str,
    secrets: Option<&SecretScope>,
    max_bytes: usize,
) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_bytes));
    for character in raw.chars() {
        let mapped = match character {
            '\r' | '\t' => ' ',
            '\n' => '\n',
            other if other.is_control() || is_forbidden_format_char(other) => continue,
            other => other,
        };
        if cleaned.len() + mapped.len_utf8() > max_bytes {
            break;
        }
        cleaned.push(mapped);
    }
    let redacted = Redactor::redact_text(&cleaned, secrets);
    truncate_char_boundary(&redacted, max_bytes).to_owned()
}

/// Parse the intact length frames of a run document, or `None` when the writer
/// did not stamp them or a stamp no writer made.
fn run_document_frames(document: &str) -> Option<RunDocumentFrames> {
    let (prompt_frame_start, prompt_stamp, prompt_body_start) =
        find_length_frame(document, RUN_PROMPT_FRAME, RUN_PROMPT_HEADING)?;
    // The frame must name the document's first prompt heading, so a quoted stamp
    // inside the prompt can never become the boundary.
    let heading_start = prompt_body_start.checked_sub(RUN_PROMPT_HEADING.len())?;
    if document.find(RUN_PROMPT_HEADING) != Some(heading_start) {
        return None;
    }
    let prompt_length = prompt_stamp.parse::<usize>().ok()?;
    let prompt_body_end = prompt_body_start.checked_add(prompt_length)?;
    let response_frame_start = prompt_body_end.checked_add(RUN_PROMPT_SEPARATOR.len())?;
    let (response_stamp, response_body_start) = length_frame_at(
        document,
        response_frame_start,
        RUN_RESPONSE_FRAME,
        RUN_RESPONSE_HEADING,
    )?;
    let response_length = response_stamp.parse::<usize>().ok()?;
    let response_body_end = response_body_start.checked_add(response_length)?;
    let terminator_start = document.len().checked_sub(RUN_RESPONSE_TERMINATOR.len())?;
    if response_body_end != terminator_start
        || !document[terminator_start..].starts_with(RUN_RESPONSE_TERMINATOR)
    {
        return None;
    }
    Some(RunDocumentFrames {
        prompt_frame_start,
        prompt_body_start,
        prompt_body_end,
        response_body_start,
        response_body_end,
        prompt_stamp,
        response_stamp,
    })
}

/// Find a length frame that opens a line, followed by its heading.
fn find_length_frame(document: &str, frame: &str, heading: &str) -> Option<(usize, String, usize)> {
    let mut search_from = 0_usize;
    while let Some(found) = document[search_from..].find(frame) {
        let start = search_from + found;
        if start > 0 && !document[..start].ends_with('\n') {
            search_from = start + frame.len();
            continue;
        }
        if let Some((stamp, body_start)) = length_frame_at(document, start, frame, heading) {
            return Some((start, stamp, body_start));
        }
        search_from = start + frame.len();
    }
    None
}

/// Read a length frame anchored at `start`, followed by its heading.
fn length_frame_at(
    document: &str,
    start: usize,
    frame: &str,
    heading: &str,
) -> Option<(String, usize)> {
    let rest = document.get(start..)?.strip_prefix(frame)?;
    let digits_end = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits_end == 0 {
        return None;
    }
    let stamp = &rest[..digits_end];
    let after = rest[digits_end..].strip_prefix('\n')?;
    if !after.starts_with(heading) {
        return None;
    }
    Some((
        stamp.to_owned(),
        start + frame.len() + digits_end + 1 + heading.len(),
    ))
}

/// Rebuild a run document from its masked parts and the two length stamps.
fn frame_run_document(
    title: &str,
    prompt: &str,
    response: &str,
    prompt_stamp: &str,
    response_stamp: &str,
) -> String {
    format!(
        "{title}{RUN_PROMPT_FRAME}{prompt_stamp}\n{RUN_PROMPT_HEADING}{prompt}{RUN_PROMPT_SEPARATOR}{RUN_RESPONSE_FRAME}{response_stamp}\n{RUN_RESPONSE_HEADING}{response}{RUN_RESPONSE_TERMINATOR}"
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tempfile::tempdir;
    use time::{Date, Month, Time};
    use tokio::time::{sleep, timeout};
    use tracing_subscriber::util::SubscriberInitExt;

    use super::*;

    fn utc(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
        OffsetDateTime::new_utc(
            Date::from_calendar_date(year, Month::try_from(month).unwrap(), day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
        )
    }

    fn test_scheduler(
        max_concurrency: usize,
        policy: MissedRunPolicy,
    ) -> (Arc<CronScheduler>, Arc<StateStore>) {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler =
            Arc::new(CronScheduler::new(store.clone(), max_concurrency, policy).unwrap());
        (scheduler, store)
    }

    fn success_executor() -> impl JobExecutor {
        |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "completed".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        }
    }

    fn create_job(scheduler: &CronScheduler, name: &str, schedule: &str) -> CronJobRecord {
        scheduler
            .create_job(name, schedule, "do useful work", "test", None)
            .unwrap()
    }

    fn mark_due(store: &StateStore, id: &str, due_at: OffsetDateTime) {
        let mut job = store.get_cron_job(id).unwrap().unwrap();
        job.enabled = true;
        job.next_run_at = Some(due_at);
        store.upsert_cron_job(&job).unwrap();
    }

    /// Host recording every claimed run it was asked to wire.
    struct RecordingHost {
        calls: Mutex<Vec<(String, i64)>>,
    }

    impl RecordingHost {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                calls: Mutex::new(Vec::new()),
            })
        }

        fn calls(&self) -> Vec<(String, i64)> {
            lock_mutex(&self.calls).clone()
        }
    }

    impl CronSessionEventHost for RecordingHost {
        fn wire_claimed_run(&self, job: &CronJobRecord, generation: i64) {
            lock_mutex(&self.calls).push((job.id.clone(), generation));
        }
    }

    #[tokio::test]
    async fn a_claimed_scheduled_run_wires_session_events_and_a_manual_run_does_not() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let host = RecordingHost::new();
        let scheduler = Arc::new(
            CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_session_event_host(Arc::clone(&host) as Arc<dyn CronSessionEventHost>),
        );
        let job = create_job(&scheduler, "sessioned", "* * * * *");
        let now = utc(2026, 12, 26, 9, 0);
        mark_due(&store, &job.id, now);

        scheduler.tick_once(now, &success_executor()).await.unwrap();
        let calls = host.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, job.id);
        assert!(calls[0].1 > 0, "the claim generation rides the wiring");

        // A manual run has no owning execution: it wires nothing.
        scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(host.calls().len(), 1);
    }

    /// Host that unwinds instead of wiring, as a broken observer would.
    struct PanickingHost;

    impl CronSessionEventHost for PanickingHost {
        fn wire_claimed_run(&self, _job: &CronJobRecord, _generation: i64) {
            panic!("host exploded while wiring the claimed run");
        }
    }

    /// Executor that carries a session-event host with it, the production
    /// shape for a backend that resolves a gateway-owned session authority.
    struct ExecutorOwnedHost {
        calls: Mutex<Vec<(String, i64)>>,
    }

    impl ExecutorOwnedHost {
        fn new() -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<(String, i64)> {
            lock_mutex(&self.calls).clone()
        }
    }

    impl JobExecutor for ExecutorOwnedHost {
        fn execute(&self, _job: CronJobRecord) -> JobFuture<'_> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "completed".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        }

        fn session_event_host(&self) -> Option<&dyn CronSessionEventHost> {
            Some(self)
        }
    }

    impl CronSessionEventHost for ExecutorOwnedHost {
        fn wire_claimed_run(&self, job: &CronJobRecord, generation: i64) {
            lock_mutex(&self.calls).push((job.id.clone(), generation));
        }
    }

    #[tokio::test]
    async fn a_panicking_session_event_host_never_alters_the_scheduled_run() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_session_event_host(Arc::new(PanickingHost) as Arc<dyn CronSessionEventHost>),
        );
        let job = create_job(&scheduler, "panicky", "* * * * *");
        let now = utc(2026, 12, 26, 9, 0);
        mark_due(&store, &job.id, now);

        // The host unwinds inside the wiring call and is contained: the
        // scheduled run still executes and records its clean outcome.
        scheduler.tick_once(now, &success_executor()).await.unwrap();
        let runs = store.list_cron_runs(&job.id, 10).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "success");
    }

    #[tokio::test]
    async fn an_executor_owned_session_event_host_wires_claimed_runs_only() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let executor = Arc::new(ExecutorOwnedHost::new());
        // No explicit host: the scheduler consults the executor it dispatches
        // through, the production wiring path.
        let scheduler =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let job = create_job(&scheduler, "executor-owned", "* * * * *");
        let now = utc(2026, 12, 26, 9, 0);
        mark_due(&store, &job.id, now);

        scheduler.tick_once(now, &*executor).await.unwrap();
        let calls = executor.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, job.id);
        assert!(calls[0].1 > 0, "the claim generation rides the wiring");

        // A manual run has no owning execution: it wires nothing.
        scheduler
            .run_job_now(&job.id, now, &*executor)
            .await
            .unwrap();
        assert_eq!(executor.calls().len(), 1);
    }

    #[test]
    fn cron_spread_validation_rejects_negative_and_excessive_values() {
        for value in [0, 1, MAX_CRON_SPREAD_SECS] {
            assert!(validate_cron_spread_secs(value).is_ok());
        }
        for value in [i64::MIN, -1, MAX_CRON_SPREAD_SECS + 1, i64::MAX] {
            assert!(matches!(
                validate_cron_spread_secs(value),
                Err(HermesError::Validation(_))
            ));
            assert!(
                cron_spread_offset_secs("job", utc(2026, 12, 19, 9, 0), value, "salt").is_err()
            );
        }
    }

    #[test]
    fn cron_spread_hash_matches_exact_fnv1a_vectors() {
        let slot = utc(2026, 12, 19, 9, 0)
            .replace_nanosecond(123_456_789)
            .unwrap();
        assert_eq!(
            cron_spread_hash("job-a", slot, " \u{feff}stable salt\r\n"),
            0x4a7a_2c15_fdfe_acf7
        );

        let negative = OffsetDateTime::from_unix_timestamp(-1)
            .unwrap()
            .replace_nanosecond(42)
            .unwrap();
        assert_eq!(
            cron_spread_hash("negative", negative, "salt"),
            0xd259_04e5_204a_0678
        );
    }

    #[tokio::test]
    async fn overflowing_spread_job_does_not_block_healthy_tick_once() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = time::PrimitiveDateTime::MAX.assume_utc() - TimeDuration::seconds(120);
        let spread = CronSpreadConfig::new(MAX_CRON_SPREAD_SECS, "salt").unwrap();
        let overflow_id = (0..64)
            .map(|index| format!("overflow-{index}"))
            .find(|job_id| {
                cron_spread_offset_secs(job_id, now, MAX_CRON_SPREAD_SECS, "salt")
                    .is_ok_and(|offset| offset > 120)
            })
            .unwrap();
        let mut overflow = create_job(&scheduler, "overflow", "* * * * *");
        let original_overflow_id = overflow.id.clone();
        overflow.id = overflow_id;
        overflow.created_at = now - TimeDuration::minutes(2);
        overflow.next_run_at = Some(now);
        store.delete_cron_job(&original_overflow_id).unwrap();
        store.upsert_cron_job(&overflow).unwrap();
        let mut healthy = create_job(&scheduler, "healthy", "* * * * *");
        healthy.created_at = now - TimeDuration::seconds(MAX_CRON_SPREAD_SECS + 120);
        healthy.next_run_at = Some(now - TimeDuration::seconds(MAX_CRON_SPREAD_SECS + 60));
        store.upsert_cron_job(&healthy).unwrap();
        assert!(matches!(
            is_due_with_spread(&overflow, now, Some(&spread)),
            Err(HermesError::Validation(_))
        ));

        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let healthy_id = healthy.id.clone();
        let executor = move |job: CronJobRecord| -> JobFuture<'static> {
            observed.fetch_add(1, Ordering::SeqCst);
            assert_eq!(job.id, healthy_id);
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "healthy completed".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };
        let runs = scheduler
            .tick_once_inner(now, &executor, None, Some(&spread))
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(runs.len(), 2);
        let failure = runs.iter().find(|run| run.job_id == overflow.id).unwrap();
        assert_eq!(failure.status, "failed");
        assert!(failure.summary.contains("timestamp range"));
        let success = runs.iter().find(|run| run.job_id == healthy.id).unwrap();
        assert_eq!(success.status, "success");
        assert_eq!(success.summary, "healthy completed");
        let stored_overflow = store.get_cron_job(&overflow.id).unwrap().unwrap();
        assert_eq!(stored_overflow.next_run_at, None);
        assert_eq!(stored_overflow.last_status.as_deref(), Some("failed"));
        assert!(
            store
                .get_cron_job(&healthy.id)
                .unwrap()
                .unwrap()
                .next_run_at
                > Some(now)
        );
    }

    #[test]
    fn cron_spread_offset_is_restart_stable_and_spreads_job_ids() {
        let slot = utc(2026, 12, 19, 9, 0);
        let first = cron_spread_offset_secs("job-a", slot, 300, "stable salt").unwrap();
        let restored_salt = "stable salt".to_owned();
        let after_restart = cron_spread_offset_secs("job-a", slot, 300, &restored_salt).unwrap();
        assert_eq!(first, after_restart);

        let mut offsets = HashSet::new();
        for index in 0..16 {
            let offset =
                cron_spread_offset_secs(&format!("job-{index}"), slot, 300, "stable salt").unwrap();
            assert!(offset <= 300);
            offsets.insert(offset);
        }
        assert!(offsets.len() > 1);
    }

    #[test]
    fn zero_cron_spread_preserves_the_nominal_due_instant() {
        let slot = utc(2026, 12, 19, 9, 0);
        assert_eq!(
            cron_spread_offset_secs("job", slot, 0, "unused salt").unwrap(),
            0
        );
        assert_eq!(
            effective_due_at(slot, "job", 0, "unused salt").unwrap(),
            slot
        );
    }

    #[test]
    fn effective_due_at_is_late_only_and_leaves_nominal_slot_unchanged() {
        let nominal_slot = utc(2026, 12, 19, 9, 0);
        let original_slot = nominal_slot;
        let offset = cron_spread_offset_secs("job-a", nominal_slot, 300, "stable salt").unwrap();
        let effective = effective_due_at(nominal_slot, "job-a", 300, "stable salt").unwrap();
        let delay = TimeDuration::try_from(Duration::from_secs(offset)).unwrap();

        assert_eq!(effective, nominal_slot + delay);
        assert!(effective >= nominal_slot);
        assert!(effective <= nominal_slot + TimeDuration::seconds(300));
        assert_eq!(nominal_slot, original_slot);
    }

    #[test]
    fn effective_due_at_reports_timestamp_overflow() {
        let max_slot = time::PrimitiveDateTime::MAX.assume_utc();
        let mut found_late_job = false;
        for index in 0..64 {
            let job_id = format!("overflow-{index}");
            if cron_spread_hash(&job_id, max_slot, "salt") % 2 == 1 {
                found_late_job = true;
                assert!(matches!(
                    effective_due_at(max_slot, &job_id, 1, "salt"),
                    Err(HermesError::Validation(_))
                ));
            }
        }
        assert!(found_late_job);
    }

    #[test]
    fn cron_spread_config_rejects_invalid_bounds() {
        let config = CronSpreadConfig::new(MAX_CRON_SPREAD_SECS, "stable salt").unwrap();
        assert_eq!(config.max_spread_secs(), MAX_CRON_SPREAD_SECS);
        assert_eq!(config.salt(), "stable salt");

        for value in [i64::MIN, -1, MAX_CRON_SPREAD_SECS + 1, i64::MAX] {
            assert!(matches!(
                CronSpreadConfig::new(value, "stable salt"),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn cron_spread_salt_normalization_reaches_a_fixpoint() {
        let raw = "\u{feff} \u{feff}stable salt";
        let normalized = normalize_spread_salt(raw);
        assert_eq!(normalized, "stable salt");
        assert_eq!(normalize_spread_salt(normalized), normalized);
    }

    #[test]
    fn cron_spread_salt_normalizes_repeated_boms_and_leading_whitespace() {
        let slot = utc(2026, 12, 19, 9, 0);
        let plain = cron_spread_offset_secs("job", slot, 300, "stable salt").unwrap();
        let variants = [
            "\u{feff}\u{feff}stable salt\r\n",
            " \t\u{feff}stable salt\r\n",
            " \t\u{feff}\u{feff}stable salt\r\n",
        ];

        for loaded in variants {
            let normalized = normalize_spread_salt(loaded);
            assert_eq!(normalized, "stable salt");
            assert_eq!(normalize_spread_salt(normalized), normalized);
            assert_eq!(
                plain,
                cron_spread_offset_secs("job", slot, 300, loaded).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn spread_due_gate_holds_jobs_until_effective_due_at() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let scheduled_at = utc(2026, 12, 12, 10, 0);
        let spread = CronSpreadConfig::new(1, "stable salt").unwrap();
        let (job_id, effective) = (0..2)
            .find_map(|index| {
                let job_id = format!("spread-{index}");
                let effective = effective_due_at(
                    scheduled_at,
                    &job_id,
                    spread.max_spread_secs(),
                    spread.salt(),
                )
                .unwrap();
                (effective > scheduled_at).then_some((job_id, effective))
            })
            .unwrap();
        let job = CronJobRecord {
            id: job_id,
            name: "spread".to_owned(),
            schedule: "* * * * *".to_owned(),
            prompt: "do useful work".to_owned(),
            platform: "test".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(scheduled_at),
            last_run_at: None,
            last_status: None,
            created_at: scheduled_at,
        };
        store.upsert_cron_job(&job).unwrap();

        assert!(is_due_with_spread(&job, scheduled_at, None).unwrap());
        let before = effective - TimeDuration::seconds(1);
        assert!(before >= scheduled_at);
        assert!(!is_due_with_spread(&job, before, Some(&spread)).unwrap());
        let held_back = scheduler
            .collect_due_jobs_with_spread(before, None, Some(&spread))
            .await
            .unwrap();
        assert_eq!(held_back.ready.len(), 0);
        assert_eq!(held_back.failed_schedules.len(), 0);
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().next_run_at,
            Some(scheduled_at)
        );

        assert!(is_due_with_spread(&job, effective, Some(&spread)).unwrap());
        let due = scheduler
            .collect_due_jobs_with_spread(effective, None, Some(&spread))
            .await
            .unwrap();
        assert_eq!(due.ready.len(), 1);
        assert_eq!(due.ready[0].scheduled_at, scheduled_at);
        assert_eq!(due.ready[0].job.next_run_at, Some(scheduled_at));
        assert_eq!(due.failed_schedules.len(), 0);
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().next_run_at,
            Some(scheduled_at)
        );
    }

    #[test]
    fn rejects_zero_concurrency() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        assert!(matches!(
            CronScheduler::new(store, 0, MissedRunPolicy::RunOnce),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn rejects_concurrency_above_semaphore_permit_limit() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        assert!(matches!(
            CronScheduler::new(store, Semaphore::MAX_PERMITS + 1, MissedRunPolicy::RunOnce),
            Err(HermesError::Validation(message)) if message.contains("permit limit")
        ));
    }

    #[test]
    fn create_list_pause_resume_and_delete_job() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "daily report", "daily at 09:30");
        assert_eq!(job.schedule, "30 9 * * *");
        assert!(job.enabled);
        assert!(job.next_run_at.is_some());
        assert_ne!(job.id.len(), 0);
        assert_eq!(scheduler.list_jobs().unwrap().len(), 1);

        let paused = scheduler.set_enabled(&job.id, false).unwrap();
        assert!(!paused.enabled);
        assert_eq!(paused.next_run_at, None);
        let resumed = scheduler.set_enabled(&job.id, true).unwrap();
        assert!(resumed.enabled);
        assert!(resumed.next_run_at.is_some());
        assert!(scheduler.delete_job(&job.id).unwrap());
        assert!(!scheduler.delete_job(&job.id).unwrap());
        assert_eq!(scheduler.list_jobs().unwrap().len(), 0);
    }

    #[test]
    fn set_enabled_fails_for_deleted_job_without_resurrecting_it() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "ephemeral", "* * * * *");
        assert!(scheduler.delete_job(&job.id).unwrap());

        let error = scheduler.set_enabled(&job.id, false).unwrap_err();

        assert!(matches!(error, HermesError::NotFound(_)));
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn tick_executes_due_job_and_advances_next_run() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "minute", "* * * * *");
        mark_due(&store, &job.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, job.id);
        assert_eq!(runs[0].status, "success");
        assert_eq!(runs[0].summary, "completed");
        assert!(runs[0].id > 0);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);

        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.next_run_at, Some(now + time::Duration::minutes(1)));
        assert_eq!(updated.last_run_at, Some(now));
        assert_eq!(updated.last_status.as_deref(), Some("success"));
        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn non_due_and_paused_jobs_do_not_execute() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let future = create_job(&scheduler, "future", "* * * * *");
        mark_due(&store, &future.id, now + time::Duration::minutes(1));
        let paused = create_job(&scheduler, "paused", "* * * * *");
        scheduler.set_enabled(&paused.id, false).unwrap();

        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );
        assert!(store.list_cron_runs(&future.id, 10).unwrap().is_empty());
    }

    #[tokio::test]
    async fn missed_skip_advances_without_execution() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::Skip);
        // 10:01 is not a scheduled occurrence, so the stale 07:00 slot must
        // advance to 11:00 without executing anything.
        let now = utc(2026, 12, 12, 10, 1);
        let job = create_job(&scheduler, "stale", "0 * * * *");
        mark_due(&store, &job.id, utc(2026, 12, 12, 7, 0));
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let executor = move |_job: CronJobRecord| -> JobFuture<'static> {
            observed.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "unexpected".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };

        assert!(
            scheduler
                .tick_once(now, &executor)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(
            updated.next_run_at,
            Some(utc(2026, 12, 12, 11, 0)),
            "the stale slot must advance to the next future occurrence"
        );
    }

    #[tokio::test]
    async fn missed_skip_still_executes_the_current_minute_slot() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::Skip);
        let now = utc(2026, 12, 12, 10, 15) + time::Duration::seconds(30);
        let job = create_job(&scheduler, "current minute", "*/15 * * * *");
        // The stored occurrence is the stale 10:00 slot, while 10:15 is the
        // current-minute occurrence and must not be skipped as backlog.
        mark_due(&store, &job.id, utc(2026, 12, 12, 10, 0));

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();

        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, job.id);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(
            updated.next_run_at,
            Some(utc(2026, 12, 12, 10, 30)),
            "the current slot runs and the schedule advances once"
        );
    }

    #[tokio::test]
    async fn missed_skip_keeps_the_current_minute_for_a_dense_backlog() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::Skip);
        let now = utc(2026, 12, 12, 10, 15) + time::Duration::seconds(30);
        let job = create_job(&scheduler, "dense current minute", "* * * * *");
        // Skip the stale 10:01 through 10:14 backlog but still fire the
        // occurrence scheduled for the current 10:15 minute exactly once.
        mark_due(&store, &job.id, utc(2026, 12, 12, 10, 0));

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();

        assert_eq!(runs.len(), 1, "the backlog must collapse into one run");
        assert_eq!(runs[0].job_id, job.id);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(
            updated.next_run_at,
            Some(utc(2026, 12, 12, 10, 16)),
            "the current occurrence fires and only future occurrences remain"
        );
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn missed_run_once_executes_single_catch_up_run() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "catch up", "0 * * * *");
        mark_due(&store, &job.id, now - time::Duration::hours(3));

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
        assert!(store.get_cron_job(&job.id).unwrap().unwrap().next_run_at > Some(now));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dispatch_respects_bounded_concurrency() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        for index in 0..4 {
            let job = create_job(&scheduler, &format!("job {index}"), "* * * * *");
            mark_due(&store, &job.id, now);
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let executor = {
            let active = active.clone();
            let peak = peak.clone();
            let completed = completed.clone();
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let active = active.clone();
                let peak = peak.clone();
                let completed = completed.clone();
                Box::pin(async move {
                    let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    sleep(Duration::from_millis(40)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    completed.fetch_add(1, Ordering::SeqCst);
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 4);
        assert_eq!(completed.load(Ordering::SeqCst), 4);
        assert_eq!(peak.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn executor_errors_are_recorded_as_failed_runs() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "failure", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async { Err(HermesError::Tool("dispatch exploded".to_owned())) })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].summary.contains("dispatch exploded"));
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.last_status.as_deref(), Some("failed"));
        assert!(updated.next_run_at > Some(now));
    }

    #[tokio::test]
    async fn run_summaries_are_redacted_before_persistence() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets.set("API_TOKEN", "secret-value-123456").unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "secret", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "token was secret-value-123456".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert!(!runs[0].summary.contains("secret-value-123456"));
        assert!(runs[0].summary.contains("[REDACTED]"));
        let persisted = store.list_cron_runs(&job.id, 1).unwrap();
        assert!(!persisted[0].summary.contains("secret-value-123456"));
    }

    #[tokio::test]
    async fn run_documents_are_redacted_and_stay_readable_before_persistence() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets.set("API_TOKEN", "secret-value-123456").unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "document", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                let prompt = "the prompt holds secret-value-123456";
                let response = "the answer holds secret-value-123456";
                let prompt_length = prompt.len();
                let response_length = response.len();
                let document = format!(
                    "title\n\n**Prompt Characters:** {prompt_length}\n## Prompt\n\n{prompt}\n\n**Response Characters:** {response_length}\n## Response\n\n{response}\n"
                );
                Ok(JobDispatchResult {
                    ok: true,
                    summary: document,
                    ..JobDispatchResult::default()
                })
            })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        let summary = &runs[0].summary;
        assert!(!summary.contains("secret-value-123456"), "{summary}");
        assert!(summary.contains("[REDACTED]"), "{summary}");
        assert_eq!(
            crate::dst_schedule::archive_answer(summary).as_deref(),
            Some("the answer holds [REDACTED]")
        );
        let persisted = store.list_cron_runs(&job.id, 1).unwrap();
        assert_eq!(persisted[0].summary, *summary);
    }

    fn scheduler_with_scope(secrets: SecretScope) -> Arc<CronScheduler> {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        Arc::new(
            CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_secret_scope(secrets),
        )
    }

    #[test]
    fn worker_memory_bound_honors_valid_profile_scope_override() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(
                hermes_terminal::worker_limits::TERMINAL_LOCAL_MEMORY_MAX_MB,
                "128",
            )
            .unwrap();
        let scheduler = scheduler_with_scope(secrets);
        let base = test_scheduler(1, MissedRunPolicy::RunOnce)
            .0
            .worker_memory_max_bytes();
        assert_eq!(
            scheduler.worker_memory_max_bytes(),
            base.min(128 * 1024 * 1024)
        );
    }

    #[test]
    fn worker_memory_bound_rejects_invalid_profile_scope_overrides() {
        let base = test_scheduler(1, MissedRunPolicy::RunOnce)
            .0
            .worker_memory_max_bytes();
        for raw in [
            "not-a-number",
            "0",
            "63",
            "6.5",
            "18446744073709551616",
            "18446744073709551615",
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets
                .set(
                    hermes_terminal::worker_limits::TERMINAL_LOCAL_MEMORY_MAX_MB,
                    raw,
                )
                .unwrap();
            let scheduler = scheduler_with_scope(secrets);
            assert_eq!(
                scheduler.worker_memory_max_bytes(),
                base,
                "override {raw:?} must be rejected"
            );
        }
    }

    #[tokio::test]
    async fn dispatch_resolves_worker_memory_bound_from_attached_scope_after_claim() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(
                hermes_terminal::worker_limits::TERMINAL_LOCAL_MEMORY_MAX_MB,
                "128",
            )
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_secret_scope(secrets),
        );
        let now = utc(2026, 12, 22, 10, 0);
        let job = create_job(&scheduler, "bounded", "* * * * *");
        mark_due(&store, &job.id, now);

        // The bound stays resolvable while the job runs, from the attached
        // scope alone: no secret source is loaded, and the claim already
        // exists by the time any executor may ask for it.
        let observed = Arc::new(std::sync::Mutex::new(0_u64));
        let executor = {
            let scheduler = scheduler.clone();
            let observed = observed.clone();
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let scheduler = scheduler.clone();
                let observed = observed.clone();
                Box::pin(async move {
                    *observed.lock().unwrap() = scheduler.worker_memory_max_bytes();
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "success");
        let base = test_scheduler(1, MissedRunPolicy::RunOnce)
            .0
            .worker_memory_max_bytes();
        assert_eq!(*observed.lock().unwrap(), base.min(128 * 1024 * 1024));
    }

    /// Shared in-memory sink for a per-test `tracing` subscriber.
    #[derive(Clone)]
    struct SharedLogBuffer(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for SharedLogBuffer {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .map_err(|_| std::io::Error::other("log buffer lock poisoned"))?
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl tracing_subscriber::fmt::MakeWriter<'_> for SharedLogBuffer {
        type Writer = SharedLogBuffer;

        fn make_writer(&self) -> Self::Writer {
            self.clone()
        }
    }

    /// Parse the JSON payload of the `cron job dispatch started` event from
    /// captured log lines, proving the event the dispatcher really emits.
    fn captured_dispatch_started_event(captured: &str) -> serde_json::Value {
        let line = captured
            .lines()
            .find(|line| line.contains("cron job dispatch started"))
            .expect("the dispatch-started event must be logged");
        let (_, payload) = line
            .split_once("event=")
            .expect("the event payload must follow the field separator");
        serde_json::from_str(payload.trim()).expect("the event payload must be JSON")
    }

    #[tokio::test]
    async fn cron_run_started_event_carries_the_bound_and_no_secrets() {
        let buffer = SharedLogBuffer(Arc::new(std::sync::Mutex::new(Vec::new())));
        let guard = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .set_default();

        let mut secrets = SecretScope::in_memory();
        secrets.set("API_TOKEN", "secret-value-123456").unwrap();
        secrets
            .set(
                hermes_terminal::worker_limits::TERMINAL_LOCAL_MEMORY_MAX_MB,
                "128",
            )
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_secret_scope(secrets),
        );
        let now = utc(2026, 12, 22, 10, 0);
        // The job's own name carries the secret so the redaction of the
        // event fields is exercised, not assumed.
        let job = create_job(&scheduler, "leaks secret-value-123456", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "completed".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        drop(guard);
        assert_eq!(runs.len(), 1);

        let captured = String::from_utf8_lossy(&buffer.0.lock().unwrap().clone()).into_owned();
        let event = captured_dispatch_started_event(&captured);
        assert_eq!(
            event.get("event").and_then(serde_json::Value::as_str),
            Some("cron_run_started")
        );
        // The numeric worker memory bound is reported, tightened by the
        // profile scope's TERMINAL_LOCAL_MEMORY_MAX_MB.
        let base = test_scheduler(1, MissedRunPolicy::RunOnce)
            .0
            .worker_memory_max_bytes();
        assert_eq!(
            event
                .get("worker_memory_max_bytes")
                .and_then(serde_json::Value::as_u64),
            Some(base.min(128 * 1024 * 1024))
        );
        // Zero secret values from the scope travel anywhere in the output.
        assert!(!captured.contains("secret-value-123456"));
    }

    #[tokio::test]
    async fn cron_run_started_event_follows_the_claim_strictly() {
        let buffer = SharedLogBuffer(Arc::new(std::sync::Mutex::new(Vec::new())));
        let guard = tracing_subscriber::fmt()
            .with_writer(buffer.clone())
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .set_default();

        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 22, 10, 0);
        let job = create_job(&scheduler, "claimed-elsewhere", "* * * * *");
        mark_due(&store, &job.id, now);
        // Another worker already holds this occurrence's lease, exactly as a
        // concurrent scheduler would have left it: the claim is refused, so
        // no run may start and no dispatch-started event may exist.
        let claimed = store
            .claim_scheduled_cron_job_with_lease(&job.id, now, now, now, 60)
            .unwrap();
        assert!(claimed.is_some());

        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let executor = {
            let executed = executed.clone();
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let executed = executed.clone();
                Box::pin(async move {
                    executed.store(true, std::sync::atomic::Ordering::SeqCst);
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        drop(guard);
        assert_eq!(runs.len(), 0);
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));
        let captured = String::from_utf8_lossy(&buffer.0.lock().unwrap().clone()).into_owned();
        assert!(!captured.contains("cron job dispatch started"));
        assert!(!captured.contains("cron_run_started"));
    }

    #[tokio::test]
    async fn failed_dispatch_result_is_recorded_without_returning_error() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "not ok", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: false,
                    summary: "reported failure".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };
        let run = scheduler
            .run_job_now(&job.id, now, &executor)
            .await
            .unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.summary, "reported failure");
    }

    #[tokio::test]
    async fn manual_run_works_while_paused_and_preserves_schedule() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "manual", "@daily");
        scheduler.set_enabled(&job.id, false).unwrap();

        let run = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(run.status, "success");
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.next_run_at, None);
        assert_eq!(updated.last_run_at, Some(now));
    }

    #[tokio::test]
    async fn manual_run_of_missing_job_is_not_found() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let error = scheduler
            .run_job_now("missing", OffsetDateTime::now_utc(), &success_executor())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)));
    }

    #[tokio::test]
    async fn queued_job_paused_before_its_permit_does_not_execute() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let mut blocker = create_job(&scheduler, "blocker", "* * * * *");
        blocker.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, now);
        let mut queued = create_job(&scheduler, "queued", "* * * * *");
        queued.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let started = started.clone();
            let release = release.clone();
            let queued_calls = queued_calls.clone();
            move |job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                let queued_calls = queued_calls.clone();
                Box::pin(async move {
                    if job.name == "blocker" {
                        started.notify_one();
                        release.notified().await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        scheduler.set_enabled(&queued.id, false).unwrap();
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, blocker.id);
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        let paused = store.get_cron_job(&queued.id).unwrap().unwrap();
        assert!(!paused.enabled);
        assert_eq!(paused.next_run_at, None);
        assert!(store.list_cron_runs(&queued.id, 10).unwrap().is_empty());
    }

    #[tokio::test]
    async fn simultaneous_ticks_claim_an_occurrence_only_once() {
        let (first, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let second =
            Arc::new(CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce).unwrap());
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&first, "shared", "* * * * *");
        mark_due(&store, &job.id, now);
        let calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let calls = calls.clone();
            move |_job: CronJobRecord| {
                calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    tokio::task::yield_now().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }) as JobFuture<'static>
            }
        };

        let (first_runs, second_runs) = tokio::join!(
            first.tick_once(now, &executor),
            second.tick_once(now, &executor),
        );
        assert_eq!(first_runs.unwrap().len() + second_runs.unwrap().len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn stale_completion_cannot_overwrite_pause_and_resume() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let job = create_job(&scheduler, "replaceable", "0 0 1 1 *");
        mark_due(&store, &job.id, now);
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = started.clone();
            let release = release.clone();
            move |_job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "old result".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        let claimed_next_run_at = store.get_cron_job(&job.id).unwrap().unwrap().next_run_at;
        scheduler.set_enabled(&job.id, false).unwrap();
        let resumed = scheduler.set_enabled(&job.id, true).unwrap();
        // Even when pause+resume recomputes the identical `next_run_at` timestamp (ABA),
        // `schedule_generation` advances so the stale in-flight completion cannot clobber status.
        assert_eq!(resumed.next_run_at, claimed_next_run_at);
        assert_eq!(resumed.last_status, None);
        release.notify_one();
        timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let current = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(current.next_run_at, resumed.next_run_at);
        assert_eq!(current.last_status, None);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 0);
    }

    #[test]
    fn a_refused_park_leaves_a_newer_claims_retry_row_untouched() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 28, 12, 0);
        let job = create_job(&scheduler, "stale park", "0 3 * * *");
        let natural_next = utc(2026, 12, 29, 3, 0);
        let newer_natural = utc(2026, 12, 30, 3, 0);
        let newer_retry_at = utc(2026, 12, 30, 3, 5);

        // The stale claim moved the job to the occurrence it planned against.
        let mut stored = store.get_cron_job(&job.id).unwrap().unwrap();
        stored.next_run_at = Some(natural_next);
        store.upsert_cron_job(&stored).unwrap();

        // A newer claim takes the next occurrence and parks its own retry.
        assert!(
            store
                .claim_scheduled_cron_job_with_lease(
                    &job.id,
                    natural_next,
                    newer_natural,
                    natural_next,
                    0,
                )
                .unwrap()
                .is_some()
        );
        let newer_record = CronUnreachableRetryRecord {
            job_id: job.id.clone(),
            attempt: 2,
            next_retry_at: Some(newer_retry_at),
            natural_next_run_at: Some(newer_natural),
            updated_at: newer_natural,
        };
        assert!(
            store
                .park_cron_unreachable_retry(&job.id, newer_natural, newer_retry_at, &newer_record,)
                .unwrap()
        );

        // The stale claim's own park now fails its occurrence check. It must
        // leave the newer claim's durable ladder row and pulled occurrence
        // exactly as the newer claim committed them.
        let stale_claim = ClaimedOccurrence {
            generation: 1,
            scheduled_at: now,
            natural_next,
        };
        let stale_retry = PlannedRetry {
            at: natural_next + TimeDuration::minutes(5),
            delay: TimeDuration::minutes(5),
            attempt: 1,
        };
        assert!(matches!(
            park_unreachable_retry(&store, &job.id, stale_claim, stale_retry, now),
            RetrySettlement::Superseded
        ));
        let preserved = store
            .load_cron_unreachable_retry(&job.id)
            .unwrap()
            .expect("the newer claim's parked retry survives");
        assert_eq!(preserved.attempt, 2);
        assert_eq!(preserved.next_retry_at, Some(newer_retry_at));
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().next_run_at,
            Some(newer_retry_at)
        );
    }

    #[tokio::test]
    async fn shutdown_prevents_a_queued_job_from_starting() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let mut blocker = create_job(&scheduler, "blocker", "* * * * *");
        blocker.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, now);
        let mut queued = create_job(&scheduler, "queued", "* * * * *");
        queued.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let started = started.clone();
            let release = release.clone();
            let queued_calls = queued_calls.clone();
            move |job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                let queued_calls = queued_calls.clone();
                Box::pin(async move {
                    if job.name == "blocker" {
                        started.notify_one();
                        release.notified().await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }) as JobFuture<'static>
            }
        };
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = scheduler.clone();
            async move {
                scheduler
                    .run_loop(Arc::new(executor), Duration::from_millis(1), shutdown_rx)
                    .await
            }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        release.notify_one();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        assert!(store.list_cron_runs(&queued.id, 10).unwrap().is_empty());
        // Queued job was never claimed before shutdown so it remains due on next startup.
        assert_eq!(
            store.get_cron_job(&queued.id).unwrap().unwrap().next_run_at,
            Some(now)
        );
    }

    #[tokio::test]
    async fn deleting_an_in_flight_job_does_not_fail_tick_or_run_loop() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let job = create_job(&scheduler, "ephemeral", "* * * * *");
        mark_due(&store, &job.id, now);
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = started.clone();
            let release = release.clone();
            move |_job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "finished after delete".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runs.len(), 0);
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn manual_run_on_paused_job_with_next_run_updates_status_and_preserves_schedule() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let preserved_next = utc(2026, 12, 12, 11, 0);
        let mut job = create_job(&scheduler, "paused-with-schedule", "0 * * * *");
        job.enabled = false;
        job.next_run_at = Some(preserved_next);
        store.upsert_cron_job(&job).unwrap();

        let run = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(run.status, "success");
        let after = store.get_cron_job(&job.id).unwrap().unwrap();
        assert!(!after.enabled);
        assert_eq!(after.next_run_at, Some(preserved_next));
        assert_eq!(after.last_run_at, Some(now));
        assert_eq!(after.last_status.as_deref(), Some("success"));
    }

    #[tokio::test]
    async fn dropped_shutdown_sender_stops_run_loop_immediately() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        drop(shutdown_tx);
        timeout(
            Duration::from_secs(1),
            scheduler.run_loop(
                Arc::new(success_executor()),
                Duration::from_secs(60),
                shutdown_rx,
            ),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[tokio::test]
    async fn run_loop_stops_gracefully_on_watch_shutdown() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = scheduler.clone();
            async move {
                scheduler
                    .run_loop(
                        Arc::new(success_executor()),
                        Duration::from_millis(10),
                        shutdown_rx,
                    )
                    .await
            }
        });

        sleep(Duration::from_millis(40)).await;
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn run_loop_rejects_zero_poll_interval() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let error = scheduler
            .run_loop(Arc::new(success_executor()), Duration::ZERO, shutdown_rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn pre_cancelled_run_loop_returns_immediately() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (_shutdown_tx, shutdown_rx) = watch::channel(true);
        scheduler
            .run_loop(
                Arc::new(success_executor()),
                Duration::from_millis(10),
                shutdown_rx,
            )
            .await
            .unwrap();
    }

    struct CancelAwareExecutor {
        started: Arc<tokio::sync::Notify>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        fast_done: Arc<tokio::sync::Notify>,
    }

    impl JobExecutor for CancelAwareExecutor {
        fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
            let (_tx, rx) = watch::channel(false);
            self.execute_with_cancel(job, rx)
        }

        fn execute_with_cancel(
            &self,
            job: CronJobRecord,
            mut cancel: watch::Receiver<bool>,
        ) -> JobFuture<'_> {
            let started = Arc::clone(&self.started);
            let cancelled = Arc::clone(&self.cancelled);
            let fast_done = Arc::clone(&self.fast_done);
            Box::pin(async move {
                if job.name == "hanging" {
                    started.notify_one();
                    wait_for_shutdown(&mut cancel).await;
                    cancelled.store(true, Ordering::SeqCst);
                    Err(HermesError::Cancelled("cancelled".to_owned()))
                } else {
                    fast_done.notify_one();
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "fast-ok".to_owned(),
                        ..JobDispatchResult::default()
                    })
                }
            })
        }
    }

    #[tokio::test]
    async fn job_timeout_cancels_hanging_job_without_blocking_other_jobs_or_shutdown() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let clamped = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce).unwrap();
        assert_eq!(clamped.job_timeout(), DEFAULT_JOB_TIMEOUT);
        assert_eq!(
            clamped
                .with_job_timeout(Duration::from_millis(10))
                .job_timeout(),
            Duration::from_secs(1)
        );

        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_test_job_timeout(Duration::from_millis(60)),
        );
        let now = OffsetDateTime::now_utc();
        let hanging = create_job(&scheduler, "hanging", "* * * * *");
        let fast = create_job(&scheduler, "fast", "* * * * *");
        mark_due(&store, &hanging.id, now);
        mark_due(&store, &fast.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fast_done = Arc::new(tokio::sync::Notify::new());
        let executor: Arc<dyn JobExecutor> = Arc::new(CancelAwareExecutor {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
            fast_done: Arc::clone(&fast_done),
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop(executor, Duration::from_millis(5), shutdown_rx)
                    .await
            }
        });

        timeout(Duration::from_secs(1), fast_done.notified())
            .await
            .unwrap();
        timeout(Duration::from_secs(1), async {
            while store.list_cron_runs(&hanging.id, 10).unwrap().is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        assert!(cancelled.load(Ordering::SeqCst));
        let hanging_runs = store.list_cron_runs(&hanging.id, 10).unwrap();
        assert_eq!(hanging_runs[0].status, "failed");
        assert!(hanging_runs[0].summary.contains("timed out"));

        let fast_runs = store.list_cron_runs(&fast.id, 10).unwrap();
        assert_eq!(fast_runs[0].status, "success");

        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn transient_tick_errors_back_off_without_exiting_run_loop() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        scheduler.fail_next_ticks.store(2, Ordering::SeqCst);
        let job = create_job(&scheduler, "recoverable", "* * * * *");
        mark_due(&store, &job.id, OffsetDateTime::now_utc());

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop_with_backoff(
                        Arc::new(success_executor()),
                        Duration::from_millis(5),
                        shutdown_rx,
                        Duration::from_millis(5),
                        Duration::from_millis(20),
                        Duration::from_millis(200),
                    )
                    .await
            }
        });

        timeout(Duration::from_secs(1), async {
            while store.list_cron_runs(&job.id, 10).unwrap().is_empty() {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(!running.is_finished());
        assert_eq!(scheduler.fail_next_ticks.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.list_cron_runs(&job.id, 10).unwrap()[0].status,
            "success"
        );

        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn a_failed_tick_records_a_redacted_ticker_error_and_a_healthy_tick_clears_it() {
        let directory = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_heartbeat_home(directory.path());
        let token = ["ghp_", "Qz7", "Qz7", "Qz7", "Qz7", "Qz7", "Qz7", "Qz7"].concat();

        scheduler
            .record_ticker_failure(format!("RuntimeError: HTTP 401 {token}"))
            .await;

        let shown = crate::external::ticker_last_error(directory.path()).unwrap();
        assert!(shown.starts_with("RuntimeError: HTTP 401"), "{shown}");
        assert!(!shown.contains(&token), "{shown}");

        scheduler.clear_ticker_failure().await;
        assert_eq!(crate::external::ticker_last_error(directory.path()), None);
    }

    #[tokio::test]
    async fn shutdown_signals_cancel_and_exits_promptly_for_in_flight_job() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_job_timeout(Duration::from_secs(60)),
        );
        let job = create_job(&scheduler, "hanging", "* * * * *");
        mark_due(&store, &job.id, OffsetDateTime::now_utc());

        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fast_done = Arc::new(tokio::sync::Notify::new());
        let executor: Arc<dyn JobExecutor> = Arc::new(CancelAwareExecutor {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
            fast_done,
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop(executor, Duration::from_millis(10), shutdown_rx)
                    .await
            }
        });

        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(cancelled.load(Ordering::SeqCst));
        let runs = store.list_cron_runs(&job.id, 10).unwrap();
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].summary.contains("cancelled"));
    }

    #[test]
    fn create_job_rejects_impossible_schedule() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let error = scheduler
            .create_job("impossible", "0 0 31 2 *", "work", "test", None)
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message == "schedule has no future occurrence"),
            "unexpected error: {error}"
        );
        assert_eq!(scheduler.list_jobs().unwrap().len(), 0);
    }

    #[test]
    fn create_job_rejects_control_characters_in_routing_fields() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let cases = [
            ("bad\nname", "test", None),
            ("ok", "bad\x1bplatform", None),
            ("ok", "test", Some("bad\0target".to_owned())),
        ];

        for (name, platform, target) in cases {
            assert!(matches!(
                scheduler.create_job(name, "* * * * *", "work", platform, target),
                Err(HermesError::Validation(message)) if message.contains("control characters")
            ));
        }
        assert_eq!(scheduler.list_jobs().unwrap().len(), 0);
    }

    #[test]
    fn create_job_trims_target_and_accepts_common_routing_targets() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let targets = [
            "C123",
            "-100123",
            "!room:server.org",
            "user@example.com",
            "12345",
        ];
        for (index, target) in targets.iter().enumerate() {
            let job = scheduler
                .create_job(
                    &format!("target-{index}"),
                    "* * * * *",
                    "work",
                    "telegram",
                    Some(format!("  {target}  ")),
                )
                .unwrap();
            assert_eq!(job.target.as_deref(), Some(*target));
        }
        assert_eq!(scheduler.list_jobs().unwrap().len(), targets.len());
    }

    #[test]
    fn create_job_rejects_unsafe_platform_characters() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        for platform in [
            "bad platform",
            "bad:platform",
            "bad@platform",
            "bad/platform",
            "bad\\platform",
            "bad..platform",
        ] {
            assert!(
                matches!(
                    scheduler.create_job("ok", "* * * * *", "work", platform, None),
                    Err(HermesError::Validation(_))
                ),
                "expected unsafe platform rejection for {platform:?}"
            );
        }
        assert_eq!(scheduler.list_jobs().unwrap().len(), 0);
    }

    #[test]
    fn create_job_rejects_target_bidi_format_and_path_traversal() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        for target in [
            "bad\u{202e}target",
            "bad\u{200b}target",
            "bad\u{2028}target",
            "bad\u{2060}target",
            "bad\u{206a}target",
            "bad\u{206f}target",
            "sk-\u{206a}0123456789abcdef",
            "bad\u{e0001}target",
            "path/../escape",
            "path\\..\\escape",
            "..",
            "path/..",
            "path\\..",
            "../x",
        ] {
            assert!(
                matches!(
                    scheduler.create_job(
                        "ok",
                        "* * * * *",
                        "work",
                        "test",
                        Some(target.to_owned())
                    ),
                    Err(HermesError::Validation(_))
                ),
                "expected unsafe target rejection for {target:?}"
            );
        }
        assert_eq!(scheduler.list_jobs().unwrap().len(), 0);
    }

    #[test]
    fn create_job_rejects_control_and_bidi_prompt_but_allows_whitespace() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        for prompt in [
            "bad\u{0007}prompt",
            "bad\u{000b}prompt",
            "bad\u{202e}prompt",
        ] {
            assert!(
                matches!(
                    scheduler.create_job("ok", "* * * * *", prompt, "test", None),
                    Err(HermesError::Validation(_))
                ),
                "expected unsafe prompt rejection for {prompt:?}"
            );
        }
        assert!(
            scheduler
                .create_job(
                    "ok",
                    "* * * * *",
                    "line one\nline two\tindented\r",
                    "test",
                    None
                )
                .is_ok()
        );
    }

    #[test]
    fn create_job_rejects_oversized_fields() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let long_name = "a".repeat(MAX_CRON_NAME_BYTES + 1);
        assert!(matches!(
            scheduler.create_job(&long_name, "* * * * *", "work", "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_schedule = format!("* * * * *{}", " ".repeat(MAX_CRON_SCHEDULE_BYTES));
        assert!(matches!(
            scheduler.create_job("ok", &long_schedule, "work", "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_prompt = "p".repeat(MAX_CRON_PROMPT_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", &long_prompt, "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_platform = "p".repeat(MAX_CRON_PLATFORM_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", &long_platform, None),
            Err(HermesError::Validation(_))
        ));

        let padded_platform = " ".repeat(MAX_CRON_PLATFORM_BYTES + 1) + "cli";
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", &padded_platform, None),
            Err(HermesError::Validation(_))
        ));

        let long_target = "t".repeat(MAX_CRON_TARGET_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", "test", Some(long_target)),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn create_job_enforces_max_job_count() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let template = create_job(&scheduler, "seed", "* * * * *");
        for index in 1..MAX_CRON_JOBS {
            let mut extra = duplicate_job(&template);
            extra.id = format!("seed-{index}");
            extra.name = format!("seed-{index}");
            store.upsert_cron_job(&extra).unwrap();
        }
        assert!(matches!(
            scheduler.create_job("overflow", "* * * * *", "work", "test", None),
            Err(HermesError::Validation(_))
        ));
    }

    #[tokio::test]
    async fn concurrent_run_job_now_rejects_overlap_and_releases_on_finish_or_drop() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "exclusive", "* * * * *");
        let now = utc(2026, 12, 12, 10, 0);
        mark_due(&store, &job.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let blocking_executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let first = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            let executor = blocking_executor.clone();
            async move { scheduler.run_job_now(&id, now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();

        let duplicate = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap_err();
        assert!(matches!(duplicate, HermesError::Conflict(_)), "{duplicate}");

        // Scheduled tick also skips the already in-flight job without overlapping.
        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );

        release.notify_one();
        let first_run = timeout(Duration::from_secs(1), first)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(first_run.status, "success");

        // Cancelling/dropping an in-flight run_job_now releases the guard as well.
        let second = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            async move { scheduler.run_job_now(&id, now, &blocking_executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        second.abort();
        let _ = second.await;

        let third = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(third.status, "success");
    }

    #[tokio::test]
    async fn execute_and_record_sanitizes_truncates_and_advances_finished_at() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets
            .set("CRON_SECRET", "super-secret-token-999")
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let job = create_job(&scheduler, "noisy", "* * * * *");
        let now = utc(2026, 12, 12, 10, 0);

        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                sleep(Duration::from_millis(15)).await;
                let mut text = "line1\nline2\r\t\x1b[31m\x00super-secret-token-999 ".to_owned();
                text.push_str(&"é".repeat(12 * 1024));
                Ok(JobDispatchResult {
                    ok: true,
                    summary: text,
                    ..JobDispatchResult::default()
                })
            })
        };

        let run = scheduler
            .run_job_now(&job.id, now, &executor)
            .await
            .unwrap();
        assert!(run.summary.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(run.summary.starts_with("line1 line2  [31m[REDACTED] "));
        assert!(!run.summary.contains("super-secret-token-999"));
        assert!(!run.summary.chars().any(char::is_control));
        assert!(
            run.finished_at > Some(now),
            "expected finished_at > {now}, got {:?}",
            run.finished_at
        );
    }

    #[tokio::test]
    async fn record_schedule_failure_sanitizes_and_redacts_persisted_summary() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets
            .set("SCHED_SECRET", "leaked-sched-secret-42")
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "bad-sched", "* * * * *");
        job.next_run_at = Some(now);
        store.upsert_cron_job(&job).unwrap();

        let run = scheduler
            .record_schedule_failure(&job, now, "bad\n\x1b\x00leaked-sched-secret-42\treason")
            .await
            .unwrap()
            .unwrap();
        assert!(!run.summary.contains("leaked-sched-secret-42"));
        assert!(run.summary.contains("[REDACTED]"));
        assert!(!run.summary.chars().any(char::is_control));
        assert_eq!(
            store.list_cron_runs(&job.id, 1).unwrap()[0].summary,
            run.summary
        );
    }

    #[tokio::test]
    async fn record_schedule_failure_fails_closed_for_a_secret_larger_than_lookahead() {
        let secret = "sss".repeat(100_000);
        let raw = "sss\0\0\0\0\0\0\0\0".repeat(100_000);
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets.set("HUGE_SCHED_SECRET", secret.clone()).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "huge-sched", "* * * * *");
        job.next_run_at = Some(now);
        store.upsert_cron_job(&job).unwrap();

        let run = scheduler
            .record_schedule_failure(&job, now, &raw)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(run.summary, "[REDACTED]");
        assert!(!run.summary.contains(&secret[..64]));
        assert_eq!(
            store.list_cron_runs(&job.id, 1).unwrap()[0].summary,
            "[REDACTED]"
        );
    }

    #[test]
    fn redact_log_text_redacts_job_name_secrets_and_control_characters() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        let secret = concat!("job-", "name-secret-token-77");
        secrets.set("JOB_NAME_SECRET", secret).unwrap();

        // A job name routed through the unusable-schedule tracing path must
        // never leak its secret or forge extra log lines.
        let raw_name = format!("invoice\r\n{secret}\treport\x1bfinal");
        let redacted = redact_log_text(&raw_name, Some(&secrets));

        assert!(!redacted.contains(secret));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.contains('\r'));
        assert!(!redacted.contains('\n'));
        assert!(!redacted.chars().any(char::is_control));
    }

    #[tokio::test]
    async fn queued_job_going_stale_without_a_current_slot_is_skipped() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::Skip);
        let scheduled_at = utc(2026, 12, 12, 9, 0);
        // Start 500 ms before 10:01:00 so both jobs are current at scan time
        // even under slow `spawn_blocking` scheduling, then hold the sole permit
        // across the 10:01 minute so `queued` has no current-minute occurrence
        // left when its permit arrives.
        let now = utc(2026, 12, 12, 10, 0) + time::Duration::milliseconds(59_500);
        let mut blocker = create_job(&scheduler, "blocker", "0 * * * *");
        blocker.created_at = scheduled_at - time::Duration::hours(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, scheduled_at);
        let mut queued = create_job(&scheduler, "queued", "0 * * * *");
        queued.created_at = scheduled_at - time::Duration::hours(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, scheduled_at);

        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let queued_calls = Arc::clone(&queued_calls);
            move |job: CronJobRecord| -> JobFuture<'static> {
                let queued_calls = Arc::clone(&queued_calls);
                Box::pin(async move {
                    if job.name == "blocker" {
                        sleep(Duration::from_millis(700)).await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, blocker.id);
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        let updated = store.get_cron_job(&queued.id).unwrap().unwrap();
        assert_eq!(updated.next_run_at, Some(utc(2026, 12, 12, 11, 0)));
    }

    #[tokio::test]
    async fn tick_once_preserves_completed_runs_when_another_job_errors() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let mut first = create_job(&scheduler, "first", "* * * * *");
        first.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&first).unwrap();
        mark_due(&store, &first.id, now);
        let mut second = create_job(&scheduler, "second", "* * * * *");
        second.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&second).unwrap();
        mark_due(&store, &second.id, now);
        let first_id = first.id.clone();

        // With concurrency 1, closing the semaphore inside `first` forces `second` to
        // fail `acquire_owned()` with `Err(HermesError::Cancelled)` while `first` finishes.
        let sem = Arc::clone(&scheduler.semaphore);
        let executor = move |job: CronJobRecord| -> JobFuture<'static> {
            let sem = Arc::clone(&sem);
            let is_first = job.id == first_id;
            Box::pin(async move {
                assert!(
                    is_first,
                    "second job must not execute after semaphore closes"
                );
                sem.close();
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "ok".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };
        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, first.id);
        assert_eq!(runs[0].status, "success");
        assert_eq!(store.list_cron_runs(&second.id, 10).unwrap().len(), 0);
    }

    #[tokio::test]
    async fn completed_runs_enqueue_delivery_when_platform_and_target_set() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_delivery_queue(Arc::clone(&queue));
        let now = utc(2026, 12, 12, 10, 0);

        let mut delivered = create_job(&scheduler, "deliver me", "* * * * *");
        delivered.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&delivered).unwrap();
        mark_due(&store, &delivered.id, now);
        let untargeted = create_job(&scheduler, "no target", "* * * * *");
        mark_due(&store, &untargeted.id, now);
        let mut unplatformed = create_job(&scheduler, "no platform", "* * * * *");
        unplatformed.platform = String::new();
        unplatformed.target = Some("sess-2".to_owned());
        store.upsert_cron_job(&unplatformed).unwrap();
        mark_due(&store, &unplatformed.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 3);
        let status = queue.status().unwrap();
        assert_eq!(status.pending, 1);
        let pending = queue.pending().unwrap();
        let run = runs.iter().find(|run| run.job_id == delivered.id).unwrap();
        assert_eq!(
            pending[0].replay_marker,
            format!("cron:{}:{}", delivered.id, run.id)
        );
        assert_eq!(pending[0].job_id, delivered.id);
        assert_eq!(pending[0].run_id, run.id.to_string());
        assert_eq!(pending[0].platform, "test");
        assert_eq!(pending[0].target, "sess-1");
        assert_eq!(pending[0].payload, "completed");
        assert!(!pending[0].is_reconnect_report);
        assert_eq!(pending[0].attempts, 0);
        assert_eq!(
            pending[0].presentation,
            Some(DeliveryPresentation::Notice),
            "a scheduled report is a notice"
        );
        assert!(pending[0].completes_run_delivery);

        let mut failed_run = (*run).clone();
        failed_run.status = "failed".to_owned();
        failed_run.summary = "The turn failed safely; please retry.".to_owned();
        let notice = build_run_delivery(&delivered, &failed_run).unwrap();
        assert!(
            notice.completes_run_delivery,
            "a failed run's whole notice stays settleable after redelivery"
        );
    }

    #[tokio::test]
    async fn failed_run_notice_settles_durably_after_redelivery() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_delivery_queue(Arc::clone(&queue));
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "fails safely", "* * * * *");
        job.target = Some("sess-failed".to_owned());
        store.upsert_cron_job(&job).unwrap();
        mark_due(&store, &job.id, now);

        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: false,
                    summary: "The turn failed safely; please retry.".to_owned(),
                    ..JobDispatchResult::default()
                })
            })
        };
        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "failed");
        let pending = queue.pending().unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending[0].completes_run_delivery);
        let obligation_id = pending[0].id.clone();

        let sink = |_item: &DeliveryItem| crate::delivery::DeliveryOutcome::Delivered;
        let report = queue.flush_due(i64::MAX, &sink).await.unwrap();
        assert_eq!(report.delivered, 1);
        assert!(
            store.is_cron_redelivery_settled(&obligation_id).unwrap(),
            "the failed run's whole notice must settle durably"
        );
    }

    #[tokio::test]
    async fn delivery_uses_freshly_reread_job_target_after_in_flight_update() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_delivery_queue(Arc::clone(&queue)),
        );
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "retarget", "* * * * *");
        job.target = Some("sess-old".to_owned());
        store.upsert_cron_job(&job).unwrap();

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "retargeted".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };
        let handle = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            async move { scheduler.run_job_now(&id, now, &executor).await }
        });
        timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();

        let mut updated = store.get_cron_job(&job.id).unwrap().unwrap();
        updated.target = Some("sess-new".to_owned());
        store.upsert_cron_job(&updated).unwrap();

        release.notify_one();
        let run = timeout(Duration::from_secs(5), handle)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(run.status, "success");
        let pending = queue.pending().unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].target, "sess-new");
    }

    #[tokio::test]
    async fn delivery_enqueue_failure_does_not_fail_the_run() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        // Removing the queue directory makes every snapshot write fail.
        std::fs::remove_dir(directory.path()).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_delivery_queue(queue);
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "undeliverable", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();
        mark_due(&store, &job.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "success");
        assert_eq!(runs[0].summary, "completed");
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn run_now_executes_job_through_configured_executor() {
        let bare = CronScheduler::new(
            Arc::new(StateStore::open_in_memory().unwrap()),
            1,
            MissedRunPolicy::RunOnce,
        )
        .unwrap();
        let error = bare.run_now("missing").await.unwrap_err();
        assert!(
            matches!(error, HermesError::Tool(ref message) if message.contains("requires an active scheduler")),
            "unexpected error: {error:?}"
        );

        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_executor(Arc::new(success_executor())),
        );
        let error = scheduler.run_now("missing").await.unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        let job = create_job(&scheduler, "manual", "@daily");
        let run = scheduler.run_now(&job.id).await.unwrap();
        assert_eq!(run.status, "success");
        assert_eq!(run.summary, "completed");
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.last_status.as_deref(), Some("success"));
    }

    #[test]
    fn with_job_timeout_clamps_duration_max_and_keeps_lease_bounded() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_job_timeout(Duration::MAX);
        assert_eq!(scheduler.job_timeout(), MAX_JOB_TIMEOUT);
        let lease_secs = scheduler.claim_lease_secs();
        assert_ne!(lease_secs, u64::MAX);
        assert!(lease_secs <= MAX_JOB_TIMEOUT.as_secs() + 60);
    }

    #[test]
    fn clamp_poll_interval_clamps_duration_max_and_zero() {
        assert_eq!(clamp_poll_interval(Duration::MAX), MAX_POLL_INTERVAL);
        assert_eq!(clamp_poll_interval(Duration::ZERO), MIN_POLL_INTERVAL);
        assert_eq!(
            clamp_poll_interval(Duration::from_millis(5)),
            MIN_POLL_INTERVAL
        );
    }

    #[test]
    fn sanitize_summary_bounds_oversized_input_and_redacts_secrets() {
        let token = concat!("sk-", "0123456789abcdef");
        let mut raw = String::from("leaked ");
        raw.push_str(token);
        raw.push_str(&"x".repeat(256 * 1024));
        raw.push(' ');
        raw.push_str(token);
        assert!(raw.len() > MAX_CRON_SUMMARY_PRE_REDACT_BYTES);

        let sanitized = sanitize_summary(&raw, None);

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(token));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(!sanitized.chars().any(char::is_control));
    }

    #[test]
    fn sanitize_summary_redacts_a_secret_straddling_the_summary_bound() {
        let token = concat!("ghp_", "AbCdEfGhIjKlMnOpQrStUv");
        let mut raw = "a".repeat(MAX_CRON_SUMMARY_BYTES - 5);
        raw.push_str(token);
        raw.push_str(&"b".repeat(128));

        let sanitized = sanitize_summary(&raw, None);

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(token));
        assert!(!sanitized.contains("ghp_"));
    }

    #[test]
    fn sanitize_summary_redacts_a_secret_straddling_the_pre_redact_bound() {
        let token = concat!("sk-", "0123456789abcdef");
        let mut raw = "a".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES - 5);
        raw.push_str(token);
        raw.push_str(&"b".repeat(256));

        let sanitized = sanitize_summary(&raw, None);

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(token));
        assert!(!sanitized.contains("sk-0123"));
    }

    #[test]
    fn redact_log_text_strips_bidi_characters_and_bounds_input() {
        let token = concat!("sk-", "0123456789abcdef");
        let mut raw = format!("start\u{202e}\u{200b}{token} middle\u{2028}end ");
        raw.push_str(&"x".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES * 2));

        let redacted = redact_log_text(&raw, None);

        assert!(!redacted.contains(token));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.chars().any(char::is_control));
        assert!(!redacted.chars().any(is_forbidden_format_char));
        assert!(redacted.len() <= MAX_CRON_SUMMARY_PRE_REDACT_BYTES);
    }

    #[test]
    fn sanitize_summary_redacts_secrets_split_by_removed_control_characters() {
        let mut secrets = SecretScope::in_memory();
        let custom_secret = "payload-profile-secret";
        secrets.set("SUMMARY_SECRET", custom_secret).unwrap();
        let raw = concat!("payload-profile-\0secret and ", "sk-\u{1}0123456789abcdef");

        let sanitized = sanitize_summary(raw, Some(&secrets));

        assert!(!sanitized.contains(custom_secret));
        assert!(!sanitized.contains("sk-"));
        assert!(!sanitized.contains("0123456789abcdef"));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(!sanitized.chars().any(char::is_control));
    }

    #[test]
    fn redact_log_text_redacts_secrets_split_by_removed_control_characters() {
        let mut secrets = SecretScope::in_memory();
        let custom_secret = "log-profile-secret";
        secrets.set("LOG_SECRET", custom_secret).unwrap();
        let raw = concat!("log-profile-\0secret and ", "sk-\u{1}0123456789abcdef");

        let redacted = redact_log_text(raw, Some(&secrets));

        assert!(!redacted.contains(custom_secret));
        assert!(!redacted.contains("sk-"));
        assert!(!redacted.contains("0123456789abcdef"));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.chars().any(char::is_control));
    }

    #[test]
    fn sanitize_summary_redacts_split_secret_crossing_the_safe_region() {
        let token = concat!("sk-", "0123456789abcdef");
        let split_token = concat!("sk-", "\0", "0123456789abcdef");
        let mut raw = "a".repeat(MAX_CRON_SUMMARY_BYTES - 6);
        raw.push_str(split_token);
        raw.push_str(&"b".repeat(MAX_CRON_SUMMARY_BYTES * 2));

        let sanitized = sanitize_summary(&raw, None);

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(token));
        assert!(!sanitized.contains("sk-012"));
    }

    #[test]
    fn sanitize_summary_redacts_large_secret_behind_leading_nuls() {
        let secret = "s".repeat(8192);
        let mut secrets = SecretScope::in_memory();
        secrets.set("LARGE_SECRET", secret.clone()).unwrap();
        let mut raw = "\0".repeat(MAX_CRON_SUMMARY_BYTES - 9);
        raw.push('a');
        raw.push_str(&secret);

        let sanitized = sanitize_summary(&raw, Some(&secrets));

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(&secret[..64]));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(!sanitized.chars().any(char::is_control));
    }

    #[test]
    fn redact_log_text_redacts_secret_straddling_pre_redact_bound() {
        let token = concat!("sk-", "0123456789abcdef");
        let mut raw = "a".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES - 5);
        raw.push_str(token);
        raw.push_str(&"b".repeat(MAX_CRON_SUMMARY_PRE_REDACT_BYTES));

        let redacted = redact_log_text(&raw, None);

        assert!(redacted.len() <= MAX_CRON_LOG_TEXT_BYTES);
        assert!(!redacted.contains(token));
        assert!(!redacted.contains("sk-"));
    }

    #[test]
    fn forbidden_format_characters_include_word_joiner_and_tags() {
        assert!(is_forbidden_format_char('\u{2060}'));
        assert!(is_forbidden_format_char('\u{e0001}'));
        assert!(!is_forbidden_format_char('a'));
        assert_eq!(sanitize_summary("a\u{2060}b\u{e0001}c", None), "abc");
    }

    #[test]
    fn forbidden_format_characters_cover_the_full_arabic_letter_mark_range() {
        for code in 0x2066..=0x206f {
            let character = char::from_u32(code).unwrap();
            assert!(is_forbidden_format_char(character), "U+{code:04X}");
        }
        let token = concat!("sk-", "0123456789abcdef");
        let raw = format!("bad\u{206a}target sk-\u{206f}{token}");
        let sanitized = sanitize_summary(&raw, None);
        assert!(!sanitized.contains('\u{206a}'));
        assert!(!sanitized.contains('\u{206f}'));
        assert!(!sanitized.contains(token));
        assert!(sanitized.contains("[REDACTED]"));
    }

    #[test]
    fn sanitize_summary_fails_closed_for_secret_larger_than_lookahead_when_truncated() {
        let secret = "sss".repeat(100_000);
        let raw = "sss\0\0\0\0\0\0\0\0".repeat(100_000);
        let mut secrets = SecretScope::in_memory();
        secrets.set("HUGE_SECRET", secret.clone()).unwrap();
        assert!(secret.len() > MAX_SECRET_LOOKAHEAD_BYTES);
        assert!(raw.len() > MAX_REDACTION_RAW_SCAN_BYTES);

        let sanitized = sanitize_summary(&raw, Some(&secrets));
        let redacted = redact_log_text(&raw, Some(&secrets));

        assert_eq!(sanitized, "[REDACTED]");
        assert_eq!(redacted, "[REDACTED]");
        assert!(!sanitized.contains(&secret[..64]));
        assert!(!redacted.contains(&secret[..64]));
    }

    #[test]
    fn sanitize_summary_drops_lookahead_when_a_secret_straddles_the_raw_scan_cliff() {
        let secret = "s".repeat(8192);
        let mut secrets = SecretScope::in_memory();
        secrets.set("STRADDLING_SECRET", secret.clone()).unwrap();
        let mut raw = "\0".repeat(MAX_REDACTION_RAW_SCAN_BYTES - 4096);
        raw.push_str(&secret);
        raw.push_str(&"p".repeat(8192));
        assert!(raw.len() > MAX_REDACTION_RAW_SCAN_BYTES);

        let sanitized = sanitize_summary(&raw, Some(&secrets));
        let redacted = redact_log_text(&raw, Some(&secrets));

        assert!(!sanitized.contains(&secret[..32]));
        assert!(!redacted.contains(&secret[..32]));
        if !sanitized.is_empty() {
            assert_eq!(sanitized, "[REDACTED]");
        }
        if !redacted.is_empty() {
            assert_eq!(redacted, "[REDACTED]");
        }
    }

    #[test]
    fn shutdown_drain_grace_leaves_cancel_settle_headroom() {
        assert!(SHUTDOWN_DRAIN_GRACE > CANCEL_SETTLE_GRACE);
        assert!(SHUTDOWN_DRAIN_GRACE >= CANCEL_SETTLE_GRACE.saturating_add(Duration::from_secs(2)));
    }

    #[test]
    fn create_job_rejects_whitespace_only_target() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        for target in ["", "   ", " \t\r\n "] {
            assert!(
                matches!(
                    scheduler.create_job(
                        "ok",
                        "* * * * *",
                        "work",
                        "test",
                        Some(target.to_owned())
                    ),
                    Err(HermesError::Validation(message))
                        if message.contains("target must not be empty")
                ),
                "expected whitespace-only target rejection for {target:?}"
            );
        }
        assert!(
            scheduler
                .create_job("ok", "* * * * *", "work", "test", Some("sess-1".to_owned()))
                .is_ok()
        );
        assert!(
            scheduler
                .create_job("ok", "* * * * *", "work", "test", None)
                .is_ok()
        );
        assert_eq!(scheduler.list_jobs().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn run_job_now_on_missing_job_returns_not_found_and_releases_guard() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        // The in-flight guard is acquired before the store lookup, so a missing
        // job must release it cleanly instead of stranding a phantom entry that
        // would turn a retry into a Conflict.
        for _ in 0..2 {
            let error = scheduler
                .run_job_now("missing", OffsetDateTime::now_utc(), &success_executor())
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::NotFound(_)));
        }
    }

    #[tokio::test]
    async fn run_job_now_deleted_mid_execution_records_no_stray_run_or_delivery() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_delivery_queue(Arc::clone(&queue)),
        );
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "vanishing", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "stray".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let handle = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            async move { scheduler.run_job_now(&id, now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let result = timeout(Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, Err(HermesError::NotFound(_))));
        assert!(store.list_cron_runs(&job.id, 10).unwrap().is_empty());
        assert_eq!(queue.status().unwrap().pending, 0);
    }

    #[tokio::test]
    async fn deleting_an_in_flight_scheduled_job_records_no_run_or_delivery() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_delivery_queue(Arc::clone(&queue)),
        );
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "vanishing-scheduled", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();
        mark_due(&store, &job.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "stray post-delete summary".to_owned(),
                        ..JobDispatchResult::default()
                    })
                })
            }
        };

        let tick = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        // The delete commits while the executor is still in flight - before
        // the delete-serialized record-and-deliver critical section starts -
        // so that section must observe the missing job and skip both run
        // persistence and the delivery enqueue.
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runs.len(), 0);
        assert!(store.list_cron_runs(&job.id, 10).unwrap().is_empty());
        assert_eq!(queue.status().unwrap().pending, 0);
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn delete_job_waits_for_the_record_and_delivery_critical_section() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "serialized-delete", "* * * * *");

        // Model an in-flight `execute_and_record` critical section by holding
        // the lock it takes across run persistence and delivery enqueue; the
        // holder runs on the blocking pool so the async runtime never blocks.
        let lock = Arc::clone(&scheduler.delivery_delete_lock);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = tokio::task::spawn_blocking(move || {
            let _guard = lock_mutex(&lock);
            held_tx.send(()).expect("critical-section holder signal");
            release_rx.recv().expect("critical-section holder release");
        });
        held_rx.recv().unwrap();

        let deleter = tokio::task::spawn_blocking({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            move || scheduler.delete_job(&id)
        });
        // The delete is blocked on the same lock the record+delivery section
        // holds, so a job can never be cascaded away between a run being
        // recorded and its delivery being enqueued.
        sleep(Duration::from_millis(100)).await;
        assert!(!deleter.is_finished());

        release_tx.send(()).unwrap();
        holder.await.unwrap();
        assert!(deleter.await.unwrap().unwrap());
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn set_enabled_waits_for_the_job_mutation_critical_section() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "serialized-enabled", "* * * * *");
        let lock = Arc::clone(&scheduler.delivery_delete_lock);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = tokio::task::spawn_blocking(move || {
            let _guard = lock_mutex(&lock);
            held_tx.send(()).expect("mutation-lock holder signal");
            release_rx.recv().expect("mutation-lock holder release");
        });
        held_rx.recv().unwrap();

        let setter = tokio::task::spawn_blocking({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            move || scheduler.set_enabled(&id, false)
        });
        sleep(Duration::from_millis(100)).await;
        assert!(!setter.is_finished());

        release_tx.send(()).unwrap();
        holder.await.unwrap();
        let paused = setter.await.unwrap().unwrap();
        assert!(!paused.enabled);
        assert_eq!(paused.next_run_at, None);
        let stored = store.get_cron_job(&job.id).unwrap().unwrap();
        assert!(!stored.enabled);
        assert_eq!(stored.next_run_at, None);
    }

    #[tokio::test]
    async fn default_scheduler_refreshes_the_ticker_heartbeat_for_its_home() {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path(), "default").unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_hermes_home(&home),
        );
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop(
                        Arc::new(success_executor()),
                        Duration::from_millis(20),
                        shutdown_rx,
                    )
                    .await
            }
        });

        timeout(Duration::from_secs(1), async {
            while crate::external::ticker_heartbeat_age(directory.path()).is_none() {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        let marker = directory
            .path()
            .join("cron")
            .join(crate::external::TICKER_HEARTBEAT_FILE);
        let initial = std::fs::read_to_string(&marker).unwrap();
        timeout(Duration::from_secs(2), async {
            loop {
                match std::fs::read_to_string(&marker) {
                    Ok(current) if current != initial => break,
                    _ => sleep(Duration::from_millis(10)).await,
                }
            }
        })
        .await
        .unwrap();

        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let age = crate::external::ticker_heartbeat_age(directory.path()).unwrap();
        assert!(age < 5.0, "{age}");
    }

    #[test]
    fn redacting_a_run_document_recounts_its_length_frames() {
        let prompt = "the prompt mentions a secret";
        let response = "the answer";
        let prompt_length = prompt.len();
        let response_length = response.len();
        let document = format!(
            "title\n\n**Prompt Characters:** {prompt_length}\n## Prompt\n\n{prompt}\n\n**Response Characters:** {response_length}\n## Response\n\n{response}\n"
        );
        let redacted = redact_run_document(&document, |part| part.replace("secret", "[REDACTED]"));
        assert!(redacted.contains("[REDACTED]"), "{redacted}");
        assert!(!redacted.contains("secret"), "{redacted}");
        // The recounted frames still let the framed reader find the answer.
        let answer = crate::dst_schedule::archive_answer(&redacted);
        assert_eq!(answer.as_deref(), Some("the answer"));
    }

    #[test]
    fn redacting_a_run_document_without_intact_frames_masks_it_whole() {
        let document = "no frames here, just a secret";
        let redacted = redact_run_document(document, |part| part.replace("secret", "[REDACTED]"));
        assert_eq!(redacted, "no frames here, just a [REDACTED]");
    }

    #[test]
    fn a_secret_spanning_two_parts_keeps_the_whole_document_masked() {
        let prompt = "first half";
        let response = "second half";
        let prompt_length = prompt.len();
        let response_length = response.len();
        let document = format!(
            "**Prompt Characters:** {prompt_length}\n## Prompt\n\n{prompt}\n\n**Response Characters:** {response_length}\n## Response\n\n{response}\n"
        );
        // A redactor that only recognizes the secret across the whole document
        // (a private key cut by the prompt's end) cannot be reproduced part by
        // part, so the whole-document masking wins.
        let redacted = redact_run_document(&document, |part| {
            if part.len() == document.len() {
                "[WHOLE-DOCUMENT-REDACTION]".to_owned()
            } else {
                part.to_owned()
            }
        });
        assert_eq!(redacted, "[WHOLE-DOCUMENT-REDACTION]");
    }

    #[test]
    fn silent_markers_are_recognized_only_as_a_standalone_answer() {
        for silent in [
            CRON_SILENT_MARKER,
            " silent ",
            "[ SILENT ]",
            "SILENT",
            "[silent]",
        ] {
            assert!(is_cron_silent_summary(silent), "{silent}");
        }
        for not_silent in [
            "[SILENT] nothing new",
            "SILENT retry succeeded",
            "the token [SILENT] appears mid-sentence",
            "",
        ] {
            assert!(!is_cron_silent_summary(not_silent), "{not_silent}");
        }
    }

    #[test]
    fn a_failed_check_reports_instead_of_returning_silent() {
        assert_eq!(
            failed_run_summary(CRON_SILENT_MARKER),
            "The scheduled check failed or could not be verified; no result was reported."
        );
        assert_eq!(
            failed_run_summary("the job's own failure rule matched"),
            "the job's own failure rule matched"
        );
        assert!(CRON_CHECK_FAILURE_HINT.contains(CRON_SILENT_MARKER));
        assert!(CRON_CHECK_FAILURE_HINT.contains("failed or could not be verified"));
    }
}
