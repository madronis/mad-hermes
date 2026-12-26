//! Provider quota-wall holds for Kanban cards.
//!
//! A run that ends on a provider quota wall is requeued without counting a failure.
//! The next attempt is held until the provider's own reset instant when that instant
//! is recorded on the failed run, and otherwise doubles per consecutive quota-wall
//! run up to a ceiling. The task stays ready: the ordinary dispatcher re-spawns it
//! when the hold lapses. A route change or a deliberate unblock releases the hold
//! immediately, while temporary provider failures stay on the flat base cooldown.
//!
//! Reset text is parsed by fixed scans over a bounded message, never by a
//! backtracking regular expression. Worker-log fallback reads only the current
//! attempt's byte slice, refuses symlinks, and caps the bytes decoded.

use std::fmt;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use hermes_core::HermesResult;
use serde::{Deserialize, Serialize};
use time::format_description::well_known::Rfc3339;
use time::{Date, Month, OffsetDateTime, PrimitiveDateTime, Time, UtcOffset};

use crate::support::open_regular_file_for_read;

/// Base spacing after a quota-wall run before another attempt.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS: i64 = 300;

/// Ceiling for the per-streak doubling fallback.
pub const DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS: i64 = 21_600;

/// Furthest provider reset instant accepted as authoritative (14 days).
pub const DEFAULT_RATE_LIMIT_RESET_MAX_SECONDS: i64 = 1_209_600;

/// Maximum characters of provider output inspected for a reset instant.
pub const MAX_QUOTA_MESSAGE_CHARS: usize = 16 * 1024;

/// Maximum number of closed runs examined for a consecutive quota-wall streak.
pub const MAX_QUOTA_STREAK_RUNS: usize = 12;

/// Default bytes read from the tail of the current attempt's worker log.
pub const DEFAULT_WORKER_LOG_TAIL_BYTES: usize = 4_000;

/// Hard cap on bytes read from one worker-log slice.
pub const MAX_WORKER_LOG_TAIL_BYTES: usize = 256 * 1024;

/// Reason recorded when a scheduled park wakes on its own timer.
pub const SCHEDULED_WAKE_REASON: &str = "scheduled deadline elapsed";

/// Hold reason returned while a quota-walled card must not be re-spawned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KanbanHoldReason {
    /// The provider wall's hold or base cooldown has not lapsed.
    RateLimitCooldown,
}

impl KanbanHoldReason {
    /// Stable identifier shown to operators and stored in dispatch notes.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RateLimitCooldown => "rate_limit_cooldown",
        }
    }
}

impl fmt::Display for KanbanHoldReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Terminal outcome of one Kanban run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KanbanRunOutcome {
    /// The run is still in flight.
    Running,
    /// The provider refused the run with a quota wall.
    RateLimited,
    /// The run finished its work.
    #[default]
    Completed,
    /// The run exited outside a provider wall.
    Crashed,
    /// The card was parked on a timer.
    Scheduled,
    /// The card was parked by an operator or policy.
    Blocked,
}

/// Route pinned on a card or captured when a run was claimed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanRoute {
    /// Agent expected to execute the card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignee: Option<String>,
    /// Provider override pinned on the card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_override: Option<String>,
    /// Model override pinned on the card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<String>,
}

/// Route and agent configuration that executed one run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanRouteSnapshot {
    /// Agent that executed the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Resolved provider used by the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Resolved model used by the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Provider override pinned when the run was claimed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_override: Option<String>,
    /// Model override pinned when the run was claimed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_override: Option<String>,
    /// Digest of the agent's own model and fallback settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_route: Option<String>,
}

/// Provider result recorded by the worker that ended the run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanWorkerResult {
    /// Time the result event was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<i64>,
    /// Structured reset instant recorded by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at: Option<i64>,
    /// Structured quota reset instant recorded by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_resets_at: Option<i64>,
    /// Structured failure reset instant recorded by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_resets_at: Option<i64>,
    /// Structured failure reason recorded by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    /// Resolved provider that failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    /// Resolved model that failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Agent that executed the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// Final provider output, bounded when it is inspected.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub last_output: String,
}

/// Run-scoped metadata persisted when a dead worker is booked.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanRunMetadata {
    /// Structured instant the provider's usage window reopens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_resets_at: Option<i64>,
    /// Structured failure reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    /// Route captured for the run.
    #[serde(default)]
    pub route: KanbanRouteSnapshot,
}

/// One closed or in-flight Kanban run.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanRun {
    /// Monotonic run identifier.
    pub id: u64,
    /// Monotonic id of the event that booked the failure, when the store records one.
    ///
    /// Event ids, unlike second-resolution timestamps, are strictly increasing, so an
    /// explicit unblock recorded in the same second as the failure can still be ordered
    /// against the booking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failed_event_id: Option<u64>,
    /// Terminal outcome, or [`KanbanRunOutcome::Running`] while open.
    pub outcome: KanbanRunOutcome,
    /// Time the run started.
    pub started_at: i64,
    /// Time the run ended, absent while it is open.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<i64>,
    /// Agent profile that claimed the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Metadata persisted with the run.
    #[serde(default)]
    pub metadata: KanbanRunMetadata,
    /// Provider result recorded for the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_result: Option<KanbanWorkerResult>,
    /// Route snapshot captured when the run was claimed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claimed_route: Option<KanbanRoute>,
    /// Post-rotation byte offset of the worker log at launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spawned_log_offset: Option<u64>,
    /// Recorded error text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One explicit or scheduled unblock recorded after a failed run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanUnblock {
    /// Monotonic event identifier.
    pub event_id: u64,
    /// Time the unblock was recorded.
    pub at: i64,
    /// Reason recorded with the unblock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl KanbanUnblock {
    /// Whether a park's own timer produced this unblock.
    #[must_use]
    pub fn is_scheduled_wake(&self) -> bool {
        self.reason.as_deref() == Some(SCHEDULED_WAKE_REASON)
    }
}

/// Card and run state examined by [`KanbanQuotaGuard`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanQuotaTask {
    /// Card identifier.
    pub id: String,
    /// Route currently pinned on the card.
    #[serde(default)]
    pub route: KanbanRoute,
    /// Digest of the current agent model and fallback settings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_route: Option<String>,
    /// Worker log path for CLI runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_log_path: Option<std::path::PathBuf>,
    /// Unblock events recorded for the card.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unblocks: Vec<KanbanUnblock>,
    /// Runs recorded for the card, newest or oldest.
    #[serde(default)]
    pub runs: Vec<KanbanRun>,
}

impl KanbanQuotaTask {
    /// The newest closed run by `(ended_at, id)`.
    #[must_use]
    pub fn latest_closed_run(&self) -> Option<&KanbanRun> {
        self.runs
            .iter()
            .filter(|run| run.ended_at.is_some())
            .max_by_key(|run| (run.ended_at, run.id))
    }
}

/// Read-only worker-log access used by the quota guard.
pub trait KanbanLogSource {
    /// Modification time of `path` in Unix seconds, or `None` when unreadable.
    fn modified_at(&self, path: &Path) -> Option<i64>;

    /// Text from `offset` to the end of the file, capped at `tail_bytes`.
    fn text_from_offset(&self, path: &Path, offset: u64, tail_bytes: usize) -> Option<String>;
}

impl KanbanLogSource for () {
    fn modified_at(&self, _path: &Path) -> Option<i64> {
        None
    }

    fn text_from_offset(&self, _path: &Path, _offset: u64, _tail_bytes: usize) -> Option<String> {
        None
    }
}

/// Worker-log source backed by the filesystem with symlink-safe, bounded opens.
#[derive(Debug, Clone, Copy, Default)]
pub struct FileKanbanLogSource;

impl KanbanLogSource for FileKanbanLogSource {
    fn modified_at(&self, path: &Path) -> Option<i64> {
        let metadata = std::fs::symlink_metadata(path).ok()?;
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            return None;
        }
        let modified = metadata.modified().ok()?;
        let elapsed = modified.duration_since(std::time::UNIX_EPOCH).ok()?;
        i64::try_from(elapsed.as_secs()).ok()
    }

    fn text_from_offset(&self, path: &Path, offset: u64, tail_bytes: usize) -> Option<String> {
        read_worker_log_from_offset(path, offset, tail_bytes).ok()
    }
}

/// Read the current attempt's worker-log slice from `offset`, capped at `tail_bytes`.
///
/// A zero `tail_bytes` uses the hard cap. The file is opened without following a
/// final-component symlink on Unix and must be a regular file. A rotated or shrunken
/// file is read from byte zero. If nothing was appended at or after `offset`, the
/// result is empty. The returned text is never larger
/// than [`MAX_WORKER_LOG_TAIL_BYTES`].
pub fn read_worker_log_from_offset(
    path: &Path,
    offset: u64,
    tail_bytes: usize,
) -> HermesResult<String> {
    let tail = if tail_bytes == 0 {
        MAX_WORKER_LOG_TAIL_BYTES
    } else {
        tail_bytes.min(MAX_WORKER_LOG_TAIL_BYTES)
    };
    let Some(mut file) = open_regular_file_for_read(path, "worker log")? else {
        return Ok(String::new());
    };
    let size = file.metadata()?.len();
    let start = if offset > size { 0 } else { offset };
    if start >= size {
        return Ok(String::new());
    }
    let tail_u64 = u64::try_from(tail).unwrap_or(u64::MAX);
    let read_start = start.max(size.saturating_sub(tail_u64));
    let remaining = size.saturating_sub(read_start);
    file.seek(SeekFrom::Start(read_start))?;
    let mut bytes = Vec::with_capacity(usize::try_from(remaining.min(tail_u64)).unwrap_or(tail));
    let mut reader = file.take(remaining.min(tail_u64));
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > tail {
        bytes.truncate(tail);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Configuration for [`KanbanQuotaGuard`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KanbanQuotaGuard {
    base_cooldown_secs: i64,
    max_cooldown_secs: i64,
    reset_horizon_secs: i64,
    log_tail_bytes: usize,
}

impl Default for KanbanQuotaGuard {
    fn default() -> Self {
        Self {
            base_cooldown_secs: DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
            max_cooldown_secs: DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS,
            reset_horizon_secs: DEFAULT_RATE_LIMIT_RESET_MAX_SECONDS,
            log_tail_bytes: DEFAULT_WORKER_LOG_TAIL_BYTES,
        }
    }
}

impl KanbanQuotaGuard {
    /// Build a guard, clamping the ceiling to at least the base cooldown.
    ///
    /// A base cooldown of zero disables holds entirely.
    #[must_use]
    pub fn new(base_cooldown_secs: i64, max_cooldown_secs: i64, reset_horizon_secs: i64) -> Self {
        let base = base_cooldown_secs.max(0);
        Self {
            base_cooldown_secs: base,
            max_cooldown_secs: max_cooldown_secs.max(base),
            reset_horizon_secs: reset_horizon_secs.max(0),
            log_tail_bytes: DEFAULT_WORKER_LOG_TAIL_BYTES,
        }
    }

    /// Base spacing in seconds.
    #[must_use]
    pub const fn base_cooldown_secs(&self) -> i64 {
        self.base_cooldown_secs
    }

    /// Ceiling in seconds for the doubling fallback.
    #[must_use]
    pub const fn max_cooldown_secs(&self) -> i64 {
        self.max_cooldown_secs
    }

    /// Furthest reset instant treated as authoritative.
    #[must_use]
    pub const fn reset_horizon_secs(&self) -> i64 {
        self.reset_horizon_secs
    }

    /// Bytes read from the current attempt's worker-log tail.
    #[must_use]
    pub const fn log_tail_bytes(&self) -> usize {
        self.log_tail_bytes
    }

    /// Set the worker-log tail budget, clamped to a positive bounded value.
    #[must_use]
    pub fn with_log_tail_bytes(mut self, tail_bytes: usize) -> Self {
        self.log_tail_bytes = if tail_bytes == 0 {
            MAX_WORKER_LOG_TAIL_BYTES
        } else {
            tail_bytes.min(MAX_WORKER_LOG_TAIL_BYTES)
        };
        self
    }

    /// Return the hold reason while `task` must not be re-spawned at `now`.
    ///
    /// The newest closed run must have ended on a provider wall. A changed agent,
    /// provider, or model route, or a deliberate unblock recorded after the run,
    /// releases the hold immediately. Temporary failures use the flat base cooldown.
    /// The task itself always stays ready: this guard only answers whether the next
    /// attempt is spaced.
    pub fn check_respawn_guard<L: KanbanLogSource>(
        &self,
        task: &KanbanQuotaTask,
        now: i64,
        logs: &L,
    ) -> Option<KanbanHoldReason> {
        if self.base_cooldown_secs <= 0 {
            return None;
        }
        let latest = task.latest_closed_run()?;
        if latest.outcome != KanbanRunOutcome::RateLimited {
            return None;
        }
        let ended_at = latest.ended_at?;
        if route_changed(task, latest) {
            return None;
        }
        if unblocked_since(task, latest) {
            return None;
        }
        let elapsed = now.saturating_sub(ended_at);
        let streak = rate_limit_streak(task, latest);
        if let Some(reason) = run_failure_reason(latest)
            && !is_quota_backoff_reason(reason)
        {
            return self.flat_hold(elapsed);
        }
        if let Some(reset) = structured_reset(latest) {
            if reset <= now {
                return (streak > 1 && elapsed < self.base_cooldown_secs)
                    .then_some(KanbanHoldReason::RateLimitCooldown);
            }
            if reset.saturating_sub(now) <= self.reset_horizon_secs {
                return Some(KanbanHoldReason::RateLimitCooldown);
            }
            return self.backoff_hold(elapsed, streak);
        }
        let evidence = self.text_evidence(task, latest, logs);
        if evidence.is_temporary {
            return self.flat_hold(elapsed);
        }
        if let Some(reset) = evidence.reset {
            if now >= reset {
                return (streak > 1 && elapsed < self.base_cooldown_secs)
                    .then_some(KanbanHoldReason::RateLimitCooldown);
            }
            return Some(KanbanHoldReason::RateLimitCooldown);
        }
        self.backoff_hold(elapsed, streak)
    }

    /// Structured reset or a future text reset recorded by one run.
    ///
    /// Text is parsed against the instant the run failed, never against `now`, so a
    /// provider delta such as `(in 6m)` cannot walk the boundary forward on each check.
    #[must_use]
    pub fn reset_instant_for_run<L: KanbanLogSource>(
        &self,
        run: &KanbanRun,
        worker_log_path: Option<&Path>,
        now: i64,
        logs: &L,
    ) -> Option<i64> {
        if run_failure_reason(run).is_some_and(|reason| !is_quota_backoff_reason(reason)) {
            return None;
        }
        if let Some(reset) = structured_reset(run) {
            if reset <= now || reset.saturating_sub(now) <= self.reset_horizon_secs {
                return Some(reset);
            }
            return None;
        }
        let evidence = self.text_evidence_for_run(run, worker_log_path, now, logs);
        if evidence.is_temporary {
            return None;
        }
        evidence.reset
    }

    /// Persist the reset instant found on `run` into its run metadata.
    ///
    /// Returns the stamped instant, or `None` when the run names no usable boundary.
    pub fn stamp_rate_limit_reset<L: KanbanLogSource>(
        &self,
        run: &mut KanbanRun,
        worker_log_path: Option<&Path>,
        now: i64,
        logs: &L,
    ) -> Option<i64> {
        let reset = self.reset_instant_for_run(run, worker_log_path, now, logs)?;
        if reset > 0 {
            run.metadata.quota_resets_at = Some(reset);
            Some(reset)
        } else {
            None
        }
    }

    fn flat_hold(&self, elapsed: i64) -> Option<KanbanHoldReason> {
        (elapsed < self.base_cooldown_secs).then_some(KanbanHoldReason::RateLimitCooldown)
    }

    fn backoff_hold(&self, elapsed: i64, streak: usize) -> Option<KanbanHoldReason> {
        let mut hold = self.base_cooldown_secs;
        for _ in 1..streak {
            if hold >= self.max_cooldown_secs {
                break;
            }
            hold = hold.saturating_mul(2).min(self.max_cooldown_secs);
        }
        (elapsed < hold).then_some(KanbanHoldReason::RateLimitCooldown)
    }

    fn text_evidence<L: KanbanLogSource>(
        &self,
        task: &KanbanQuotaTask,
        run: &KanbanRun,
        logs: &L,
    ) -> KanbanTextEvidence {
        self.text_evidence_for_run(
            run,
            task.worker_log_path.as_deref(),
            run.ended_at.unwrap_or_default(),
            logs,
        )
    }

    fn text_evidence_for_run<L: KanbanLogSource>(
        &self,
        run: &KanbanRun,
        worker_log_path: Option<&Path>,
        fallback_anchor: i64,
        logs: &L,
    ) -> KanbanTextEvidence {
        let mut texts: Vec<String> = Vec::new();
        let mut has_worker_result = false;
        if let Some(result) = run.worker_result.as_ref() {
            has_worker_result = true;
            if !result.last_output.is_empty() {
                texts.push(bounded_text(&result.last_output));
            }
        }
        if !has_worker_result && let Some(path) = worker_log_path {
            if let Some(offset) = run.spawned_log_offset {
                if let Some(text) = logs.text_from_offset(path, offset, self.log_tail_bytes)
                    && !text.is_empty()
                {
                    texts.push(bounded_text(&text));
                }
            } else if logs
                .modified_at(path)
                .is_some_and(|modified| modified >= run.started_at)
                && let Some(text) = logs.text_from_offset(path, 0, self.log_tail_bytes)
                && !text.is_empty()
            {
                texts.push(bounded_text(&text));
            }
        }
        let event_created_at = run
            .worker_result
            .as_ref()
            .and_then(|result| result.created_at);
        let anchor = match (event_created_at, run.ended_at) {
            (Some(left), Some(right)) => left.min(right),
            (Some(left), None) => left,
            (None, Some(right)) => right,
            (None, None) => fallback_anchor,
        };
        let is_temporary = temporary_failure(run_failure_reason(run), &texts);
        let reset = texts
            .iter()
            .filter_map(|text| parse_quota_reset_hint(text.as_str(), anchor))
            .find(|instant| {
                *instant > anchor && instant.saturating_sub(anchor) <= self.reset_horizon_secs
            });
        KanbanTextEvidence {
            reset,
            is_temporary,
        }
    }
}

fn rate_limit_streak(task: &KanbanQuotaTask, latest: &KanbanRun) -> usize {
    let route = run_route_key(latest);
    let mut closed = closed_runs(task);
    closed.truncate(MAX_QUOTA_STREAK_RUNS);
    let mut streak = 0;
    for run in closed {
        if run.outcome != KanbanRunOutcome::RateLimited {
            break;
        }
        if let Some(reason) = run_failure_reason(run)
            && !is_quota_backoff_reason(reason)
        {
            break;
        }
        if run_route_key(run) != route {
            break;
        }
        streak += 1;
    }
    streak
}

fn closed_runs(task: &KanbanQuotaTask) -> Vec<&KanbanRun> {
    let mut runs: Vec<&KanbanRun> = task
        .runs
        .iter()
        .filter(|run| run.ended_at.is_some())
        .collect();
    runs.sort_by_key(|run| std::cmp::Reverse((run.ended_at, run.id)));
    runs
}

fn route_changed(task: &KanbanQuotaTask, latest: &KanbanRun) -> bool {
    let run_agent = latest
        .metadata
        .route
        .agent
        .as_deref()
        .or_else(|| {
            latest
                .claimed_route
                .as_ref()
                .and_then(|route| route.assignee.as_deref())
        })
        .or(latest.profile.as_deref());
    if let Some(booked) = run_agent
        && task.route.assignee.as_deref() != Some(booked)
    {
        return true;
    }
    if let (Some(old_route), Some(new_route)) = (
        latest.metadata.route.agent_route.as_deref(),
        task.agent_route.as_deref(),
    ) && old_route != new_route
    {
        return true;
    }
    let has_override_snapshot = latest.claimed_route.is_some()
        || latest.metadata.route.provider_override.is_some()
        || latest.metadata.route.model_override.is_some();
    if !has_override_snapshot {
        return false;
    }
    let (old_provider, old_model) = match latest.claimed_route.as_ref() {
        Some(route) => (
            route.provider_override.as_deref(),
            route.model_override.as_deref(),
        ),
        None => (
            latest.metadata.route.provider_override.as_deref(),
            latest.metadata.route.model_override.as_deref(),
        ),
    };
    let current = (
        task.route.provider_override.as_deref(),
        task.route.model_override.as_deref(),
    );
    if current == (old_provider, old_model) {
        return false;
    }
    if let (Some(provider), Some(model)) = (
        latest.metadata.route.provider.as_deref(),
        latest.metadata.route.model.as_deref(),
    ) && current == (Some(provider), Some(model))
    {
        return false;
    }
    true
}

struct KanbanTextEvidence {
    reset: Option<i64>,
    is_temporary: bool,
}

fn unblocked_since(task: &KanbanQuotaTask, latest: &KanbanRun) -> bool {
    let Some(ended_at) = latest.ended_at else {
        return false;
    };
    task.unblocks.iter().any(|unblock| {
        if unblock.is_scheduled_wake() {
            return false;
        }
        match latest.failed_event_id {
            Some(failed_event_id) if unblock.at == ended_at => unblock.event_id > failed_event_id,
            Some(_) => unblock.at > ended_at,
            // Older stores do not record the booking event id, so a same-second unblock
            // stays a deliberate release rather than being silently ignored.
            None => unblock.at >= ended_at,
        }
    })
}

fn run_failure_reason(run: &KanbanRun) -> Option<&str> {
    run.metadata
        .failure_reason
        .as_deref()
        .or_else(|| {
            run.worker_result
                .as_ref()
                .and_then(|result| result.failure_reason.as_deref())
        })
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
}

fn structured_reset(run: &KanbanRun) -> Option<i64> {
    let result = run.worker_result.as_ref();
    [
        run.metadata.quota_resets_at,
        result.and_then(|value| value.failure_resets_at),
        result.and_then(|value| value.resets_at),
        result.and_then(|value| value.quota_resets_at),
    ]
    .into_iter()
    .flatten()
    .find(|instant| *instant > 0)
}

fn run_route_key(run: &KanbanRun) -> (Option<&str>, Option<&str>, Option<&str>) {
    let agent = run
        .metadata
        .route
        .agent
        .as_deref()
        .or_else(|| {
            run.claimed_route
                .as_ref()
                .and_then(|route| route.assignee.as_deref())
        })
        .or(run.profile.as_deref());
    let provider = run
        .metadata
        .route
        .provider_override
        .as_deref()
        .or_else(|| {
            run.claimed_route
                .as_ref()
                .and_then(|route| route.provider_override.as_deref())
        })
        .or(run.metadata.route.provider.as_deref());
    let model = run
        .metadata
        .route
        .model_override
        .as_deref()
        .or_else(|| {
            run.claimed_route
                .as_ref()
                .and_then(|route| route.model_override.as_deref())
        })
        .or(run.metadata.route.model.as_deref());
    (agent, provider, model)
}

fn is_quota_backoff_reason(reason: &str) -> bool {
    matches!(
        reason.trim().to_ascii_lowercase().as_str(),
        "rate_limit" | "upstream_rate_limit" | "billing"
    )
}

fn temporary_failure(reason: Option<&str>, texts: &[String]) -> bool {
    if let Some(reason) = reason {
        return !is_quota_backoff_reason(reason);
    }
    let mut joined = String::new();
    let join_limit = MAX_QUOTA_MESSAGE_CHARS.saturating_mul(4);
    for text in texts {
        if joined.len() >= join_limit {
            break;
        }
        joined.push_str(text.as_str());
        joined.push(' ');
    }
    let combined = bounded_lowercase(&joined);
    if combined.is_empty() {
        return false;
    }
    contains_any(&combined, TEMPORARY_MARKERS) && !contains_any(&combined, QUOTA_MARKERS)
}

const QUOTA_MARKERS: &[&str] = &[
    "rate limit",
    "rate-limit",
    "rate_limit",
    "ratelimit",
    "429",
    "402",
    "quota",
    "billing",
    "usage limit",
    "usage_limit",
    "daily limit",
    "weekly limit",
    "credit exhausted",
    "credits exhausted",
    "too many requests",
];

const TEMPORARY_MARKERS: &[&str] = &[
    "500",
    "502",
    "503",
    "504",
    "529",
    "overloaded",
    "server error",
    "server-error",
    "server_error",
    "service unavailable",
    "service-unavailable",
    "service_unavailable",
    "bad gateway",
    "bad-gateway",
    "bad_gateway",
    "timed out",
    "timed-out",
    "timed_out",
    "timedout",
    "timeout",
    "temporarily unavailable",
    "temporarily-unavailable",
    "temporarily_unavailable",
];

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(*needle))
}

fn bounded_text(text: &str) -> String {
    text.chars().take(MAX_QUOTA_MESSAGE_CHARS).collect()
}

fn bounded_lowercase(text: &str) -> String {
    text.chars()
        .take(MAX_QUOTA_MESSAGE_CHARS)
        .map(|character| character.to_ascii_lowercase())
        .collect()
}

/// Characters of preceding text inspected for a limit word before each reset marker.
///
/// Matching upstream's per-match window keeps unrelated prose (`Connection reset by
/// peer`) from consuming the one marker the provider actually used.
const RESET_CONTEXT_CHARS: usize = 90;

/// Parse a provider reset instant from one bounded message, anchored at `anchor`.
///
/// Supported forms are the provider's own `(in 38m)` delta, an RFC 3339 instant, a
/// dated wall clock written month-first (`Nov 20, 3pm (Asia/Tokyo)`) or time-first
/// (`3pm on Nov 20 (Asia/Tokyo)`, `3pm on 2026-11-20 (UTC)`), and a dateless wall
/// clock (`resets 3pm (Asia/Tokyo)`). A delta always wins.
///
/// Every word-boundary `reset` marker is considered with a 90-character preceding
/// context window, so an earlier unrelated marker does not hide the provider's own
/// boundary. A bare clock followed by `on <Mon D>` or `on <YYYY-MM-DD>` is refused:
/// a dated boundary that cannot be parsed must never silently downgrade into today's
/// or tomorrow's clock. Returns `None` for an unbounded message, an unknown zone, an
/// ambiguous clock, or a value that is not after `anchor`.
#[must_use]
pub fn parse_quota_reset_hint(message: &str, anchor: i64) -> Option<i64> {
    if anchor <= 0 || message.is_empty() {
        return None;
    }
    if message.chars().take(MAX_QUOTA_MESSAGE_CHARS + 1).count() > MAX_QUOTA_MESSAGE_CHARS {
        return None;
    }
    let lowered = message.to_ascii_lowercase();
    for (marker, _) in lowered.match_indices("reset") {
        if !is_reset_marker(&lowered, marker) {
            continue;
        }
        let context = preceding_context(&lowered, marker, RESET_CONTEXT_CHARS);
        if !has_limit_context(context) {
            continue;
        }
        let end = clamp_char_boundary(&lowered, marker.saturating_add(320));
        if let Some(instant) = parse_reset_tail(&lowered[marker..end], anchor) {
            return Some(instant);
        }
    }
    None
}

fn parse_reset_tail(tail: &str, anchor: i64) -> Option<i64> {
    if let Some(delta) = parse_provider_delta(tail) {
        return anchor.checked_add(delta);
    }
    if let Some(instant) = parse_iso8601_instant(tail) {
        return (instant > anchor).then_some(instant);
    }
    let offset = zone_offset(tail)?;
    if let Some(instant) = parse_dated_clock(tail, anchor, offset)
        && instant > anchor
    {
        return Some(instant);
    }
    if let Some(instant) = parse_time_first_dated_clock(tail, anchor, offset)
        && instant > anchor
    {
        return Some(instant);
    }
    if let Some(instant) = parse_clock_only(tail, anchor, offset)
        && instant > anchor
    {
        return Some(instant);
    }
    None
}

fn clamp_char_boundary(text: &str, index: usize) -> usize {
    let mut end = index.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

fn is_reset_marker(text: &str, index: usize) -> bool {
    let before_ok = index == 0 || !text.as_bytes()[index - 1].is_ascii_alphanumeric();
    let mut after = index.saturating_add(5);
    if text.as_bytes().get(after) == Some(&b's') {
        after = after.saturating_add(1);
    }
    let after_ok = after >= text.len() || !text.as_bytes()[after].is_ascii_alphanumeric();
    before_ok && after_ok
}

fn preceding_context(text: &str, end: usize, max_chars: usize) -> &str {
    let mut start = end;
    for (seen, (index, _)) in text[..end].char_indices().rev().enumerate() {
        if seen == max_chars {
            break;
        }
        start = index;
    }
    &text[start..end]
}

fn has_limit_context(prefix: &str) -> bool {
    const WORD_MARKERS: &[&str] = &[
        "limit",
        "limits",
        "ratelimit",
        "quota",
        "rate",
        "usage",
        "window",
        "wall",
        "credit",
        "credits",
        "billing",
        "exceed",
        "exceeds",
        "requests",
    ];
    WORD_MARKERS
        .iter()
        .any(|needle| contains_word(prefix, needle))
        || prefix.contains("429")
        || prefix.contains("402")
}

fn contains_word(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(index, _)| {
        let before_ok = index == 0 || !haystack.as_bytes()[index - 1].is_ascii_alphanumeric();
        let after = index.saturating_add(needle.len());
        let after_ok =
            after >= haystack.len() || !haystack.as_bytes()[after].is_ascii_alphanumeric();
        before_ok && after_ok
    })
}

fn parse_provider_delta(tail: &str) -> Option<i64> {
    let marker = tail.find("(in ")?;
    let start = marker.saturating_add(4);
    let end = tail[start..].find(')')?.saturating_add(start);
    parse_duration_seconds(&tail[start..end])
}

fn parse_duration_seconds(raw: &str) -> Option<i64> {
    let bytes = raw.as_bytes();
    let mut index = 0;
    let mut total = 0_i64;
    let mut components = 0;
    while index < bytes.len() {
        while index < bytes.len() && (bytes[index].is_ascii_whitespace() || bytes[index] == b',') {
            index += 1;
        }
        if index >= bytes.len() {
            break;
        }
        let value_start = index;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if value_start == index || index - value_start > 6 {
            return None;
        }
        let value = raw[value_start..index].parse::<i64>().ok()?;
        while index < bytes.len() && bytes[index].is_ascii_whitespace() {
            index += 1;
        }
        let unit = *bytes.get(index)?;
        index += 1;
        let multiplier = match unit {
            b'd' => 86_400,
            b'h' => 3_600,
            b'm' => 60,
            b's' => 1,
            _ => return None,
        };
        total = total.checked_add(value.checked_mul(multiplier)?)?;
        components += 1;
        if components > 4 {
            return None;
        }
    }
    if components == 0 || total <= 0 || total > 366 * 86_400 {
        return None;
    }
    Some(total)
}

fn zone_offset(tail: &str) -> Option<i32> {
    let open = tail.find('(')?;
    let close = tail[open.saturating_add(1)..].find(')')?;
    let label = &tail[open.saturating_add(1)..open.saturating_add(1).saturating_add(close)];
    parse_zone_label(label)
}

fn parse_zone_label(raw: &str) -> Option<i32> {
    let label = raw.trim();
    match label {
        "utc" | "gmt" | "etc/utc" | "z" => Some(0),
        "asia/tokyo" | "asia/seoul" => Some(9 * 3_600),
        "asia/shanghai" | "asia/singapore" | "asia/hong_kong" => Some(8 * 3_600),
        "asia/kolkata" | "asia/calcutta" => Some(5 * 3_600 + 1_800),
        "asia/dubai" => Some(4 * 3_600),
        "asia/karachi" => Some(5 * 3_600),
        "australia/eucla" => Some(8 * 3_600 + 2_700),
        _ => parse_utc_offset(label),
    }
}

fn parse_utc_offset(raw: &str) -> Option<i32> {
    let label = raw
        .strip_prefix("utc")
        .or_else(|| raw.strip_prefix("gmt"))
        .unwrap_or(raw);
    let sign = match label.as_bytes().first().copied() {
        Some(b'+') => 1_i32,
        Some(b'-') => -1_i32,
        _ => return None,
    };
    let body = &label[1..];
    let (hours, minutes) = if let Some((hours, minutes)) = body.split_once(':') {
        (hours, minutes)
    } else if body.len() == 4 && body.is_char_boundary(2) {
        body.split_at(2)
    } else {
        (body, "0")
    };
    if hours.is_empty() || hours.len() > 2 || minutes.len() > 2 {
        return None;
    }
    if !hours.bytes().all(|byte| byte.is_ascii_digit())
        || !minutes.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let hours = hours.parse::<i32>().ok()?;
    let minutes = minutes.parse::<i32>().ok()?;
    if hours > 14 || minutes > 59 {
        return None;
    }
    let seconds = hours
        .checked_mul(3_600)?
        .checked_add(minutes.checked_mul(60)?)?;
    sign.checked_mul(seconds)
}

fn parse_iso8601_instant(tail: &str) -> Option<i64> {
    let bytes = tail.as_bytes();
    let mut index = 0;
    while index + 10 <= bytes.len() {
        if tail.is_char_boundary(index)
            && bytes[index..index + 4].iter().all(u8::is_ascii_digit)
            && bytes[index + 4] == b'-'
            && bytes[index + 5..index + 7].iter().all(u8::is_ascii_digit)
            && bytes[index + 7] == b'-'
            && bytes[index + 8..index + 10].iter().all(u8::is_ascii_digit)
        {
            let end = tail[index..]
                .char_indices()
                .find(|(_, character)| !is_iso_character(*character))
                .map_or(tail.len(), |(offset, _)| index.saturating_add(offset));
            let candidate = tail[index..end].to_ascii_uppercase();
            if candidate.contains('T')
                && candidate.contains(':')
                && let Ok(parsed) = OffsetDateTime::parse(&candidate, &Rfc3339)
            {
                return Some(parsed.unix_timestamp());
            }
        }
        index += 1;
        while index < bytes.len() && !tail.is_char_boundary(index) {
            index += 1;
        }
    }
    None
}

fn is_iso_character(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '-' | ':' | '+' | '.')
}

const MONTHS: [(&str, Month); 12] = [
    ("jan", Month::January),
    ("feb", Month::February),
    ("mar", Month::March),
    ("apr", Month::April),
    ("may", Month::May),
    ("jun", Month::June),
    ("jul", Month::July),
    ("aug", Month::August),
    ("sep", Month::September),
    ("oct", Month::October),
    ("nov", Month::November),
    ("dec", Month::December),
];

fn parse_dated_clock(tail: &str, anchor: i64, offset_seconds: i32) -> Option<i64> {
    let offset = UtcOffset::from_whole_seconds(offset_seconds).ok()?;
    let wall = OffsetDateTime::from_unix_timestamp(anchor)
        .ok()?
        .to_offset(offset);
    for (name, month) in MONTHS {
        for (index, _) in tail.match_indices(name) {
            let before_ok = index == 0 || !tail.as_bytes()[index - 1].is_ascii_alphabetic();
            let after = index.saturating_add(name.len());
            let after_ok = after >= tail.len() || !tail.as_bytes()[after].is_ascii_alphabetic();
            if !before_ok || !after_ok {
                continue;
            }
            let rest = skip_spaces(&tail[after..]);
            let Some((day, rest)) = parse_day(rest) else {
                continue;
            };
            let rest = skip_separators(rest);
            let Some((hour, minute, second, _)) = parse_clock_token(rest) else {
                continue;
            };
            let candidate = wall_epoch(wall.year(), month, day, hour, minute, second, offset)?;
            if candidate > anchor {
                return Some(candidate);
            }
            if let Some(next_year) = wall.year().checked_add(1)
                && let Some(candidate) =
                    wall_epoch(next_year, month, day, hour, minute, second, offset)
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Strip the `reset`/`resets` verb and an optional `at` before a time-first clock.
fn strip_reset_verb(tail: &str) -> Option<&str> {
    let rest = tail.strip_prefix("reset")?;
    let rest = rest.strip_prefix('s').unwrap_or(rest);
    let rest = skip_spaces(rest);
    if let Some(after_at) = rest.strip_prefix("at")
        && after_at.starts_with(|character: char| character.is_ascii_whitespace())
    {
        return Some(skip_spaces(after_at));
    }
    Some(rest)
}

/// Parse the time-first forms `resets 3pm on Nov 20` and `resets at 3pm on 2026-11-20`.
///
/// A zone may sit directly after the clock (`3pm (Asia/Tokyo) on Nov 20`) or after
/// the date (`3pm on Nov 20 (Asia/Tokyo)`); the caller's offset comes from whichever
/// parenthesized zone the tail carries. A month/day without a year rolls into the
/// next year only after the anchor, exactly like the month-first grammar.
fn parse_time_first_dated_clock(tail: &str, anchor: i64, offset_seconds: i32) -> Option<i64> {
    let offset = UtcOffset::from_whole_seconds(offset_seconds).ok()?;
    let wall = OffsetDateTime::from_unix_timestamp(anchor)
        .ok()?
        .to_offset(offset);
    let rest = strip_reset_verb(tail)?;
    let (hour, minute, second, consumed) = parse_clock_token(rest)?;
    let after_clock = skip_parenthesized(&rest[consumed..])?;
    let after_on = after_clock.strip_prefix("on")?;
    if !after_on.starts_with(|character: char| character.is_ascii_whitespace()) {
        return None;
    }
    let date = skip_spaces(after_on);
    let candidate = if let Some((year, month, day)) = parse_iso_date(date) {
        wall_epoch(year, month, day, hour, minute, second, offset)?
    } else {
        let (month, day) = parse_month_day(date)?;
        let this_year = wall_epoch(wall.year(), month, day, hour, minute, second, offset)?;
        if this_year > anchor {
            this_year
        } else {
            wall_epoch(
                wall.year().checked_add(1)?,
                month,
                day,
                hour,
                minute,
                second,
                offset,
            )?
        }
    };
    (candidate > anchor).then_some(candidate)
}

fn parse_iso_date(raw: &str) -> Option<(i32, Month, u8)> {
    let bytes = raw.as_bytes();
    if bytes.len() < 10
        || !all_ascii_digits(&bytes[0..4])
        || bytes[4] != b'-'
        || !all_ascii_digits(&bytes[5..7])
        || bytes[7] != b'-'
        || !all_ascii_digits(&bytes[8..10])
        || bytes.get(10).is_some_and(u8::is_ascii_digit)
    {
        return None;
    }
    let year = raw.get(0..4)?.parse::<i32>().ok()?;
    let month = Month::try_from(raw.get(5..7)?.parse::<u8>().ok()?).ok()?;
    let day = raw.get(8..10)?.parse::<u8>().ok()?;
    Some((year, month, day))
}

fn parse_month_day(raw: &str) -> Option<(Month, u8)> {
    for (name, month) in MONTHS {
        let Some(after) = raw.strip_prefix(name) else {
            continue;
        };
        let after = after.trim_start_matches(|character: char| character.is_ascii_alphabetic());
        let after = after.strip_prefix('.').unwrap_or(after);
        if !after.starts_with(|character: char| character.is_ascii_whitespace()) {
            continue;
        }
        if let Some((day, _)) = parse_day(skip_spaces(after)) {
            return Some((month, day));
        }
    }
    None
}

fn skip_parenthesized(mut raw: &str) -> Option<&str> {
    loop {
        let rest = skip_spaces(raw);
        if !rest.starts_with('(') {
            return Some(rest);
        }
        let close = rest.find(')')?;
        raw = &rest[close.saturating_add(1)..];
    }
}

fn all_ascii_digits(bytes: &[u8]) -> bool {
    bytes.iter().all(u8::is_ascii_digit)
}

fn parse_day(raw: &str) -> Option<(u8, &str)> {
    let bytes = raw.as_bytes();
    let mut index = 0;
    while index < bytes.len() && index < 2 && bytes[index].is_ascii_digit() {
        index += 1;
    }
    if index == 0 {
        return None;
    }
    let day = raw[..index].parse::<u8>().ok()?;
    if !(1..=31).contains(&day) {
        return None;
    }
    if bytes.get(index).is_some_and(u8::is_ascii_digit) {
        return None;
    }
    Some((day, &raw[index..]))
}

fn skip_separators(raw: &str) -> &str {
    raw.trim_start_matches(|character: char| {
        character.is_ascii_whitespace() || character == ',' || character == '.'
    })
}

fn skip_spaces(raw: &str) -> &str {
    raw.trim_start_matches(|character: char| character.is_ascii_whitespace())
}

fn parse_clock_only(tail: &str, anchor: i64, offset_seconds: i32) -> Option<i64> {
    let offset = UtcOffset::from_whole_seconds(offset_seconds).ok()?;
    let wall = OffsetDateTime::from_unix_timestamp(anchor)
        .ok()?
        .to_offset(offset);
    let bytes = tail.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_digit() {
            index += 1;
            continue;
        }
        if index > 0 && bytes[index - 1].is_ascii_alphanumeric() {
            index += 1;
            continue;
        }
        if preceded_by_bare_number(tail, index) {
            index += 1;
            continue;
        }
        if let Some((hour, minute, second, consumed)) = parse_clock_token(&tail[index..]) {
            if has_trailing_on_date(&tail[index.saturating_add(consumed)..]) {
                index = index.saturating_add(consumed.max(1));
                continue;
            }
            let candidate = wall_epoch(
                wall.year(),
                wall.month(),
                wall.day(),
                hour,
                minute,
                second,
                offset,
            )?;
            if candidate > anchor {
                return Some(candidate);
            }
            return candidate.checked_add(86_400);
        }
        index += 1;
    }
    None
}

/// Refuse a date-less clock that is immediately qualified by an `on <date>` marker.
///
/// A well-formed dated boundary is parsed by the dated grammars before this clock
/// fallback runs. If one is still pending here, it was malformed or unreadable, and
/// treating the clock as today/tomorrow would silently move the provider boundary by
/// up to a day. The shapes mirror upstream's trailing-date guard closely enough to
/// cover month names and ISO dates without validating the date itself.
fn has_trailing_on_date(raw: &str) -> bool {
    let Some(after_clock) = skip_parenthesized(raw) else {
        return false;
    };
    let Some(after_on) = after_clock.strip_prefix("on") else {
        return false;
    };
    if !after_on.starts_with(|character: char| character.is_ascii_whitespace()) {
        return false;
    }
    let date = skip_spaces(after_on);
    is_iso_date_shaped(date) || is_month_day_shaped(date)
}

fn is_iso_date_shaped(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    bytes.len() >= 10
        && all_ascii_digits(&bytes[0..4])
        && bytes[4] == b'-'
        && all_ascii_digits(&bytes[5..7])
        && bytes[7] == b'-'
        && all_ascii_digits(&bytes[8..10])
        && !bytes.get(10).is_some_and(u8::is_ascii_digit)
}

fn is_month_day_shaped(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let letters = bytes
        .iter()
        .take_while(|byte| byte.is_ascii_alphabetic())
        .count();
    if !(3..=9).contains(&letters) {
        return false;
    }
    let mut index = letters;
    if bytes.get(index) == Some(&b'.') {
        index = index.saturating_add(1);
    }
    if !bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        return false;
    }
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index = index.saturating_add(1);
    }
    let digits = bytes[index..]
        .iter()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    (1..=2).contains(&digits)
        && !bytes
            .get(index.saturating_add(digits))
            .is_some_and(u8::is_ascii_digit)
}

fn preceded_by_bare_number(tail: &str, index: usize) -> bool {
    let prefix = tail[..index].trim_end();
    let Some(last) = prefix.chars().next_back() else {
        return false;
    };
    if !last.is_ascii_digit() {
        return false;
    }
    let bytes = prefix.as_bytes();
    let mut start = bytes.len();
    while start > 0 && bytes[start - 1].is_ascii_digit() {
        start -= 1;
    }
    let before = prefix[..start].trim_end();
    !before.ends_with(':') && !before.ends_with('-') && !before.ends_with('/')
}

fn parse_clock_token(raw: &str) -> Option<(u8, u8, u8, usize)> {
    let raw = skip_spaces(raw);
    let bytes = raw.as_bytes();
    let mut index = 0;
    while index < bytes.len() && index < 2 && bytes[index].is_ascii_digit() {
        index += 1;
    }
    if index == 0 {
        return None;
    }
    let hour = raw[..index].parse::<u8>().ok()?;
    let mut minute = 0_u8;
    let mut second = 0_u8;
    let mut has_colon = false;
    if bytes.get(index) == Some(&b':') {
        has_colon = true;
        index = index.saturating_add(1);
        let minute_start = index;
        while index < bytes.len() && index - minute_start < 2 && bytes[index].is_ascii_digit() {
            index += 1;
        }
        if index - minute_start != 2 {
            return None;
        }
        minute = raw[minute_start..index].parse::<u8>().ok()?;
        if bytes.get(index) == Some(&b':') {
            index = index.saturating_add(1);
            let second_start = index;
            while index < bytes.len() && index - second_start < 2 && bytes[index].is_ascii_digit() {
                index += 1;
            }
            if index - second_start != 2 {
                return None;
            }
            second = raw[second_start..index].parse::<u8>().ok()?;
        }
    }
    let rest = skip_spaces(&raw[index..]);
    let lowered = rest.to_ascii_lowercase();
    let (meridiem, meridiem_len) = if lowered.starts_with("am") {
        (Some(false), 2)
    } else if lowered.starts_with("pm") {
        (Some(true), 2)
    } else {
        (None, 0)
    };
    if let Some(is_pm) = meridiem {
        if rest
            .as_bytes()
            .get(meridiem_len)
            .is_some_and(u8::is_ascii_alphanumeric)
        {
            return None;
        }
        if !(1..=12).contains(&hour) || minute > 59 || second > 59 {
            return None;
        }
        let hour = match (hour, is_pm) {
            (12, false) => 0,
            (12, true) => 12,
            (hour, false) => hour,
            (hour, true) => hour.saturating_add(12),
        };
        let consumed = index
            .saturating_add(raw[index..].len().saturating_sub(rest.len()))
            .saturating_add(meridiem_len);
        return Some((hour, minute, second, consumed));
    }
    if !has_colon || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    if bytes.get(index).is_some_and(u8::is_ascii_alphanumeric) {
        return None;
    }
    Some((hour, minute, second, index))
}

fn wall_epoch(
    year: i32,
    month: Month,
    day: u8,
    hour: u8,
    minute: u8,
    second: u8,
    offset: UtcOffset,
) -> Option<i64> {
    let date = Date::from_calendar_date(year, month, day).ok()?;
    let time = Time::from_hms(hour, minute, second).ok()?;
    Some(
        PrimitiveDateTime::new(date, time)
            .assume_offset(offset)
            .unix_timestamp(),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::io::Write as _;
    use std::path::Path;

    use tempfile::tempdir;
    use time::{OffsetDateTime, UtcOffset};

    use super::{
        DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS, DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS,
        FileKanbanLogSource, KanbanHoldReason, KanbanLogSource, KanbanQuotaGuard, KanbanQuotaTask,
        KanbanRoute, KanbanRouteSnapshot, KanbanRun, KanbanRunMetadata, KanbanRunOutcome,
        KanbanUnblock, KanbanWorkerResult, MAX_QUOTA_MESSAGE_CHARS, MAX_WORKER_LOG_TAIL_BYTES,
        QUOTA_MARKERS, SCHEDULED_WAKE_REASON, TEMPORARY_MARKERS, parse_quota_reset_hint,
        read_worker_log_from_offset, temporary_failure,
    };

    const TOKYO_SECONDS: i32 = 9 * 3_600;

    fn now() -> i64 {
        OffsetDateTime::now_utc().unix_timestamp()
    }

    fn fixed_instant(raw: &str) -> i64 {
        OffsetDateTime::parse(raw, &time::format_description::well_known::Rfc3339)
            .unwrap()
            .unix_timestamp()
    }

    fn tokyo(instant: i64) -> OffsetDateTime {
        OffsetDateTime::from_unix_timestamp(instant)
            .unwrap()
            .to_offset(UtcOffset::from_whole_seconds(TOKYO_SECONDS).unwrap())
    }

    fn month_name(instant: i64) -> &'static str {
        match tokyo(instant).month() {
            time::Month::January => "Jan",
            time::Month::February => "Feb",
            time::Month::March => "Mar",
            time::Month::April => "Apr",
            time::Month::May => "May",
            time::Month::June => "Jun",
            time::Month::July => "Jul",
            time::Month::August => "Aug",
            time::Month::September => "Sep",
            time::Month::October => "Oct",
            time::Month::November => "Nov",
            time::Month::December => "Dec",
        }
    }

    fn reset_message(instant: i64) -> String {
        let wall = tokyo(instant);
        format!(
            "You've hit your weekly limit disclosed by the provider: resets {} {}, {:02}:{:02}:{:02} (Asia/Tokyo)",
            month_name(instant),
            wall.day(),
            wall.hour(),
            wall.minute(),
            wall.second()
        )
    }

    fn delta_message(minutes_ahead: i64) -> String {
        format!("Limit resets at 09:31 (in {minutes_ahead}m).")
    }

    fn route(assignee: &str, provider: &str, model: &str) -> KanbanRoute {
        KanbanRoute {
            assignee: Some(assignee.to_owned()),
            provider_override: Some(provider.to_owned()),
            model_override: Some(model.to_owned()),
        }
    }

    fn task() -> KanbanQuotaTask {
        KanbanQuotaTask {
            id: "task-1".to_owned(),
            route: route("fixer", "nous", "m1"),
            agent_route: Some("agent-route-one".to_owned()),
            worker_log_path: None,
            unblocks: Vec::new(),
            runs: Vec::new(),
        }
    }

    fn run(id: u64, outcome: KanbanRunOutcome, ended_at: i64) -> KanbanRun {
        KanbanRun {
            id,
            outcome,
            started_at: ended_at.saturating_sub(60),
            ended_at: Some(ended_at),
            profile: Some("fixer".to_owned()),
            metadata: KanbanRunMetadata {
                route: KanbanRouteSnapshot {
                    agent: Some("fixer".to_owned()),
                    provider: Some("nous".to_owned()),
                    model: Some("m1".to_owned()),
                    provider_override: Some("nous".to_owned()),
                    model_override: Some("m1".to_owned()),
                    agent_route: Some("agent-route-one".to_owned()),
                },
                ..KanbanRunMetadata::default()
            },
            claimed_route: Some(route("fixer", "nous", "m1")),
            ..KanbanRun::default()
        }
    }

    fn rate_limited(id: u64, ended_at: i64) -> KanbanRun {
        let mut run = run(id, KanbanRunOutcome::RateLimited, ended_at);
        run.metadata.failure_reason = Some("rate_limit".to_owned());
        run
    }

    fn with_worker_result(mut run: KanbanRun, created_at: i64, last_output: &str) -> KanbanRun {
        run.worker_result = Some(KanbanWorkerResult {
            created_at: Some(created_at),
            failure_reason: Some("rate_limit".to_owned()),
            last_output: last_output.to_owned(),
            ..KanbanWorkerResult::default()
        });
        run
    }

    fn guard() -> KanbanQuotaGuard {
        KanbanQuotaGuard::new(300, 2_400, 14 * 86_400)
    }

    #[derive(Default)]
    struct FakeLogs {
        modified: Option<i64>,
        text: Option<String>,
        reads: Cell<usize>,
        offsets: RefCell<Vec<u64>>,
    }

    impl KanbanLogSource for FakeLogs {
        fn modified_at(&self, _path: &Path) -> Option<i64> {
            self.modified
        }

        fn text_from_offset(&self, _path: &Path, offset: u64, _tail: usize) -> Option<String> {
            self.reads.set(self.reads.get() + 1);
            self.offsets.borrow_mut().push(offset);
            self.text.clone()
        }
    }

    #[test]
    fn hold_honours_the_provider_reset_instant() {
        let started = now();
        let ended = started.saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let mut task = task();
        let mut run = rate_limited(1, ended);
        run.metadata.quota_resets_at = Some(reset);
        task.runs.push(run);
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_sub(3_600), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_add(1), &logs),
            None
        );
    }

    #[test]
    fn hold_reads_a_dateless_weekly_wall() {
        let ended = now().saturating_sub(3_600);
        let reset = ended.saturating_add(6 * 3_600);
        let reset = reset.saturating_sub(reset.rem_euclid(3_600));
        let mut task = task();
        let run = with_worker_result(
            rate_limited(1, ended),
            ended,
            &format!(
                "Provider said: HTTP 429: resets {}{} (Asia/Tokyo)",
                {
                    let wall = tokyo(reset);
                    let hour = wall.hour() % 12;
                    if hour == 0 { 12 } else { hour }
                },
                if tokyo(reset).hour() >= 12 {
                    "pm"
                } else {
                    "am"
                }
            ),
        );
        task.runs.push(run);
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_sub(60), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_add(1), &logs),
            None
        );
    }

    #[test]
    fn hold_reads_the_providers_own_delta() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(38 * 60);
        let mut task = task();
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            ended,
            &delta_message(38),
        ));
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_sub(30), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_add(1), &logs),
            None
        );
    }

    #[test]
    fn hold_recovers_a_hint_the_run_metadata_missed() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let mut task = task();
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            ended,
            &reset_message(reset),
        ));
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_sub(3_600), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
    }

    #[test]
    fn hold_without_a_reset_hint_doubles_to_the_ceiling() {
        let ended = now().saturating_sub(1);
        let mut task = task();
        for id in 1..=4 {
            task.runs.push(rate_limited(id, ended));
        }
        let logs = FakeLogs::default();
        let guard = KanbanQuotaGuard::new(300, 2_400, 14 * 86_400);

        assert_eq!(
            guard.check_respawn_guard(&task, ended.saturating_add(300), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard.check_respawn_guard(&task, ended.saturating_add(2_399), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard.check_respawn_guard(&task, ended.saturating_add(2_401), &logs),
            None
        );
    }

    #[test]
    fn many_quota_walls_hold_at_the_ceiling() {
        let ended = now().saturating_sub(1);
        let mut task = task();
        for id in 1..=12 {
            task.runs.push(rate_limited(id, ended));
        }
        let logs = FakeLogs::default();
        let guard =
            KanbanQuotaGuard::new(300, DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS, 14 * 86_400);

        assert_eq!(
            guard.check_respawn_guard(&task, ended.saturating_add(5 * 3_600), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard.check_respawn_guard(&task, ended.saturating_add(21_601), &logs),
            None
        );
    }

    #[test]
    fn any_other_run_outcome_ends_the_streak() {
        for outcome in [
            KanbanRunOutcome::Completed,
            KanbanRunOutcome::Crashed,
            KanbanRunOutcome::Scheduled,
        ] {
            let ended = now().saturating_sub(1);
            let mut task = task();
            for id in 1..=6 {
                task.runs.push(rate_limited(id, ended.saturating_sub(100)));
            }
            task.runs.push(run(7, outcome, ended));
            let logs = FakeLogs::default();
            assert_eq!(
                guard().check_respawn_guard(&task, ended.saturating_add(301), &logs),
                None
            );
        }
    }

    #[test]
    fn a_plain_crash_is_never_a_quota_wall() {
        let ended = now().saturating_sub(1);
        let mut task = task();
        let mut crash = run(1, KanbanRunOutcome::Crashed, ended);
        crash.metadata.failure_reason = Some("crash".to_owned());
        task.runs.push(crash);
        let logs = FakeLogs::default();
        assert_eq!(
            guard().check_respawn_guard(&task, ended.saturating_add(301), &logs),
            None
        );
    }

    #[test]
    fn a_hint_from_another_run_does_not_park_the_current_one() {
        let latest_ended = now().saturating_sub(10);
        let mut task = task();
        let mut older = rate_limited(1, latest_ended.saturating_sub(3_600));
        older.metadata.quota_resets_at = Some(latest_ended.saturating_add(6 * 3_600));
        task.runs.push(older);
        task.runs.push(rate_limited(2, latest_ended));
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, latest_ended.saturating_add(601), &logs),
            None
        );
    }

    #[test]
    fn a_stale_delta_is_not_re_added_to_the_current_clock() {
        let ended = now().saturating_sub(40 * 60);
        let mut task = task();
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            ended,
            "Provider said: HTTP 429: The usage limit has been reached\n\nLimit resets at 09:31 (in 6m).",
        ));
        let logs = FakeLogs::default();

        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
    }

    #[test]
    fn a_stale_clock_only_boundary_does_not_become_tomorrow() {
        let ended = now().saturating_sub(7 * 3_600);
        let reset = ended.saturating_add(6 * 3_600);
        let mut task = task();
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            ended,
            &format!(
                "You've hit your weekly limit: resets {:02}:{:02}:{:02} (Asia/Tokyo)",
                tokyo(reset).hour(),
                tokyo(reset).minute(),
                tokyo(reset).second()
            ),
        ));
        let logs = FakeLogs::default();

        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
    }

    #[test]
    fn an_expired_structured_reset_keeps_base_spacing_on_a_long_streak() {
        let ended = now().saturating_sub(20);
        let reset = ended.saturating_add(120);
        let mut task = task();
        for id in 1..=3 {
            task.runs.push(rate_limited(id, ended.saturating_sub(100)));
        }
        let mut latest = rate_limited(4, ended);
        latest.metadata.quota_resets_at = Some(reset);
        task.runs.push(latest);
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, reset.saturating_add(1), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        assert_eq!(
            guard().check_respawn_guard(&task, ended.saturating_add(301), &logs),
            None
        );
    }

    #[test]
    fn a_structured_reset_that_passed_does_not_fall_through_to_text() {
        let ended = now().saturating_sub(3_600);
        let mut task = task();
        let mut run = with_worker_result(
            rate_limited(1, ended),
            ended,
            &reset_message(ended.saturating_add(6 * 3_600)),
        );
        run.metadata.quota_resets_at = Some(ended.saturating_sub(10));
        task.runs.push(run);
        let logs = FakeLogs::default();

        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
    }

    #[test]
    fn text_only_resets_anchor_at_the_worker_result_event_time() {
        let event_time = now().saturating_sub(900);
        let reset = event_time.saturating_add(120);
        let ended = event_time.saturating_add(900);
        let message = reset_message(reset);
        let mut task = task();
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            event_time,
            &message,
        ));
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, event_time.saturating_add(900), &logs),
            None
        );
    }

    #[test]
    fn a_current_worker_result_blocks_a_stale_log_fallback() {
        let ended = now().saturating_sub(3_600);
        let mut task = task();
        task.worker_log_path = Some("/logs/task.log".into());
        task.runs.push(with_worker_result(
            rate_limited(1, ended),
            ended,
            "Provider said: HTTP 429: too many requests",
        ));
        let logs = FakeLogs {
            modified: Some(ended.saturating_add(10)),
            text: Some(reset_message(ended.saturating_add(6 * 3_600))),
            ..FakeLogs::default()
        };

        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
        assert_eq!(logs.reads.get(), 0);
    }

    #[test]
    fn a_worker_log_older_than_the_failed_run_is_not_read() {
        let ended = now().saturating_sub(60);
        let mut task = task();
        task.worker_log_path = Some("/logs/task.log".into());
        task.runs.push(rate_limited(1, ended));
        let logs = FakeLogs {
            modified: Some(ended.saturating_sub(120)),
            text: Some(reset_message(ended.saturating_add(6 * 3_600))),
            ..FakeLogs::default()
        };
        let run = task.latest_closed_run().unwrap();
        assert_eq!(
            guard().reset_instant_for_run(run, task.worker_log_path.as_deref(), now(), &logs),
            None
        );
        assert_eq!(logs.reads.get(), 0);
    }

    #[test]
    fn an_explicit_unblock_releases_the_hold_but_a_timer_wake_does_not() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let logs = FakeLogs::default();
        for reason in [None, Some("topped up".to_owned())] {
            let mut task = task();
            let mut run = rate_limited(1, ended);
            run.metadata.quota_resets_at = Some(reset);
            task.runs.push(run);
            task.unblocks.push(KanbanUnblock {
                event_id: 2,
                at: ended.saturating_add(10),
                reason,
            });
            assert_eq!(
                guard().check_respawn_guard(&task, now(), &logs),
                None,
                "a deliberate unblock must release the hold"
            );
        }

        let mut task = task();
        let mut run = rate_limited(1, ended);
        run.metadata.quota_resets_at = Some(reset);
        task.runs.push(run);
        task.unblocks.push(KanbanUnblock {
            event_id: 2,
            at: ended.saturating_add(10),
            reason: Some(SCHEDULED_WAKE_REASON.to_owned()),
        });
        assert_eq!(
            guard().check_respawn_guard(&task, now(), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
    }

    #[test]
    fn a_route_change_releases_the_hold_but_a_no_op_re_pin_does_not() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let logs = FakeLogs::default();

        let mut noop = task();
        let mut run = rate_limited(1, ended);
        run.metadata.quota_resets_at = Some(reset);
        noop.runs.push(run.clone());
        assert_eq!(
            guard().check_respawn_guard(&noop, now(), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );

        let mut provider_change = task();
        provider_change.route = route("fixer", "kimi", "k2");
        provider_change.runs.push(run.clone());
        assert_eq!(
            guard().check_respawn_guard(&provider_change, now(), &logs),
            None
        );

        let mut agent_change = task();
        agent_change.route = route("security", "nous", "m1");
        agent_change.runs.push(run.clone());
        assert_eq!(
            guard().check_respawn_guard(&agent_change, now(), &logs),
            None
        );

        let mut runtime_re_pin = task();
        runtime_re_pin.route = route("fixer", "nous", "m1");
        runtime_re_pin.runs.push(run);
        assert_eq!(
            guard().check_respawn_guard(&runtime_re_pin, now(), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
    }

    #[test]
    fn changing_the_agents_own_model_settings_releases_the_hold() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let mut task = task();
        let mut run = rate_limited(1, ended);
        run.metadata.quota_resets_at = Some(reset);
        task.runs.push(run);
        let logs = FakeLogs::default();

        assert_eq!(
            guard().check_respawn_guard(&task, now(), &logs),
            Some(KanbanHoldReason::RateLimitCooldown)
        );
        task.agent_route = Some("agent-route-two".to_owned());
        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
    }

    #[test]
    fn temporary_provider_failures_stay_on_the_flat_cooldown() {
        for reason in ["server_error", "overloaded", "timeout"] {
            let ended = now().saturating_sub(1);
            let mut task = task();
            for id in 1..=8 {
                let mut run = rate_limited(id, ended);
                run.metadata.failure_reason = Some(reason.to_owned());
                run.worker_result = Some(KanbanWorkerResult {
                    failure_reason: Some(reason.to_owned()),
                    last_output: "HTTP 503 Service Unavailable - upstream overloaded".to_owned(),
                    ..KanbanWorkerResult::default()
                });
                task.runs.push(run);
            }
            let logs = FakeLogs::default();
            assert_eq!(
                guard().check_respawn_guard(&task, ended.saturating_add(299), &logs),
                Some(KanbanHoldReason::RateLimitCooldown)
            );
            assert_eq!(
                guard().check_respawn_guard(&task, ended.saturating_add(301), &logs),
                None
            );
        }
    }

    #[test]
    fn worker_log_offsets_read_only_the_current_attempts_slice() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("task.log");
        let first = reset_message(now().saturating_add(11 * 3_600));
        std::fs::write(&path, format!("{first}\n")).unwrap();
        let offset = std::fs::metadata(&path).unwrap().len();
        let second_reset = now().saturating_add(2 * 3_600);
        let second = delta_message(120);
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(second.as_bytes()).unwrap();
        file.write_all(b"\n").unwrap();
        let text = read_worker_log_from_offset(&path, offset, 4_000).unwrap();
        assert!(!text.contains("weekly limit"));
        assert!(text.contains("(in 120m)"));
        let parsed = parse_quota_reset_hint(&text, now());
        assert!(parsed.is_some_and(|instant| { instant.abs_diff(second_reset) <= 120 }));

        let bounded = read_worker_log_from_offset(&path, 0, 32).unwrap();
        assert!(bounded.len() <= 32);
    }

    #[cfg(unix)]
    #[test]
    fn worker_log_reader_refuses_symlinks() {
        let directory = tempdir().unwrap();
        let target = directory.path().join("target.log");
        std::fs::write(&target, "text").unwrap();
        let link = directory.path().join("link.log");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(read_worker_log_from_offset(&link, 0, 4_000).is_err());
    }

    #[test]
    fn worker_log_reader_caps_the_tail_budget() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("task.log");
        std::fs::write(&path, vec![b'a'; MAX_WORKER_LOG_TAIL_BYTES + 4_096]).unwrap();
        let text = read_worker_log_from_offset(&path, 0, usize::MAX).unwrap();
        assert_eq!(text.len(), MAX_WORKER_LOG_TAIL_BYTES);
    }

    #[test]
    fn time_first_dated_resets_keep_their_calendar_day() {
        let anchor = fixed_instant("2026-11-19T00:00:00Z");
        let tokyo_epoch = fixed_instant("2026-11-20T06:00:00Z");
        for message in [
            "You've hit your weekly limit: resets 3pm on Nov 20 (Asia/Tokyo)",
            "You've hit your weekly limit: resets at 3pm (Asia/Tokyo) on Nov 20",
        ] {
            assert_eq!(
                parse_quota_reset_hint(message, anchor),
                Some(tokyo_epoch),
                "{message}"
            );
        }
        assert_eq!(
            parse_quota_reset_hint(
                "Weekly usage limit resets 3:30pm on 2026-11-20 (UTC)",
                anchor
            ),
            Some(fixed_instant("2026-11-20T15:30:00Z"))
        );
    }

    #[test]
    fn malformed_trailing_dates_never_downgrade_to_a_bare_clock() {
        let anchor = fixed_instant("2026-11-19T00:00:00Z");
        for message in [
            "Usage limit resets at 3pm on Nov 99 (Asia/Tokyo)",
            "Usage limit resets at 3pm on 2026-13-40 (UTC)",
            "Usage limit resets at 3pm (Asia/Tokyo) on November 99",
            "Usage limit resets at 3pm on Nope 20 (UTC)",
        ] {
            assert_eq!(parse_quota_reset_hint(message, anchor), None, "{message}");
        }
        assert!(parse_quota_reset_hint("Usage limit resets at 3pm (Asia/Tokyo)", anchor).is_some());
    }

    #[test]
    fn parser_skips_an_unrelated_reset_marker_and_reads_the_limited_one() {
        let anchor = fixed_instant("2026-11-19T00:00:00Z");
        let message = "Connection reset by peer while streaming. \
                       The provider usage limit resets Nov 20, 3pm (Asia/Tokyo)";
        assert_eq!(
            parse_quota_reset_hint(message, anchor),
            Some(fixed_instant("2026-11-20T06:00:00Z"))
        );

        let outside_window = format!(
            "Connection reset by peer. usage limit{}resets Nov 20, 3pm (Asia/Tokyo)",
            " ".repeat(100)
        );
        assert_eq!(parse_quota_reset_hint(&outside_window, anchor), None);
    }

    #[test]
    fn marker_lists_cover_hyphenated_and_collapsed_spellings() {
        for marker in [
            "rate-limit",
            "rate_limit",
            "server-error",
            "server_error",
            "timedout",
            "timed-out",
            "credit exhausted",
        ] {
            assert!(
                QUOTA_MARKERS.contains(&marker) || TEMPORARY_MARKERS.contains(&marker),
                "{marker}"
            );
        }
        assert!(!temporary_failure(
            None,
            &["HTTP 429 rate-limit".to_owned()]
        ));
        assert!(!temporary_failure(
            None,
            &["usage credit exhausted".to_owned()]
        ));
        for text in [
            "upstream returned 503 server-error",
            "upstream timed-out",
            "upstream timedout",
        ] {
            assert!(temporary_failure(None, &[text.to_owned()]), "{text}");
        }
    }

    #[test]
    fn same_second_unblocks_are_ordered_by_event_id() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let logs = FakeLogs::default();
        let mut task = task();
        let mut run = rate_limited(1, ended);
        run.failed_event_id = Some(10);
        run.metadata.quota_resets_at = Some(reset);
        task.runs.push(run);

        task.unblocks.push(KanbanUnblock {
            event_id: 10,
            at: ended,
            reason: Some("topped up".to_owned()),
        });
        assert_eq!(
            guard().check_respawn_guard(&task, now(), &logs),
            Some(KanbanHoldReason::RateLimitCooldown),
            "an unblock ordered at the failure event itself must not release the hold"
        );

        task.unblocks[0].event_id = 11;
        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);

        task.unblocks[0].event_id = 1;
        task.unblocks[0].at = ended.saturating_add(1);
        assert_eq!(guard().check_respawn_guard(&task, now(), &logs), None);
    }

    #[test]
    fn reset_instant_for_run_checks_temporary_failure_before_structured_resets() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let mut run = rate_limited(1, ended);
        run.metadata.quota_resets_at = Some(reset);
        run.metadata.failure_reason = Some("timeout".to_owned());
        let logs = FakeLogs::default();

        assert_eq!(
            guard().reset_instant_for_run(&run, None, now(), &logs),
            None
        );

        run.metadata.failure_reason = Some("rate_limit".to_owned());
        assert_eq!(
            guard().reset_instant_for_run(&run, None, now(), &logs),
            Some(reset)
        );
    }

    #[test]
    fn the_reset_parser_is_bounded_and_rejects_ambiguous_clocks() {
        let anchor = now();
        let oversized = "resets 3pm (Asia/Tokyo)".repeat(MAX_QUOTA_MESSAGE_CHARS);
        assert_eq!(parse_quota_reset_hint(&oversized, anchor), None);
        assert_eq!(
            parse_quota_reset_hint("Limit resets at 20 02:00 (Asia/Tokyo)", anchor),
            None
        );
        assert_eq!(
            parse_quota_reset_hint("Limit resets at 3pm (Unknown/Zone)", anchor),
            None
        );
        assert_eq!(
            parse_quota_reset_hint("a fragment resets 3pm (Asia/Tokyo)", anchor),
            None
        );
    }

    #[test]
    fn reset_parser_reads_rfc3339_and_rejects_past_instants() {
        let anchor = now();
        let future = OffsetDateTime::from_unix_timestamp(anchor.saturating_add(3_600))
            .unwrap()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap();
        let message = format!("Usage limit reached; resets {future}");
        assert_eq!(
            parse_quota_reset_hint(&message, anchor),
            Some(anchor.saturating_add(3_600))
        );
        let past = OffsetDateTime::from_unix_timestamp(anchor.saturating_sub(3_600))
            .unwrap()
            .format(&time::format_description::well_known::Rfc3339)
            .unwrap();
        let message = format!("Usage limit reached; resets {past}");
        assert_eq!(parse_quota_reset_hint(&message, anchor), None);
    }

    #[test]
    fn stamping_persists_the_reset_instant_on_the_failed_run() {
        let ended = now().saturating_sub(60);
        let reset = ended.saturating_add(6 * 3_600);
        let mut run = with_worker_result(rate_limited(1, ended), ended, &reset_message(reset));
        let logs = FakeLogs::default();
        let stamped = guard().stamp_rate_limit_reset(&mut run, None, ended, &logs);
        assert_eq!(stamped, Some(reset));
        assert_eq!(run.metadata.quota_resets_at, Some(reset));
    }

    #[test]
    fn zero_base_cooldown_disables_holds() {
        let ended = now().saturating_sub(1);
        let mut task = task();
        task.runs.push(rate_limited(1, ended));
        let logs = FakeLogs::default();
        let disabled = KanbanQuotaGuard::new(0, 0, 14 * 86_400);
        assert_eq!(disabled.check_respawn_guard(&task, ended, &logs), None);
        assert_eq!(disabled.base_cooldown_secs(), 0);
        assert_eq!(
            DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS,
            KanbanQuotaGuard::default().base_cooldown_secs()
        );
        assert_eq!(
            DEFAULT_RATE_LIMIT_MAX_COOLDOWN_SECONDS,
            KanbanQuotaGuard::default().max_cooldown_secs()
        );
        let directory = tempdir().unwrap();
        let missing = directory.path().join("missing.log");
        assert_eq!(FileKanbanLogSource.modified_at(&missing), None);
    }
}
