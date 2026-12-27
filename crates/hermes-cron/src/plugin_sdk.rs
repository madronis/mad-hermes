//! Plugin-owned cron read and narrow scheduling services.
//!
//! Ordinary reads see only jobs created by the calling plugin. The one delivery
//! exception is intentional: `delivery_platforms(Some(id))` reads any saved job
//! in the same profile, then returns only lower-case platform names, never a
//! target or chat. `ensure_named` serializes per `(profile, plugin, name)` within
//! this process; a finished one-time job disappears after the configured
//! retention window and is then created again on the next call.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use hermes_core::{HermesError, HermesResult};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

use crate::store::normalize_enabled_toolsets;
use crate::{
    CronExpr, normalize_skill_refs, parse_schedule_input,
    scheduler::{
        MAX_CRON_NAME_BYTES, MAX_CRON_PROMPT_BYTES, MAX_CRON_SCHEDULE_BYTES, MAX_CRON_TARGET_BYTES,
        validate_prompt_text, validate_target_format,
    },
};

/// Default days a completed one-time job remains visible to `ensure_named`.
pub const COMPLETED_RETENTION_DAYS: i64 = 7;
const SECONDS_PER_DAY: i64 = 86_400;
const MAX_JOBS_PER_PLUGIN: usize = 4096;

/// One plugin-owned cron job as the SDK exposes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginCronJob {
    /// Stable job identifier.
    pub id: String,
    /// Exact human-readable name.
    pub name: String,
    /// Schedule expression or supported friendly schedule.
    pub schedule: String,
    /// Prompt sent when the job runs.
    pub prompt: String,
    /// Delivery selector, defaulting to the calling chat or local output.
    pub deliver: Option<String>,
    /// Unique skill references in declaration order.
    pub skills: Vec<String>,
    /// Optional run limit.
    pub repeat: Option<u32>,
    /// Whether the scheduler may fire this job.
    pub enabled: bool,
    /// Next occurrence as supplied by the host scheduler.
    pub next_run_at: Option<String>,
    /// Previous occurrence.
    pub last_run_at: Option<String>,
    /// Status of the latest run.
    pub last_status: Option<String>,
    /// IANA zone override, or `None` for the profile default.
    pub timezone: Option<String>,
    /// Profile-local directory for this job's run output.
    pub output_dir: String,
    /// Why the job was paused, when supplied.
    pub paused_reason: Option<String>,
    /// Optional toolset allowlist; `Some([])` means no toolsets.
    pub enabled_toolsets: Option<Vec<String>>,
    /// Plugin that created this job.
    pub owner_plugin: String,
    /// Completion timestamp used for retention checks.
    pub finished_at_epoch: Option<i64>,
    /// Non-secret routing platforms associated with this job.
    pub delivery_platforms: BTreeSet<String>,
}

impl PluginCronJob {
    /// Whether this finished job has passed its completed-retention boundary.
    pub fn expired_at(&self, now_epoch: i64, retention_days: i64) -> bool {
        let Some(finished) = self.finished_at_epoch else {
            return false;
        };
        retention_days >= 0
            && finished
                .checked_add(retention_days.saturating_mul(SECONDS_PER_DAY))
                .is_some_and(|deadline| deadline <= now_epoch)
    }
}

/// Every optional field accepted when creating a job.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CronCreateOptions {
    /// Optional name; `ensure_named` requires it.
    pub name: Option<String>,
    /// Delivery selector.
    pub deliver: Option<String>,
    /// Unique skill references, normalized in first-occurrence order.
    pub skills: Vec<String>,
    /// Optional run limit.
    pub repeat: Option<u32>,
    /// Save the job paused and do not register it.
    pub paused: bool,
    /// Reason recorded with the pause; requires `paused`.
    pub paused_reason: Option<String>,
    /// IANA timezone override understood by the host scheduler.
    pub timezone: Option<String>,
    /// `None` is unrestricted, `Some([])` explicitly disables every toolset.
    pub enabled_toolsets: Option<Vec<String>>,
}

/// Backend errors private to the host, never used as read-empty signals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronBackendError(pub String);

/// Host adapter for one profile's cron store and scheduler.
pub trait PluginCronBackend: Send + Sync {
    /// Get one job in this profile, whoever created it.
    fn get(&self, job_id: &str) -> Result<Option<PluginCronJob>, CronBackendError>;
    /// List all jobs in this profile; the facade enforces owner visibility.
    fn list(&self) -> Result<Vec<PluginCronJob>, CronBackendError>;
    /// Save and possibly register a job. A registration failure is not undone.
    fn create(
        &self,
        owner: &str,
        schedule: &str,
        prompt: &str,
        options: &CronCreateOptions,
    ) -> Result<PluginCronJob, CronBackendError>;
    /// Re-register an existing enabled job after an earlier registration attempt.
    fn register(&self, job: &PluginCronJob) -> Result<(), CronBackendError>;
    /// Preview a schedule without persisting it, with an explicit current time.
    fn preview(
        &self,
        schedule: &str,
        timezone: Option<&str>,
        now: OffsetDateTime,
    ) -> Result<Option<String>, CronBackendError>;
    /// Whether a scheduled run may create jobs in this profile.
    fn agent_scheduling_allowed(&self) -> bool;
    /// Job currently executing this callback, when it is a scheduled run.
    fn current_execution(&self) -> Option<String>;
}

/// Public cron service errors with no host paths or backend details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CronServiceError {
    /// Invalid schedule, name, timezone, pause, or toolsets.
    Validation(String),
    /// More than one owned job has the requested name.
    Ambiguous(String),
    /// This scheduled run is not allowed to create jobs.
    SchedulingForbidden,
    /// A job was saved but its scheduler registration failed.
    RegistrationFailed,
    /// The store failed closed; a missing or unauthorized job is not an error.
    StoreUnavailable,
}

impl fmt::Display for CronServiceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(message) | Self::Ambiguous(message) => formatter.write_str(message),
            Self::SchedulingForbidden => formatter.write_str(
                "scheduled runs in this profile may not create cron jobs (cron.allow_agent_scheduling)",
            ),
            Self::RegistrationFailed => formatter.write_str(
                "the cron job was saved but its scheduler registration failed",
            ),
            Self::StoreUnavailable => formatter.write_str("the profile's cron store is unavailable"),
        }
    }
}

impl std::error::Error for CronServiceError {}

/// Result of a plugin cron service call.
pub type CronServiceResult<T> = Result<T, CronServiceError>;

impl From<CronBackendError> for CronServiceError {
    fn from(_: CronBackendError) -> Self {
        Self::StoreUnavailable
    }
}

/// Read and scheduling facade for one `(profile, plugin)` pair.
pub struct PluginCronService {
    profile: String,
    plugin: String,
    backend: Arc<dyn PluginCronBackend>,
}

impl fmt::Debug for PluginCronService {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PluginCronService")
            .field("plugin", &self.plugin)
            .finish_non_exhaustive()
    }
}

impl PluginCronService {
    /// Bind one plugin to an already profile-scoped backend.
    pub fn new(
        profile: impl Into<String>,
        plugin: impl Into<String>,
        backend: Arc<dyn PluginCronBackend>,
    ) -> HermesResult<Self> {
        let profile = profile.into();
        let plugin = plugin.into();
        for (field, value) in [("profile", &profile), ("plugin", &plugin)] {
            if value.is_empty()
                || value.len() > 256
                || value.chars().any(char::is_control)
                || value.trim() != value
            {
                return Err(HermesError::Validation(format!(
                    "invalid cron {field} identity"
                )));
            }
        }
        Ok(Self {
            profile,
            plugin,
            backend,
        })
    }

    /// Get exactly one of this plugin's jobs; any other ID reads as absent.
    pub fn get(&self, job_id: &str) -> CronServiceResult<Option<PluginCronJob>> {
        Ok(self
            .backend
            .get(job_id)?
            .filter(|job| job.owner_plugin == self.plugin))
    }

    /// List this plugin's jobs, including paused and retained finished ones.
    pub fn list(&self) -> CronServiceResult<Vec<PluginCronJob>> {
        let mut jobs: Vec<PluginCronJob> = self
            .backend
            .list()?
            .into_iter()
            .filter(|job| job.owner_plugin == self.plugin)
            .collect();
        jobs.truncate(MAX_JOBS_PER_PLUGIN);
        Ok(jobs)
    }

    /// Whether a scheduled run may create jobs here.
    pub fn agent_scheduling_allowed(&self) -> bool {
        self.backend.agent_scheduling_allowed()
    }

    fn require_scheduling(&self) -> CronServiceResult<()> {
        if self.backend.current_execution().is_some() && !self.agent_scheduling_allowed() {
            return Err(CronServiceError::SchedulingForbidden);
        }
        Ok(())
    }

    /// Save and schedule a new owned job with all optional creation fields.
    pub fn create(
        &self,
        schedule: &str,
        prompt: &str,
        options: &CronCreateOptions,
    ) -> CronServiceResult<PluginCronJob> {
        self.require_scheduling()?;
        let options = validate_and_normalize_create(schedule, prompt, options)?;
        self.backend
            .create(&self.plugin, schedule, prompt, &options)
            .map_err(|_| CronServiceError::RegistrationFailed)
    }

    /// Find a retained owned job by exact name, or create it atomically in-process.
    pub fn ensure_named(
        &self,
        name: &str,
        schedule: &str,
        prompt: &str,
        options: &CronCreateOptions,
        now_epoch: i64,
        completed_retention_days: i64,
    ) -> CronServiceResult<PluginCronJob> {
        validate_name(name)?;
        self.require_scheduling()?;
        let lock = naming_lock(&self.profile, &self.plugin, name)?;
        let _guard = lock
            .lock()
            .map_err(|_| CronServiceError::StoreUnavailable)?;
        let found: Vec<PluginCronJob> = self
            .backend
            .list()?
            .into_iter()
            .filter(|job| {
                job.owner_plugin == self.plugin
                    && job.name == name
                    && !job.expired_at(now_epoch, completed_retention_days)
            })
            .collect();
        if found.len() > 1 {
            return Err(CronServiceError::Ambiguous(format!(
                "this plugin has {} cron jobs named {name:?}",
                found.len()
            )));
        }
        if let Some(job) = found.first() {
            if job.enabled {
                self.backend
                    .register(job)
                    .map_err(|_| CronServiceError::RegistrationFailed)?;
            }
            return Ok(job.clone());
        }
        let options = CronCreateOptions {
            name: Some(name.to_owned()),
            ..options.clone()
        };
        self.create(schedule, prompt, &options)
    }

    /// Preview a future occurrence as RFC 3339, without saving anything.
    pub fn preview_next_run(
        &self,
        schedule: &str,
        timezone: Option<&str>,
        now: OffsetDateTime,
    ) -> CronServiceResult<Option<String>> {
        if schedule.trim().is_empty()
            || schedule.len() > MAX_CRON_SCHEDULE_BYTES
            || schedule.chars().any(char::is_control)
        {
            return Err(CronServiceError::Validation(
                "a valid schedule and optional timezone are required".to_owned(),
            ));
        }
        let timezone = normalize_timezone(timezone)?;
        Ok(self.backend.preview(schedule, timezone.as_deref(), now)?)
    }

    /// Lower-case platforms receiving output, sorted and free of chat targets.
    pub fn delivery_platforms(
        &self,
        job_id: Option<&str>,
    ) -> CronServiceResult<Option<Vec<String>>> {
        let Some(id) = job_id
            .map(str::to_owned)
            .or_else(|| self.backend.current_execution())
        else {
            return Ok(None);
        };
        let Some(job) = self.backend.get(&id)? else {
            return Ok(None);
        };
        let mut platforms: Vec<String> = job
            .delivery_platforms
            .into_iter()
            .map(|platform| platform.to_lowercase())
            .collect();
        platforms.sort();
        platforms.dedup();
        Ok(Some(platforms))
    }
}

fn validate_name(name: &str) -> CronServiceResult<()> {
    if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
        return Err(CronServiceError::Validation(
            "a job name must be non-empty with no surrounding whitespace or controls".to_owned(),
        ));
    }
    Ok(())
}

fn validate_create(schedule: &str, options: &CronCreateOptions) -> CronServiceResult<()> {
    if schedule.trim().is_empty()
        || schedule.len() > MAX_CRON_SCHEDULE_BYTES
        || schedule.chars().any(char::is_control)
    {
        return Err(CronServiceError::Validation(
            "schedule must be valid text".to_owned(),
        ));
    }
    if let Some(name) = &options.name {
        validate_name(name)?;
    }
    if !options.paused && options.paused_reason.is_some() {
        return Err(CronServiceError::Validation(
            "paused_reason requires a paused job".to_owned(),
        ));
    }
    let _ = normalize_timezone(options.timezone.as_deref())?;
    Ok(())
}

/// Validate every create option and return the normalized form the backend and
/// scheduler must persist.
fn validate_and_normalize_create(
    schedule: &str,
    prompt: &str,
    options: &CronCreateOptions,
) -> CronServiceResult<CronCreateOptions> {
    validate_create(schedule, options)?;
    if prompt.trim().is_empty() {
        return Err(CronServiceError::Validation(
            "prompt must not be empty".to_owned(),
        ));
    }
    if prompt.len() > MAX_CRON_PROMPT_BYTES {
        return Err(CronServiceError::Validation(format!(
            "prompt exceeds maximum length of {MAX_CRON_PROMPT_BYTES} bytes"
        )));
    }
    validate_prompt_text(prompt)
        .map_err(|error| CronServiceError::Validation(error.to_string()))?;

    Ok(CronCreateOptions {
        name: options.name.clone(),
        deliver: normalize_delivery(options.deliver.as_deref())?,
        skills: normalize_skills(&options.skills)?,
        repeat: options.repeat,
        paused: options.paused,
        paused_reason: normalize_paused_reason(options.paused_reason.as_deref())?,
        timezone: normalize_timezone(options.timezone.as_deref())?,
        enabled_toolsets: normalize_toolsets(options.enabled_toolsets.as_deref())?,
    })
}

fn normalize_delivery(value: Option<&str>) -> CronServiceResult<Option<String>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CronServiceError::Validation(
            "delivery must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_CRON_TARGET_BYTES {
        return Err(CronServiceError::Validation(format!(
            "delivery exceeds maximum length of {MAX_CRON_TARGET_BYTES} bytes"
        )));
    }
    validate_target_format("cron job delivery", trimmed)
        .map_err(|error| CronServiceError::Validation(error.to_string()))?;
    Ok(Some(trimmed.to_owned()))
}

fn normalize_skills(skills: &[String]) -> CronServiceResult<Vec<String>> {
    let mut normalized = Vec::new();
    for raw in skills {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() > MAX_CRON_NAME_BYTES {
            return Err(CronServiceError::Validation(format!(
                "skill reference exceeds maximum length of {MAX_CRON_NAME_BYTES} bytes"
            )));
        }
        validate_target_format("cron job skill", trimmed)
            .map_err(|error| CronServiceError::Validation(error.to_string()))?;
        if !normalized
            .iter()
            .any(|existing: &String| existing.as_str() == trimmed)
        {
            normalized.push(trimmed.to_owned());
        }
    }
    Ok(normalized)
}

fn normalize_timezone(value: Option<&str>) -> CronServiceResult<Option<String>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CronServiceError::Validation(
            "a timezone must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_CRON_NAME_BYTES {
        return Err(CronServiceError::Validation(format!(
            "timezone exceeds maximum length of {MAX_CRON_NAME_BYTES} bytes"
        )));
    }
    if !trimmed.chars().all(|character| {
        character.is_ascii_alphanumeric() || matches!(character, '/' | '_' | '-' | '+' | '.')
    }) {
        return Err(CronServiceError::Validation(
            "timezone must be an IANA name using ASCII letters, digits, '/', '_', '-', '+', or '.'"
                .to_owned(),
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

fn normalize_paused_reason(value: Option<&str>) -> CronServiceResult<Option<String>> {
    let Some(raw) = value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CronServiceError::Validation(
            "paused_reason must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_CRON_PROMPT_BYTES {
        return Err(CronServiceError::Validation(format!(
            "paused_reason exceeds maximum length of {MAX_CRON_PROMPT_BYTES} bytes"
        )));
    }
    validate_prompt_text(trimmed)
        .map_err(|error| CronServiceError::Validation(error.to_string()))?;
    Ok(Some(trimmed.to_owned()))
}

fn normalize_toolsets(value: Option<&[String]>) -> CronServiceResult<Option<Vec<String>>> {
    let Some(toolsets) = value else {
        return Ok(None);
    };
    let mut normalized = Vec::with_capacity(toolsets.len());
    for raw in toolsets {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        validate_target_format("cron job toolset", trimmed)
            .map_err(|error| CronServiceError::Validation(error.to_string()))?;
        normalized.push(trimmed.to_owned());
    }
    Ok(Some(normalized))
}

type CronLockKey = (String, String, String);
type CronLockMap = BTreeMap<CronLockKey, Weak<Mutex<()>>>;

static NAMING_LOCKS: LazyLock<Mutex<CronLockMap>> = LazyLock::new(|| Mutex::new(BTreeMap::new()));

fn naming_lock(profile: &str, plugin: &str, name: &str) -> CronServiceResult<Arc<Mutex<()>>> {
    let key = (profile.to_owned(), plugin.to_owned(), name.to_owned());
    let mut locks = NAMING_LOCKS
        .lock()
        .map_err(|_| CronServiceError::StoreUnavailable)?;
    locks.retain(|_, lock| lock.strong_count() > 0);
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return Ok(lock);
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    Ok(lock)
}

/// Deterministic backend with stable IDs and configurable registration failures.
#[derive(Debug, Default)]
pub struct MemoryCronBackend {
    jobs: Arc<Mutex<Vec<PluginCronJob>>>,
    registrations: Arc<Mutex<Vec<String>>>,
    failures: Arc<Mutex<BTreeSet<String>>>,
    scheduling_allowed: bool,
    executing: Option<String>,
}

impl MemoryCronBackend {
    /// Create a readable backend over existing jobs.
    pub fn new(
        jobs: Vec<PluginCronJob>,
        scheduling_allowed: bool,
        executing: Option<&str>,
    ) -> Self {
        Self {
            jobs: Arc::new(Mutex::new(jobs)),
            registrations: Arc::new(Mutex::new(Vec::new())),
            failures: Arc::new(Mutex::new(BTreeSet::new())),
            scheduling_allowed,
            executing: executing.map(str::to_owned),
        }
    }

    /// Fail registration for a job ID, leaving its saved record intact.
    pub fn fail_registration(&self, job_id: &str) {
        if let Ok(mut failures) = self.failures.lock() {
            failures.insert(job_id.to_owned());
        }
    }

    /// Registration attempts in deterministic order.
    pub fn registrations(&self) -> Vec<String> {
        self.registrations
            .lock()
            .map_or_default(|rows| rows.clone())
    }

    fn sample_job(
        owner: &str,
        schedule: &str,
        prompt: &str,
        options: &CronCreateOptions,
        id: String,
    ) -> PluginCronJob {
        PluginCronJob {
            id,
            name: options.name.clone().unwrap_or_default(),
            schedule: schedule.to_owned(),
            prompt: prompt.to_owned(),
            deliver: options.deliver.clone(),
            skills: normalize_skill_refs(None, Some(&options.skills)),
            repeat: options.repeat,
            enabled: !options.paused,
            next_run_at: (!options.paused).then(|| "pending".to_owned()),
            last_run_at: None,
            last_status: None,
            timezone: options.timezone.clone(),
            output_dir: String::new(),
            paused_reason: options.paused_reason.clone(),
            enabled_toolsets: normalize_enabled_toolsets(options.enabled_toolsets.clone()),
            owner_plugin: owner.to_owned(),
            finished_at_epoch: None,
            delivery_platforms: BTreeSet::new(),
        }
    }
}

impl PluginCronBackend for MemoryCronBackend {
    fn get(&self, job_id: &str) -> Result<Option<PluginCronJob>, CronBackendError> {
        self.jobs
            .lock()
            .map(|jobs| jobs.iter().find(|job| job.id == job_id).cloned())
            .map_err(|_| CronBackendError("job table lock failed".to_owned()))
    }

    fn list(&self) -> Result<Vec<PluginCronJob>, CronBackendError> {
        self.jobs
            .lock()
            .map(|jobs| jobs.clone())
            .map_err(|_| CronBackendError("job table lock failed".to_owned()))
    }

    fn create(
        &self,
        owner: &str,
        schedule: &str,
        prompt: &str,
        options: &CronCreateOptions,
    ) -> Result<PluginCronJob, CronBackendError> {
        let job = {
            let mut jobs = self
                .jobs
                .lock()
                .map_err(|_| CronBackendError("job table lock failed".to_owned()))?;
            if jobs.len() >= MAX_JOBS_PER_PLUGIN {
                return Err(CronBackendError("job limit reached".to_owned()));
            }
            let id = format!("job-{}", jobs.len().saturating_add(1));
            let job = Self::sample_job(owner, schedule, prompt, options, id);
            jobs.push(job.clone());
            job
        };
        if job.enabled {
            self.register(&job)?;
        }
        Ok(job)
    }

    fn register(&self, job: &PluginCronJob) -> Result<(), CronBackendError> {
        if self
            .failures
            .lock()
            .map_err(|_| CronBackendError("failure table lock failed".to_owned()))?
            .contains(&job.id)
        {
            return Err(CronBackendError("registration refused".to_owned()));
        }
        self.registrations
            .lock()
            .map_err(|_| CronBackendError("registration table lock failed".to_owned()))?
            .push(job.id.clone());
        Ok(())
    }

    fn preview(
        &self,
        schedule: &str,
        timezone: Option<&str>,
        now: OffsetDateTime,
    ) -> Result<Option<String>, CronBackendError> {
        if timezone.is_some_and(|zone| !matches!(zone, "UTC" | "Etc/UTC")) {
            return Err(CronBackendError(
                "the in-memory backend knows only UTC".to_owned(),
            ));
        }
        if let Ok(date) = OffsetDateTime::parse(schedule, &Rfc3339) {
            return Ok((date > now).then(|| schedule.to_owned()));
        }
        let expression = parse_schedule_input(schedule)
            .map_err(|_| CronBackendError("invalid schedule".to_owned()))?;
        let expression = CronExpr::parse(&expression)
            .map_err(|_| CronBackendError("invalid cron expression".to_owned()))?;
        Ok(expression
            .next_after(now)
            .and_then(|next| next.format(&Rfc3339).ok()))
    }

    fn agent_scheduling_allowed(&self) -> bool {
        self.scheduling_allowed
    }

    fn current_execution(&self) -> Option<String> {
        self.executing.clone()
    }
}

/// Outcome of a standalone send used to decide reconnect placement.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StandaloneSendResult {
    /// Whether all requested operations completed.
    pub success: bool,
    /// Whether the platform refused for good.
    pub permanent: bool,
    /// Whether part of the payload may already be visible.
    pub partial_or_uncertain: bool,
}

impl StandaloneSendResult {
    /// Whether a live-adapter reconnect may replay this payload.
    ///
    /// Permanent refusals are never queued. Partial or uncertain sends are also
    /// withheld because the standalone attempt may have delivered them; normal
    /// retry recovery, rather than a clean replay, owns those payloads.
    pub fn queue_for_live_reconnect(&self) -> bool {
        !self.success && !self.permanent && !self.partial_or_uncertain
    }

    /// Invoke `enqueue` only when reconnect placement is allowed. Returns admission.
    pub fn enqueue_for_live_reconnect(&self, enqueue: impl FnOnce()) -> bool {
        if !self.queue_for_live_reconnect() {
            return false;
        }
        enqueue();
        true
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::scheduler::MAX_CRON_PROMPT_BYTES;

    fn job(id: &str, owner: &str, name: &str) -> PluginCronJob {
        PluginCronJob {
            id: id.to_owned(),
            name: name.to_owned(),
            schedule: "every hour".to_owned(),
            prompt: "report".to_owned(),
            deliver: None,
            skills: Vec::new(),
            repeat: None,
            enabled: true,
            next_run_at: Some("pending".to_owned()),
            last_run_at: None,
            last_status: None,
            timezone: None,
            output_dir: String::new(),
            paused_reason: None,
            enabled_toolsets: None,
            owner_plugin: owner.to_owned(),
            finished_at_epoch: None,
            delivery_platforms: BTreeSet::new(),
        }
    }

    fn service(
        jobs: Vec<PluginCronJob>,
        plugin: &str,
    ) -> (Arc<MemoryCronBackend>, PluginCronService) {
        let backend = Arc::new(MemoryCronBackend::new(jobs, true, None));
        let service = PluginCronService::new("default", plugin, backend.clone()).unwrap();
        (backend, service)
    }

    #[test]
    fn naming_locks_reclaim_idle_keys() {
        const PROFILE: &str = "naming-lock-reclamation";

        for index in 0..256 {
            let lock = naming_lock(PROFILE, "plugin", &format!("job-{index}")).unwrap();
            let _guard = lock.lock().unwrap();
            let retained = {
                let locks = NAMING_LOCKS.lock().unwrap();
                locks.keys().filter(|key| key.0.as_str() == PROFILE).count()
            };
            assert_eq!(retained, 1);
        }

        let _final_lock = naming_lock(PROFILE, "plugin", "job-final").unwrap();
        let retained = {
            let locks = NAMING_LOCKS.lock().unwrap();
            locks.keys().filter(|key| key.0.as_str() == PROFILE).count()
        };
        assert_eq!(retained, 1);

        let mut locks = NAMING_LOCKS.lock().unwrap();
        locks.retain(|key, _| key.0.as_str() != PROFILE);
    }

    #[test]
    fn concurrent_naming_lock_calls_share_and_serialize_one_lock() {
        use std::sync::Barrier;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const PROFILE: &str = "naming-lock-concurrency";
        const WORKERS: usize = 8;

        let baseline = naming_lock(PROFILE, "plugin", "shared").unwrap();
        let barrier = Arc::new(Barrier::new(WORKERS));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let baseline = Arc::clone(&baseline);
                let barrier = Arc::clone(&barrier);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let _worker = scope.spawn(move || {
                    barrier.wait();
                    let lock = naming_lock(PROFILE, "plugin", "shared").unwrap();
                    assert!(Arc::ptr_eq(&baseline, &lock));
                    let _guard = lock.lock().unwrap();
                    let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        assert_eq!(peak.load(Ordering::SeqCst), 1);

        let mut locks = NAMING_LOCKS.lock().unwrap();
        locks.retain(|key, _| key.0.as_str() != PROFILE);
    }

    #[test]
    fn reads_are_owner_scoped_but_delivery_names_are_profile_scoped() {
        let mut other = job("other", "another", "shared");
        other.delivery_platforms = BTreeSet::from([
            "Telegram".to_owned(),
            "slack".to_owned(),
            "telegram".to_owned(),
        ]);
        let (_backend, service) = service(vec![job("mine", "kit", "mine"), other], "kit");
        assert_eq!(
            service
                .list()
                .unwrap()
                .iter()
                .map(|job| job.id.as_str())
                .collect::<Vec<_>>(),
            vec!["mine"]
        );
        assert!(service.get("other").unwrap().is_none());
        assert_eq!(
            service.delivery_platforms(Some("other")).unwrap().unwrap(),
            vec!["slack", "telegram"]
        );
        assert!(service.delivery_platforms(None).unwrap().is_none());
    }

    #[test]
    fn ensure_named_is_idempotent_and_does_not_change_existing_fields() {
        let existing = job("existing", "kit", "alert");
        let (backend, service) = service(vec![existing], "kit");
        let options = CronCreateOptions::default();
        let found = service
            .ensure_named("alert", "daily", "different", &options, 1_000, 7)
            .unwrap();
        assert_eq!(found.id, "existing");
        assert_eq!(found.schedule, "every hour");
        assert_eq!(backend.registrations(), vec!["existing"]);
        assert_eq!(backend.list().unwrap().len(), 1);
        assert!(
            service
                .ensure_named(
                    " bad ",
                    "daily",
                    "prompt",
                    &CronCreateOptions::default(),
                    0,
                    7
                )
                .is_err()
        );
    }

    #[test]
    fn ensure_named_ambiguity_is_fail_closed_and_retention_recreates_finished_jobs() {
        let (backend, first_service) = service(
            vec![job("a", "kit", "same"), job("b", "kit", "same")],
            "kit",
        );
        assert!(
            first_service
                .ensure_named("same", "hourly", "p", &CronCreateOptions::default(), 0, 7)
                .is_err()
        );
        assert_eq!(backend.list().unwrap().len(), 2);
        let mut finished = job("old", "kit", "once");
        finished.finished_at_epoch = Some(500);
        finished.enabled = false;
        let (_backend, service) = service(vec![finished], "kit");
        assert_eq!(
            service
                .ensure_named(
                    "once",
                    "hourly",
                    "p",
                    &CronCreateOptions::default(),
                    1_000,
                    7
                )
                .unwrap()
                .id,
            "old"
        );
        let deadline = 500 + 7 * SECONDS_PER_DAY;
        let created = service
            .ensure_named(
                "once",
                "hourly",
                "p",
                &CronCreateOptions::default(),
                deadline,
                7,
            )
            .unwrap();
        assert!(created.enabled);
        assert_ne!(created.id, "old");
    }

    #[test]
    fn creation_forwarding_pause_toolsets_and_scheduling_policy() {
        let (backend, service) = service(Vec::new(), "kit");
        let options = CronCreateOptions {
            name: Some("full".to_owned()),
            skills: vec![" b ".to_owned(), "a".to_owned(), "b".to_owned()],
            paused: true,
            paused_reason: Some("hold".to_owned()),
            timezone: Some("Europe/Paris".to_owned()),
            enabled_toolsets: Some(Vec::new()),
            ..CronCreateOptions::default()
        };
        let created = service.create("daily at 09:00", "do", &options).unwrap();
        assert_eq!(created.skills, vec!["b", "a"]);
        assert_eq!(created.enabled_toolsets, Some(Vec::new()));
        assert!(!created.enabled);
        assert_eq!(created.timezone.as_deref(), Some("Europe/Paris"));
        assert_eq!(backend.registrations(), Vec::<String>::new());
        assert!(
            service
                .create(
                    "daily",
                    "do",
                    &CronCreateOptions {
                        paused_reason: Some("why".to_owned()),
                        ..CronCreateOptions::default()
                    }
                )
                .is_err()
        );
        let denied_backend = Arc::new(MemoryCronBackend::new(Vec::new(), false, Some("running")));
        let denied = PluginCronService::new("default", "kit", denied_backend).unwrap();
        assert!(!denied.agent_scheduling_allowed());
        assert_eq!(
            denied
                .create("hourly", "no", &CronCreateOptions::default())
                .unwrap_err(),
            CronServiceError::SchedulingForbidden
        );
    }

    #[test]
    fn create_validates_prompt_skills_delivery_and_forwards_normalized_options() {
        let (backend, service) = service(Vec::new(), "kit");
        let options = CronCreateOptions {
            deliver: Some("  telegram  ".to_owned()),
            skills: vec![
                " b ".to_owned(),
                "a".to_owned(),
                "b".to_owned(),
                "  ".to_owned(),
            ],
            paused: true,
            paused_reason: Some("  hold  ".to_owned()),
            timezone: Some(" Europe/Paris ".to_owned()),
            enabled_toolsets: Some(vec![" web ".to_owned(), String::new()]),
            ..CronCreateOptions::default()
        };

        let created = service
            .create("daily at 09:00", "do work", &options)
            .unwrap();

        assert_eq!(created.deliver.as_deref(), Some("telegram"));
        assert_eq!(created.paused_reason.as_deref(), Some("hold"));
        assert_eq!(created.timezone.as_deref(), Some("Europe/Paris"));
        assert_eq!(created.skills, vec!["b", "a"]);
        assert_eq!(created.enabled_toolsets, Some(vec!["web".to_owned()]));
        assert_eq!(backend.registrations(), Vec::<String>::new());

        let long_prompt = "p".repeat(MAX_CRON_PROMPT_BYTES + 1);
        for prompt in [
            "   ".to_owned(),
            "bad\u{0007}prompt".to_owned(),
            "bad\u{202E}prompt".to_owned(),
            long_prompt,
        ] {
            let error = service
                .create("hourly", &prompt, &CronCreateOptions::default())
                .unwrap_err();
            assert!(
                matches!(error, CronServiceError::Validation(_)),
                "prompt {prompt:?} produced {error:?}"
            );
        }

        for skill in ["bad\u{202E}skill", "../escape"] {
            let options = CronCreateOptions {
                skills: vec![skill.to_owned()],
                ..CronCreateOptions::default()
            };
            assert!(matches!(
                service.create("hourly", "do", &options).unwrap_err(),
                CronServiceError::Validation(_)
            ));
        }

        for deliver in ["   ", "bad\u{0007}target", "../escape"] {
            let options = CronCreateOptions {
                deliver: Some(deliver.to_owned()),
                ..CronCreateOptions::default()
            };
            assert!(matches!(
                service.create("hourly", "do", &options).unwrap_err(),
                CronServiceError::Validation(_)
            ));
        }
    }

    #[test]
    fn saved_job_survives_registration_failure_and_can_be_retried() {
        let (backend, service) = service(Vec::new(), "kit");
        let options = CronCreateOptions {
            name: Some("named".to_owned()),
            ..CronCreateOptions::default()
        };
        backend.fail_registration("job-1");
        assert_eq!(
            service.create("hourly", "p", &options).unwrap_err(),
            CronServiceError::RegistrationFailed
        );
        assert!(service.get("job-1").unwrap().is_some());
        backend.failures.lock().unwrap().clear();
        let existing = service
            .ensure_named("named", "daily", "ignored", &options, 0, 7)
            .unwrap();
        assert_eq!(existing.id, "job-1");
        assert_eq!(existing.schedule, "hourly");
        assert_eq!(backend.registrations(), vec!["job-1"]);
        let created = service
            .ensure_named("next", "hourly", "p", &options, 0, 7)
            .unwrap();
        assert_eq!(created.name, "next");
        assert_eq!(
            service
                .ensure_named("next", "daily", "ignored", &options, 0, 7)
                .unwrap()
                .id,
            created.id
        );
    }

    #[test]
    fn preview_is_deterministic_and_does_not_save() {
        let (backend, service) = service(Vec::new(), "kit");
        let now = OffsetDateTime::parse("2026-12-23T10:00:00Z", &Rfc3339).unwrap();
        let next = service
            .preview_next_run("every hour", Some("UTC"), now)
            .unwrap()
            .unwrap();
        assert_eq!(next, "2026-12-23T11:00:00Z");
        assert_eq!(backend.list().unwrap(), Vec::<PluginCronJob>::new());
        assert_eq!(
            service
                .preview_next_run("2026-01-01T00:00:00Z", None, now)
                .unwrap(),
            None
        );
        assert_eq!(
            service
                .preview_next_run("2027-01-01T00:00:00Z", None, now)
                .unwrap()
                .as_deref(),
            Some("2027-01-01T00:00:00Z")
        );
    }

    #[test]
    fn permanent_and_uncertain_results_are_not_queued_for_reconnect() {
        let transient = StandaloneSendResult::default();
        let mut calls = 0;
        assert!(transient.enqueue_for_live_reconnect(|| calls += 1));
        assert_eq!(calls, 1);
        for result in [
            StandaloneSendResult {
                success: true,
                ..StandaloneSendResult::default()
            },
            StandaloneSendResult {
                permanent: true,
                ..StandaloneSendResult::default()
            },
            StandaloneSendResult {
                partial_or_uncertain: true,
                ..StandaloneSendResult::default()
            },
        ] {
            assert!(!result.enqueue_for_live_reconnect(|| calls += 1));
        }
        assert_eq!(calls, 1);
    }
}
