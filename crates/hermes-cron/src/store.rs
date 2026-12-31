//! Cron job records and the normalization rules shared by create and edit paths.
//!
//! This module is deliberately storage-neutral. The scheduler persists
//! [`CronJobRecord`] values through the state store, while callers can apply the
//! same toolset, pause, and finished-state rules without reimplementing them.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

/// Serialized marker for a toolset list that Hermes chose, not the person.
pub const TOOLSETS_DEFAULTED: &str = "enabled_toolsets_defaulted";

/// One persisted cron job, including the optional per-job toolset allowlist.
///
/// `enabled_toolsets == None` means no per-job restriction. An explicit
/// `Some(Vec::new())` means "no toolsets" and must never be normalized back to
/// the unrestricted default.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CronJobRecord {
    /// Stable job identifier.
    pub id: String,
    /// Human-readable job name.
    pub name: String,
    /// Prompt sent when the job fires.
    pub prompt: String,
    /// Schedule expression or natural-language schedule.
    pub schedule: String,
    /// Whether the scheduler may fire the job.
    pub enabled: bool,
    /// Operator-facing scheduler state (`scheduled`, `paused`, `completed`, ...).
    pub state: String,
    /// When the operator paused the job, when known.
    pub paused_at: Option<String>,
    /// Why the operator paused the job, when known.
    pub paused_reason: Option<String>,
    /// Next scheduled occurrence, when known.
    pub next_run_at: Option<String>,
    /// Last execution timestamp, when known.
    pub last_run_at: Option<String>,
    /// Terminal completion timestamp, when known.
    pub finished_at: Option<String>,
    /// Legacy single-skill reference, kept aligned with [`Self::skills`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skill: Option<String>,
    /// Unique, order-preserving skill references used by the job.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<String>,
    /// Per-job toolset allowlist. `None` is unrestricted; `Some([])` is zero toolsets.
    #[serde(default)]
    pub enabled_toolsets: Option<Vec<String>>,
    /// Whether [`Self::enabled_toolsets`] came from Hermes's read-only default.
    #[serde(default, deserialize_with = "deserialize_default_mark")]
    pub enabled_toolsets_defaulted: bool,
}

impl Default for CronJobRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            prompt: String::new(),
            schedule: String::new(),
            enabled: true,
            state: "scheduled".to_owned(),
            paused_at: None,
            paused_reason: None,
            next_run_at: None,
            last_run_at: None,
            finished_at: None,
            skill: None,
            skills: Vec::new(),
            enabled_toolsets: None,
            enabled_toolsets_defaulted: false,
        }
    }
}

impl CronJobRecord {
    /// Construct an enabled, scheduled job with the unrestricted toolset default.
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            ..Self::default()
        }
    }

    /// Set the schedule string.
    pub fn with_schedule(mut self, schedule: impl Into<String>) -> Self {
        self.schedule = schedule.into();
        self
    }

    /// Set and normalize the ordered skill reference list.
    pub fn with_skills<I, S>(mut self, skills: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let values = skills.into_iter().map(Into::into).collect::<Vec<_>>();
        self.set_skill_refs(None, Some(&values));
        self
    }

    /// Set the legacy single-skill reference and align the canonical list.
    pub fn with_skill(mut self, skill: impl Into<String>) -> Self {
        let skill = skill.into();
        self.set_skill_refs(Some(skill.as_str()), None);
        self
    }

    /// Replace skill references and realign the legacy `skill` field.
    ///
    /// The canonical list wins when supplied. A missing list falls back to
    /// the legacy field, and duplicate or blank names are dropped while order
    /// is preserved.
    pub fn set_skill_refs(&mut self, skill: Option<&str>, skills: Option<&[String]>) {
        let normalized = normalize_skill_refs(skill, skills);
        self.skill = normalized.first().cloned();
        self.skills = normalized;
    }

    /// Skill references read as a unique ordered list, accepting a legacy
    /// single-skill record.
    #[must_use]
    pub fn normalized_skill_refs(&self) -> Vec<String> {
        if self.skills.is_empty() {
            normalize_skill_refs(self.skill.as_deref(), None)
        } else {
            normalize_skill_refs(self.skill.as_deref(), Some(&self.skills))
        }
    }

    /// Alias for [`Self::normalized_skill_refs`].
    #[must_use]
    pub fn skill_refs(&self) -> Vec<String> {
        self.normalized_skill_refs()
    }

    /// Set and normalize the explicit per-job toolset allowlist.
    pub fn with_enabled_toolsets(mut self, toolsets: Option<Vec<String>>) -> Self {
        self.set_enabled_toolsets(toolsets);
        self
    }

    /// Set the explicit per-job toolset allowlist without collapsing `Some([])`.
    pub fn set_enabled_toolsets(&mut self, toolsets: Option<Vec<String>>) {
        self.enabled_toolsets = normalize_enabled_toolsets(toolsets);
    }

    /// The operator-facing state, derived from the scheduler-honoured `enabled` flag.
    ///
    /// Terminal `completed` and `error` states are preserved. An enabled job is
    /// never reported as paused, even when a stale pause marker remains.
    pub fn effective_state(&self) -> &str {
        let stored = self.state.trim();
        if matches!(stored, "completed" | "error") {
            return stored;
        }
        if !self.enabled {
            if self.has_pause_marker() || stored == "paused" {
                return "paused";
            }
            return if stored.is_empty() { "paused" } else { stored };
        }
        if stored == "paused"
            || self
                .paused_at
                .as_deref()
                .is_some_and(|value| !value.is_empty())
        {
            return "scheduled";
        }
        if stored.is_empty() {
            "scheduled"
        } else {
            stored
        }
    }

    /// Whether the job is paused in the state a person reads.
    pub fn is_paused(&self) -> bool {
        self.effective_state() == "paused"
    }

    /// Whether the job reached a terminal scheduler state.
    pub fn is_finished(&self) -> bool {
        matches!(self.effective_state(), "completed" | "error")
    }

    /// Whether the job is an active, unfinished, unpaused job.
    pub fn is_active(&self) -> bool {
        self.enabled && !self.is_paused() && !self.is_finished()
    }

    fn has_pause_marker(&self) -> bool {
        self.state.trim() == "paused"
            || self
                .paused_at
                .as_deref()
                .is_some_and(|value| !value.is_empty())
    }
}

/// Backwards-compatible alias used by callers that treat records as definitions.
pub type JobRecord = CronJobRecord;

/// Backwards-compatible alias used by scheduler-facing callers.
pub type CronJob = CronJobRecord;

/// Normalize legacy and multi-skill fields into a unique ordered list.
///
/// A supplied list wins over the legacy single field. Blank and duplicate
/// names are dropped, but source order is preserved.
#[must_use]
pub fn normalize_skill_refs(skill: Option<&str>, skills: Option<&[String]>) -> Vec<String> {
    let mut normalized = Vec::new();
    let items: Vec<&str> = match skills {
        Some(skills) => skills.iter().map(String::as_str).collect(),
        None => skill.into_iter().collect(),
    };
    for item in items {
        let trimmed = item.trim();
        if !trimmed.is_empty()
            && !normalized
                .iter()
                .any(|name: &String| name.as_str() == trimmed)
        {
            normalized.push(trimmed.to_owned());
        }
    }
    normalized
}

/// One job whose skill references changed during a curator rewrite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRefRewrite {
    /// Stable job identifier.
    pub job_id: String,
    /// Human-readable job name, falling back to the id.
    pub job_name: String,
    /// References before the rewrite.
    pub before: Vec<String>,
    /// References after the rewrite.
    pub after: Vec<String>,
    /// Consolidated source-to-destination mappings applied to this job.
    pub mapped: BTreeMap<String, String>,
    /// Pruned references removed from this job.
    pub dropped: Vec<String>,
}

/// Summary of one curator skill-reference rewrite pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillRefRewriteReport {
    /// Per-job changes in source order.
    pub rewrites: Vec<SkillRefRewrite>,
    /// Number of jobs changed.
    pub jobs_updated: usize,
    /// Number of jobs scanned.
    pub jobs_scanned: usize,
}

impl SkillRefRewriteReport {
    /// Whether the pass changed no job.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rewrites.is_empty()
    }
}

fn plan_skill_ref_rewrites(
    jobs: &[CronJobRecord],
    consolidated: &BTreeMap<String, String>,
    pruned: &[String],
) -> (Vec<CronJobRecord>, SkillRefRewriteReport) {
    let pruned = pruned
        .iter()
        .filter(|name| !consolidated.contains_key(name.as_str()))
        .cloned()
        .collect::<BTreeSet<_>>();
    let mut rewritten = Vec::with_capacity(jobs.len());
    let mut rewrites = Vec::new();
    for job in jobs {
        let before = job.normalized_skill_refs();
        if before.is_empty() || (consolidated.is_empty() && pruned.is_empty()) {
            rewritten.push(job.clone());
            continue;
        }
        let mut mapped = BTreeMap::new();
        let mut dropped = Vec::new();
        let mut after: Vec<String> = Vec::new();
        for name in &before {
            if let Some(destination) = consolidated.get(name) {
                mapped.insert(name.clone(), destination.clone());
                if !destination.is_empty() && !after.contains(destination) {
                    after.push(destination.clone());
                }
            } else if pruned.contains(name) {
                dropped.push(name.clone());
            } else if !after.contains(name) {
                after.push(name.clone());
            }
        }
        if mapped.is_empty() && dropped.is_empty() {
            rewritten.push(job.clone());
            continue;
        }
        let mut updated = job.clone();
        updated.skill = after.first().cloned();
        updated.skills.clone_from(&after);
        rewrites.push(SkillRefRewrite {
            job_id: job.id.clone(),
            job_name: if job.name.is_empty() {
                job.id.clone()
            } else {
                job.name.clone()
            },
            before,
            after,
            mapped,
            dropped,
        });
        rewritten.push(updated);
    }
    let report = SkillRefRewriteReport {
        jobs_updated: rewrites.len(),
        rewrites,
        jobs_scanned: jobs.len(),
    };
    (rewritten, report)
}

/// Rewrite skill references in memory after a curator consolidation pass.
///
/// Consolidated names map to their umbrella target without duplication,
/// pruned names are dropped, ordering is preserved, and the legacy `skill`
/// field is realigned. A name listed in both sets wins as consolidated.
#[must_use]
pub fn rewrite_skill_refs(
    jobs: &mut [CronJobRecord],
    consolidated: &BTreeMap<String, String>,
    pruned: &[String],
) -> SkillRefRewriteReport {
    let (rewritten, report) = plan_skill_ref_rewrites(jobs, consolidated, pruned);
    for (job, updated) in jobs.iter_mut().zip(rewritten) {
        *job = updated;
    }
    report
}

/// Rewrite skill references and persist the result through `persist`.
///
/// The in-memory jobs change only after persistence succeeds. This lets an
/// approver warn that scheduled references were not saved without replaying a
/// committed deletion.
///
/// # Errors
///
/// Returns the persistence error unchanged; no job is modified then.
pub fn rewrite_skill_refs_with<F>(
    jobs: &mut [CronJobRecord],
    consolidated: &BTreeMap<String, String>,
    pruned: &[String],
    persist: F,
) -> Result<SkillRefRewriteReport, String>
where
    F: FnOnce(&[CronJobRecord]) -> Result<(), String>,
{
    let (rewritten, report) = plan_skill_ref_rewrites(jobs, consolidated, pruned);
    if report.is_empty() {
        return Ok(report);
    }
    persist(&rewritten)?;
    for (job, updated) in jobs.iter_mut().zip(rewritten) {
        *job = updated;
    }
    Ok(report)
}

/// Normalize a toolset allowlist while preserving the distinction between
/// absent (`None`) and explicitly empty (`Some([])`).
pub fn normalize_enabled_toolsets(value: Option<Vec<String>>) -> Option<Vec<String>> {
    value.map(|toolsets| {
        toolsets
            .into_iter()
            .filter_map(|toolset| {
                let trimmed = toolset.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_owned())
                }
            })
            .collect()
    })
}

/// Validate and normalize a JSON `enabled_toolsets` value.
///
/// A JSON array becomes `Some(...)` even when it is empty. `null` or an absent
/// value stays `None`. Non-array values are rejected before anything is stored.
pub fn normalize_enabled_toolsets_json(value: &Value) -> Result<Option<Vec<String>>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let Some(items) = value.as_array() else {
        return Err(
            "enabled_toolsets must be a list of toolset names (or [] for none).".to_owned(),
        );
    };
    let toolsets = items
        .iter()
        .filter_map(|item| {
            let text = item
                .as_str()
                .map_or_else(|| json_scalar_text(item), str::to_owned);
            let trimmed = text.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        })
        .collect();
    Ok(Some(toolsets))
}

/// Drop the "Hermes chose this list" mark only when an edit actually changes the
/// sorted toolset list.
///
/// Dashboards resend the existing list with unrelated edits. Reordering the same
/// names is also not a tool edit, and `None` compares like an empty list because
/// neither restricts a job to any named toolset.
pub fn drop_default_mark_on_tool_edit(job: &CronJobRecord, updated: &mut CronJobRecord) {
    if !job.enabled_toolsets_defaulted {
        return;
    }
    let before = sorted_toolsets(job.enabled_toolsets.as_deref());
    let after = sorted_toolsets(updated.enabled_toolsets.as_deref());
    if before != after {
        updated.enabled_toolsets_defaulted = false;
    }
}

/// Apply one explicit toolset edit to a job and update the default mark.
pub fn apply_enabled_toolsets_edit(
    job: &CronJobRecord,
    enabled_toolsets: Option<Vec<String>>,
) -> CronJobRecord {
    let mut updated = job.clone();
    updated.set_enabled_toolsets(enabled_toolsets);
    drop_default_mark_on_tool_edit(job, &mut updated);
    updated
}

/// List jobs the way a person reads them.
///
/// The default is active jobs only. `include_paused` adds paused jobs, and
/// `include_finished` adds terminal jobs (the `-a` listing). Source order is
/// preserved.
pub fn list_jobs_filtered(
    jobs: impl AsRef<[CronJobRecord]>,
    include_paused: bool,
    include_finished: bool,
) -> Vec<CronJobRecord> {
    jobs.as_ref()
        .iter()
        .filter(|job| {
            job.is_active()
                || (include_paused && job.is_paused())
                || (include_finished && job.is_finished())
        })
        .cloned()
        .collect()
}

/// An in-memory job collection with the same listing semantics as the tool layer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CronStore {
    jobs: Vec<CronJobRecord>,
}

/// Compatibility name for a caller that treats the collection as a job store.
pub type JobStore = CronStore;

impl CronStore {
    /// Construct an empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a store over an existing ordered job collection.
    pub fn with_jobs(jobs: impl IntoIterator<Item = CronJobRecord>) -> Self {
        Self {
            jobs: jobs.into_iter().collect(),
        }
    }

    /// Append one job.
    pub fn add(&mut self, job: CronJobRecord) {
        self.jobs.push(job);
    }

    /// Borrow every stored job.
    pub fn jobs(&self) -> &[CronJobRecord] {
        &self.jobs
    }

    /// List active jobs, optionally adding paused or finished ones.
    pub fn list_jobs_filtered(
        &self,
        include_paused: bool,
        include_finished: bool,
    ) -> Vec<CronJobRecord> {
        list_jobs_filtered(&self.jobs, include_paused, include_finished)
    }

    /// Rewrite every stored job's skill references in memory.
    pub fn rewrite_skill_refs(
        &mut self,
        consolidated: &BTreeMap<String, String>,
        pruned: &[String],
    ) -> SkillRefRewriteReport {
        rewrite_skill_refs(&mut self.jobs, consolidated, pruned)
    }

    /// Rewrite every stored job's skill references and persist them through
    /// `persist` before changing the in-memory store.
    ///
    /// # Errors
    ///
    /// Returns the persistence error unchanged; the store is unchanged then.
    pub fn rewrite_skill_refs_with<F>(
        &mut self,
        consolidated: &BTreeMap<String, String>,
        pruned: &[String],
        persist: F,
    ) -> Result<SkillRefRewriteReport, String>
    where
        F: FnOnce(&[CronJobRecord]) -> Result<(), String>,
    {
        rewrite_skill_refs_with(&mut self.jobs, consolidated, pruned, persist)
    }
}

/// Resolve a delivery selector for an update without borrowing another job's origin.
///
/// The literal `origin` stays literal when the edited job has a captured `origin`
/// record or already stores `origin` in `deliver` or `failure_deliver`. Stored
/// selectors may be comma-delimited strings or lists, matching the scheduler's
/// accepted JSON forms. Otherwise the requested selector is returned unchanged,
/// except for an unowned `origin`, which resolves to `ambient_origin`.
#[must_use]
pub fn resolve_update_delivery(
    job: &Value,
    requested: Option<&str>,
    ambient_origin: Option<&str>,
) -> Option<String> {
    let requested = requested.map(str::trim).filter(|value| !value.is_empty());
    if requested.is_some_and(|value| value.eq_ignore_ascii_case("origin")) {
        if cron_job_owns_origin(job) {
            return Some("origin".to_owned());
        }
        return ambient_origin.map(str::to_owned);
    }
    requested.map(str::to_owned)
}

fn cron_job_owns_origin(job: &Value) -> bool {
    job.get("origin").is_some_and(json_value_present)
        || ["deliver", "failure_deliver"]
            .iter()
            .filter_map(|field| job.get(*field))
            .any(stored_delivery_contains_origin)
}

fn json_value_present(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(text) => !text.trim().is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
        Value::Bool(true) | Value::Number(_) => true,
    }
}

fn stored_delivery_contains_origin(value: &Value) -> bool {
    match value {
        Value::String(text) => delivery_text_contains_origin(text),
        Value::Array(items) => items.iter().any(|item| match item {
            Value::String(text) => delivery_text_contains_origin(text),
            Value::Null | Value::Bool(_) | Value::Number(_) => {
                delivery_text_contains_origin(&json_scalar_text(item))
            }
            Value::Array(_) | Value::Object(_) => false,
        }),
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            delivery_text_contains_origin(&json_scalar_text(value))
        }
        Value::Object(_) => false,
    }
}

fn delivery_text_contains_origin(text: &str) -> bool {
    text.split(',')
        .map(str::trim)
        .any(|part| part.eq_ignore_ascii_case("origin"))
}

fn deserialize_default_mark<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

fn json_scalar_text(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        other => other.to_string(),
    }
}

fn sorted_toolsets(toolsets: Option<&[String]>) -> Vec<&str> {
    let mut sorted: Vec<&str> = toolsets
        .unwrap_or_default()
        .iter()
        .filter_map(|toolset| {
            let trimmed = toolset.trim();
            (!trimmed.is_empty()).then_some(trimmed)
        })
        .collect();
    sorted.sort_unstable();
    sorted
}

/// One due-job scan's view of the completed-occurrence ledger.
///
/// The handle is opened once per scan pass and answers every due job through
/// that one connection, so a pass over many due jobs neither reopens the
/// ledger per job nor recreates its sidecar files.
pub trait OccurrenceScan {
    /// Whether `job_id` already finished its `scheduled_instant` occurrence.
    ///
    /// # Errors
    ///
    /// Returns the underlying ledger error. A caller must treat an unreadable
    /// completion proof as a reason to dispatch nothing: a finished occurrence
    /// must never be re-run because its proof could not be read.
    fn is_completed(&mut self, job_id: &str, scheduled_instant: &str) -> Result<bool, String>;
}

/// Opens the completed-occurrence ledger for one due-job scan pass.
pub trait OccurrenceLedger {
    /// The one scan handle this ledger opens per pass.
    type Scan<'a>: OccurrenceScan
    where
        Self: 'a;

    /// Open the pass handle, reusing the ledger's connection instead of
    /// opening a fresh one for each looked-up job.
    ///
    /// # Errors
    ///
    /// Returns the underlying ledger error; the scan then dispatches nothing.
    fn open_scan(&self) -> Result<Self::Scan<'_>, String>;
}

/// The jobs one due-job scan pass selected and those it proved complete.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DueJobScan {
    /// Active jobs due at the scan instant whose occurrence is not proven complete.
    pub ready: Vec<CronJobRecord>,
    /// Due jobs whose occurrence ledger proves they already finished.
    pub already_completed: Vec<CronJobRecord>,
}

/// Scan `jobs` for the ones due at `now`, through one ledger handle.
///
/// Only an active job with a parseable RFC 3339 `next_run_at` at or before
/// `now` is looked up. A job whose stored occurrence cannot be parsed is
/// skipped, never dispatched. The ledger is opened once for the whole pass
/// and every due job asks that same handle, so the scan reuses one connection
/// rather than opening one per job.
///
/// # Errors
///
/// Returns the ledger's error and no jobs at all when the pass handle cannot
/// be opened or any completion lookup fails. This is deliberately fail-closed:
/// an unreadable or broken scan can never make a job whose occurrence already
/// finished eligible again.
pub fn scan_due_jobs<L: OccurrenceLedger>(
    ledger: &L,
    jobs: &[CronJobRecord],
    now: OffsetDateTime,
) -> Result<DueJobScan, String> {
    let mut scan = ledger.open_scan()?;
    let mut report = DueJobScan::default();
    for job in jobs {
        if !job.is_active() {
            continue;
        }
        let Some(next_run_at) = job.next_run_at.as_deref() else {
            continue;
        };
        let Ok(scheduled_at) = OffsetDateTime::parse(next_run_at, &Rfc3339) else {
            // An unreadable stored occurrence proves nothing, so it must not
            // make the job dispatchable.
            continue;
        };
        if scheduled_at > now {
            continue;
        }
        if scan.is_completed(&job.id, next_run_at)? {
            report.already_completed.push(job.clone());
        } else {
            report.ready.push(job.clone());
        }
    }
    Ok(report)
}

/// Global bound on terminal cron execution rows before per-job reserves.
pub const MAX_TERMINAL_EXECUTIONS: usize = 1_000;

/// Newest terminal rows reserved for every still-recurring job.
pub const RETAINED_PER_RECURRING_JOB: usize = 30;

/// Storage-neutral execution-history row used by the pruning planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronExecutionHistoryEntry {
    /// Stable execution identifier.
    pub id: String,
    /// Owning cron job identifier.
    pub job_id: String,
    /// Terminal or in-progress scheduler status.
    pub status: String,
    /// Completion instant, when the execution has finished.
    pub finished_at: Option<OffsetDateTime>,
    /// Claim instant used to order records with no completion instant.
    pub claimed_at: Option<OffsetDateTime>,
}

impl CronExecutionHistoryEntry {
    fn is_terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "completed" | "failed" | "unknown" | "cancelled" | "missed"
        )
    }
}

fn newest_execution_first(
    left: &(usize, &CronExecutionHistoryEntry),
    right: &(usize, &CronExecutionHistoryEntry),
) -> std::cmp::Ordering {
    right
        .1
        .finished_at
        .cmp(&left.1.finished_at)
        .then_with(|| right.1.claimed_at.cmp(&left.1.claimed_at))
        .then_with(|| right.1.id.cmp(&left.1.id))
}

/// Prune terminal history without allowing busy jobs to evict quiet recurring
/// jobs. Active attempts are never candidates. The newest `global_cap` rows
/// survive globally, plus each recurring job's newest `per_job_cap` rows.
/// Deleted and one-time jobs receive no reserve. If recurring-job metadata is
/// unavailable (`None`), pruning does nothing rather than destroying history
/// whose reserve cannot be determined.
///
/// The returned identifiers are the rows removed from `history`; surviving
/// rows keep their original order.
#[must_use]
pub fn prune_execution_history_with_caps(
    history: &mut Vec<CronExecutionHistoryEntry>,
    recurring_job_ids: Option<&BTreeSet<String>>,
    global_cap: usize,
    per_job_cap: usize,
) -> Vec<String> {
    let mut terminal: Vec<(usize, &CronExecutionHistoryEntry)> = history
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.is_terminal())
        .collect();
    terminal.sort_by(newest_execution_first);
    if terminal.len() <= global_cap {
        return Vec::new();
    }
    let Some(recurring_job_ids) = recurring_job_ids else {
        return Vec::new();
    };

    let overflow_recurring: BTreeSet<&str> = terminal[global_cap..]
        .iter()
        .filter_map(|(_, entry)| {
            recurring_job_ids
                .contains(&entry.job_id)
                .then_some(entry.job_id.as_str())
        })
        .collect();
    let mut retained: BTreeSet<usize> = terminal[..global_cap]
        .iter()
        .map(|(index, _)| *index)
        .collect();
    for job_id in overflow_recurring {
        retained.extend(
            terminal
                .iter()
                .filter(|(_, entry)| entry.job_id == job_id)
                .take(per_job_cap)
                .map(|(index, _)| *index),
        );
    }
    let mut removed = Vec::new();
    let mut next = 0;
    history.retain(|entry| {
        let keep = !entry.is_terminal() || retained.contains(&next);
        next = next.saturating_add(1);
        if !keep {
            removed.push(entry.id.clone());
        }
        keep
    });
    removed
}

/// Prune with the upstream global 1,000-row cap and 30-row recurring reserve.
#[must_use]
pub fn prune_execution_history(
    history: &mut Vec<CronExecutionHistoryEntry>,
    recurring_job_ids: Option<&BTreeSet<String>>,
) -> Vec<String> {
    prune_execution_history_with_caps(
        history,
        recurring_job_ids,
        MAX_TERMINAL_EXECUTIONS,
        RETAINED_PER_RECURRING_JOB,
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn must<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("test operation failed: {error:?}"),
        }
    }

    fn paused_job(id: &str) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: format!("job {id}"),
            enabled: false,
            state: "paused".to_owned(),
            ..CronJobRecord::default()
        }
    }

    fn finished_job(id: &str) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: format!("job {id}"),
            enabled: false,
            state: "completed".to_owned(),
            ..CronJobRecord::default()
        }
    }

    #[test]
    fn legacy_json_defaults_the_defaulted_marker_to_false() {
        let record: CronJobRecord = must(serde_json::from_value(
            json!({"id": "legacy", "name": "Legacy"}),
        ));
        assert!(!record.enabled_toolsets_defaulted);
        assert_eq!(record.enabled_toolsets, None);
        assert!(record.enabled);
        assert_eq!(record.state, "scheduled");

        let null_marker: CronJobRecord = must(serde_json::from_value(json!({
            "id": "legacy-null",
            "enabled_toolsets_defaulted": null
        })));
        assert!(!null_marker.enabled_toolsets_defaulted);
    }

    #[test]
    fn explicit_empty_toolsets_stay_explicitly_empty() {
        let record: CronJobRecord = must(serde_json::from_value(json!({
            "id": "none",
            "enabled_toolsets": []
        })));
        assert_eq!(record.enabled_toolsets, Some(Vec::new()));
        assert_ne!(record.enabled_toolsets, None);

        let normalized = normalize_enabled_toolsets(Some(vec![
            " web ".to_owned(),
            " ".to_owned(),
            "file".to_owned(),
        ]));
        assert_eq!(normalized, Some(vec!["web".to_owned(), "file".to_owned()]));
        assert_eq!(
            normalize_enabled_toolsets(Some(Vec::new())),
            Some(Vec::new())
        );
        assert_eq!(normalize_enabled_toolsets(None), None);
    }

    #[test]
    fn json_normalizer_rejects_non_lists_and_preserves_empty_arrays() {
        assert_eq!(
            must(normalize_enabled_toolsets_json(&json!([]))),
            Some(Vec::new())
        );
        assert_eq!(
            must(normalize_enabled_toolsets_json(&json!([" web ", "file"]))),
            Some(vec!["web".to_owned(), "file".to_owned()])
        );
        assert_eq!(
            must(normalize_enabled_toolsets_json(&json!([
                1, true, false, null, " web "
            ]))),
            Some(vec![
                "1".to_owned(),
                "True".to_owned(),
                "False".to_owned(),
                "None".to_owned(),
                "web".to_owned(),
            ])
        );
        assert_eq!(must(normalize_enabled_toolsets_json(&Value::Null)), None);
        assert!(normalize_enabled_toolsets_json(&json!("web")).is_err());
    }

    #[test]
    fn same_toolset_list_preserves_the_default_mark_even_when_reordered() {
        let job = CronJobRecord {
            enabled_toolsets: Some(vec!["web".to_owned(), "file".to_owned()]),
            enabled_toolsets_defaulted: true,
            ..CronJobRecord::default()
        };
        let mut updated =
            apply_enabled_toolsets_edit(&job, Some(vec!["file".to_owned(), " web ".to_owned()]));
        assert!(updated.enabled_toolsets_defaulted);
        assert_eq!(
            updated.enabled_toolsets,
            Some(vec!["file".to_owned(), "web".to_owned()])
        );

        drop_default_mark_on_tool_edit(&job, &mut updated);
        assert!(updated.enabled_toolsets_defaulted);
    }

    #[test]
    fn a_real_toolset_change_drops_the_default_mark() {
        let job = CronJobRecord {
            enabled_toolsets: Some(vec!["web".to_owned()]),
            enabled_toolsets_defaulted: true,
            ..CronJobRecord::default()
        };
        let updated =
            apply_enabled_toolsets_edit(&job, Some(vec!["web".to_owned(), "file".to_owned()]));
        assert!(!updated.enabled_toolsets_defaulted);
        assert_eq!(
            updated.enabled_toolsets,
            Some(vec!["web".to_owned(), "file".to_owned()])
        );
    }

    #[test]
    fn none_and_empty_are_not_a_toolset_edit() {
        let job = CronJobRecord {
            enabled_toolsets: None,
            enabled_toolsets_defaulted: true,
            ..CronJobRecord::default()
        };
        let updated = apply_enabled_toolsets_edit(&job, Some(Vec::new()));
        assert!(updated.enabled_toolsets_defaulted);
        assert_eq!(updated.enabled_toolsets, Some(Vec::new()));
    }

    #[test]
    fn listing_defaults_to_active_and_opts_into_paused_then_finished() {
        let active = CronJobRecord::new("active", "Active");
        let paused = paused_job("paused");
        let finished = finished_job("finished");
        let jobs = vec![active.clone(), paused.clone(), finished.clone()];

        assert_eq!(
            list_jobs_filtered(&jobs, false, false),
            vec![active.clone()]
        );
        assert_eq!(
            list_jobs_filtered(&jobs, true, false),
            vec![active.clone(), paused.clone()]
        );
        assert_eq!(
            list_jobs_filtered(&jobs, false, true),
            vec![active.clone(), finished.clone()]
        );
        assert_eq!(list_jobs_filtered(&jobs, true, true), jobs);

        let store = CronStore::with_jobs(jobs);
        assert_eq!(store.list_jobs_filtered(false, false), vec![active]);
    }

    #[test]
    fn effective_state_never_reports_an_enabled_job_as_paused() {
        let mut job = paused_job("half");
        job.enabled = true;
        assert_eq!(job.effective_state(), "scheduled");

        job.enabled = false;
        job.state = "scheduled".to_owned();
        job.paused_at = Some("2026-12-23T00:00:00Z".to_owned());
        assert_eq!(job.effective_state(), "paused");

        job.state = "completed".to_owned();
        assert_eq!(job.effective_state(), "completed");
        assert!(job.is_finished());
    }

    #[test]
    fn terminal_marker_survives_half_lifecycle_rewrites() {
        let job = CronJobRecord {
            enabled: true,
            state: "error".to_owned(),
            ..CronJobRecord::default()
        };
        assert_eq!(job.effective_state(), "error");
        assert!(job.is_finished());
        assert!(!job.is_active());
    }

    #[test]
    fn update_keeps_literal_and_captured_origins() {
        for job in [
            json!({"deliver": "origin"}),
            json!({"failure_deliver": "local, ORIGIN"}),
            json!({"origin": {"platform": "telegram", "chat_id": "555"}}),
        ] {
            assert_eq!(
                resolve_update_delivery(&job, Some("origin"), Some("telegram:-100999")),
                Some("origin".to_owned())
            );
        }
    }

    #[test]
    fn update_recognizes_a_list_valued_stored_origin() {
        for job in [
            json!({"deliver": ["origin"]}),
            json!({"deliver": ["local", " ORIGIN "]}),
            json!({"failure_deliver": ["origin"]}),
        ] {
            assert_eq!(
                resolve_update_delivery(&job, Some("origin"), Some("telegram:-100999")),
                Some("origin".to_owned())
            );
        }
    }

    #[test]
    fn update_resolves_only_unowned_or_explicitly_changed_delivery() {
        let job = json!({"deliver": "local"});
        assert_eq!(
            resolve_update_delivery(&job, Some("origin"), Some("telegram:-100999")),
            Some("telegram:-100999".to_owned())
        );

        let owned = json!({"deliver": ["origin"]});
        assert_eq!(
            resolve_update_delivery(&owned, Some("local"), Some("telegram:-100999")),
            Some("local".to_owned())
        );
        assert_eq!(resolve_update_delivery(&owned, None, Some("ambient")), None);
    }

    use std::cell::RefCell;

    struct FakeLedger {
        opens: RefCell<usize>,
        queries: RefCell<Vec<(String, String)>>,
        completed: Vec<String>,
        fail_on: Option<String>,
        fail_open: bool,
    }

    struct FakeScan<'a> {
        ledger: &'a FakeLedger,
    }

    impl FakeLedger {
        fn new(completed: &[&str]) -> Self {
            Self {
                opens: RefCell::new(0),
                queries: RefCell::new(Vec::new()),
                completed: completed.iter().map(|id| (*id).to_owned()).collect(),
                fail_on: None,
                fail_open: false,
            }
        }

        fn failing_on(mut self, job_id: &str) -> Self {
            self.fail_on = Some(job_id.to_owned());
            self
        }
    }

    impl OccurrenceLedger for FakeLedger {
        type Scan<'a> = FakeScan<'a>;

        fn open_scan(&self) -> Result<Self::Scan<'_>, String> {
            if self.fail_open {
                return Err("ledger unavailable".to_owned());
            }
            *self.opens.borrow_mut() += 1;
            Ok(FakeScan { ledger: self })
        }
    }

    impl OccurrenceScan for FakeScan<'_> {
        fn is_completed(&mut self, job_id: &str, scheduled_instant: &str) -> Result<bool, String> {
            self.ledger
                .queries
                .borrow_mut()
                .push((job_id.to_owned(), scheduled_instant.to_owned()));
            if self.ledger.fail_on.as_deref() == Some(job_id) {
                return Err("occurrence ledger read failed".to_owned());
            }
            Ok(self
                .ledger
                .completed
                .iter()
                .any(|completed| completed == job_id))
        }
    }

    fn instant(value: &str) -> OffsetDateTime {
        match OffsetDateTime::parse(value, &Rfc3339) {
            Ok(instant) => instant,
            Err(error) => panic!("test instant {value} did not parse: {error}"),
        }
    }

    fn due_job(id: &str) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: format!("job {id}"),
            next_run_at: Some("2026-12-30T12:00:00Z".to_owned()),
            ..CronJobRecord::default()
        }
    }

    #[test]
    fn one_scan_pass_reuses_a_single_ledger_handle_for_every_due_job() {
        let ledger = FakeLedger::new(&["finished"]);
        let jobs = vec![due_job("finished"), due_job("ready-a"), due_job("ready-b")];

        let scan = must(scan_due_jobs(
            &ledger,
            &jobs,
            instant("2026-12-30T12:05:00Z"),
        ));

        assert_eq!(*ledger.opens.borrow(), 1);
        assert_eq!(ledger.queries.borrow().len(), 3);
        assert_eq!(scan.already_completed, vec![due_job("finished")]);
        assert_eq!(scan.ready, vec![due_job("ready-a"), due_job("ready-b")]);
    }

    #[test]
    fn only_active_due_jobs_reach_the_ledger() {
        let ledger = FakeLedger::new(&[]);
        let mut future = due_job("future");
        future.next_run_at = Some("2026-12-30T13:00:00Z".to_owned());
        let mut paused = due_job("paused");
        paused.enabled = false;
        let mut unscheduled = due_job("unscheduled");
        unscheduled.next_run_at = None;
        let mut unparseable = due_job("unparseable");
        unparseable.next_run_at = Some("not-a-timestamp".to_owned());
        let jobs = vec![due_job("due"), future, paused, unscheduled, unparseable];

        let scan = must(scan_due_jobs(
            &ledger,
            &jobs,
            instant("2026-12-30T12:30:00Z"),
        ));

        assert_eq!(scan.ready, vec![due_job("due")]);
        assert_eq!(
            ledger.queries.borrow().as_slice(),
            &[("due".to_owned(), "2026-12-30T12:00:00Z".to_owned())]
        );
    }

    #[test]
    fn a_broken_occurrence_read_fails_the_whole_scan_closed() {
        let ledger = FakeLedger::new(&["finished"]).failing_on("broken");
        let jobs = vec![due_job("finished"), due_job("broken"), due_job("ready")];

        let error = must_err(scan_due_jobs(
            &ledger,
            &jobs,
            instant("2026-12-30T12:05:00Z"),
        ));

        assert_eq!(error, "occurrence ledger read failed");
        assert_eq!(*ledger.opens.borrow(), 1);
        assert_eq!(ledger.queries.borrow()[0].0, "finished");
    }

    #[test]
    fn an_unopenable_ledger_dispatches_nothing() {
        let mut ledger = FakeLedger::new(&[]);
        ledger.fail_open = true;
        let jobs = vec![due_job("ready")];

        let error = must_err(scan_due_jobs(
            &ledger,
            &jobs,
            instant("2026-12-30T12:05:00Z"),
        ));

        assert_eq!(error, "ledger unavailable");
        assert_eq!(*ledger.opens.borrow(), 0);
        assert_eq!(ledger.queries.borrow().len(), 0);
    }

    fn execution(
        id: &str,
        job_id: &str,
        status: &str,
        timestamp: i64,
    ) -> CronExecutionHistoryEntry {
        CronExecutionHistoryEntry {
            id: id.to_owned(),
            job_id: job_id.to_owned(),
            status: status.to_owned(),
            finished_at: OffsetDateTime::from_unix_timestamp(timestamp).ok(),
            claimed_at: OffsetDateTime::from_unix_timestamp(timestamp - 1).ok(),
        }
    }

    #[test]
    fn busy_job_cannot_evict_a_quiet_recurring_jobs_history() {
        let mut history = Vec::new();
        for index in 0..40 {
            history.push(execution(
                &format!("busy-{index}"),
                "busy",
                "completed",
                1_000 + index,
            ));
        }
        for index in 0..3 {
            history.push(execution(
                &format!("quiet-{index}"),
                "quiet",
                "completed",
                10 + index,
            ));
        }
        history.push(execution("active", "busy", "running", 2_000));
        let recurring = BTreeSet::from(["busy".to_owned(), "quiet".to_owned()]);

        let removed = prune_execution_history_with_caps(&mut history, Some(&recurring), 10, 3);

        for quiet in ["quiet-0", "quiet-1", "quiet-2"] {
            assert!(
                history
                    .iter()
                    .any(|entry| entry.id == quiet && entry.job_id == "quiet")
            );
            assert!(!removed.iter().any(|id| id == quiet));
        }
        assert!(history.iter().any(|entry| entry.id == "active"));
        assert_eq!(history.len(), 14);
        let terminal_busy = history
            .iter()
            .filter(|entry| entry.job_id == "busy" && entry.status == "completed")
            .count();
        assert_eq!(terminal_busy, 10);
    }

    #[test]
    fn pruning_never_removes_running_or_claimed_executions() {
        let mut history = vec![
            execution("old", "job", "completed", 1),
            execution("running", "job", "running", 5),
            execution("middle", "job", "failed", 2),
            execution("claimed", "job", "claimed", 4),
            execution("newest", "job", "completed", 3),
        ];
        let recurring = BTreeSet::from(["job".to_owned()]);

        let removed = prune_execution_history_with_caps(&mut history, Some(&recurring), 1, 0);

        assert_eq!(removed, vec!["old", "middle"]);
        assert_eq!(
            history
                .iter()
                .map(|entry| entry.id.as_str())
                .collect::<Vec<_>>(),
            vec!["running", "claimed", "newest"]
        );
        assert_eq!(
            history.iter().filter(|entry| !entry.is_terminal()).count(),
            2
        );
        assert!(!removed.iter().any(|id| id == "running" || id == "claimed"));
    }

    #[test]
    fn pruning_fails_closed_without_recurrence_metadata_and_reserves_no_one_time_share() {
        let mut history = vec![
            execution("old-once", "once", "completed", 1),
            execution("new-busy", "busy", "completed", 2),
        ];
        let recurring = BTreeSet::from(["busy".to_owned()]);
        assert_eq!(
            prune_execution_history_with_caps(&mut history, None, 1, 30),
            Vec::<String>::new()
        );
        assert_eq!(history.len(), 2);

        let removed = prune_execution_history_with_caps(
            &mut history,
            Some(&recurring),
            1,
            RETAINED_PER_RECURRING_JOB,
        );
        assert_eq!(removed, vec!["old-once"]);
        assert_eq!(history.len(), 1);
        assert_eq!(MAX_TERMINAL_EXECUTIONS, 1_000);
        assert_eq!(RETAINED_PER_RECURRING_JOB, 30);
    }

    fn must_err<T: std::fmt::Debug>(result: Result<T, String>) -> String {
        match result {
            Ok(value) => panic!("expected an error, got {value:?}"),
            Err(error) => error,
        }
    }
}
