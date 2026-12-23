//! Cron job records and the normalization rules shared by create and edit paths.
//!
//! This module is deliberately storage-neutral. The scheduler persists
//! [`CronJobRecord`] values through the state store, while callers can apply the
//! same toolset, pause, and finished-state rules without reimplementing them.

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
}
