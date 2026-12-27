//! Durable async-delegation coordination and reloaded fan-out outcomes.
//!
//! A delegated fan-out outlives the turn that dispatched it. The live child
//! roster is process memory, so a reload empties it; this ledger keeps one row
//! per async unit, its dispatch manifest, and its settled result. The readers
//! below reconstruct both failed tasks (newest first) and compact task
//! outcomes (oldest finished unit first, matching live append order).
//!
//! A call may be split into several units whose ids end in `-<k>`. Outcomes
//! therefore retain each task's index and key, and a full row read only keeps
//! calls whose read units cover every task the call expected. That prevents a
//! reloaded card from settling half of a split fan-out.
//!
//! Readers project each stored row once, borrowing every settled task's entry
//! and error source from the stored result instead of deep-cloning it per
//! task: `subagent.list` runs these reads on every chat open and on each poll
//! while a child runs, and the only child-authored text that leaves is a
//! failed task's error, which the gateway scrubs at its response boundary.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::{HermesError, HermesResult};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::store::StateStore;

/// How far back a finished delegation row is eligible for the roster readers.
pub const DELEGATION_FAILURE_WINDOW_SECONDS: f64 = 24.0 * 60.0 * 60.0;
/// Maximum finished unit rows one reloaded-outcome read inspects, and the
/// bound one inflight roster read shares so a single call never scans the
/// table unbounded.
pub const DELEGATION_OUTCOME_ROW_LIMIT: usize = 512;
/// Default number of failed tasks returned alongside reloaded outcomes.
pub const DELEGATION_FAILED_LIMIT: usize = 20;
/// Maximum UTF-8 byte length of a delegation identifier.
pub const MAX_DELEGATION_ID_BYTES: usize = 256;
/// Maximum stored ids one compression-lineage walk collects.
pub const MAX_SESSION_LINEAGE_IDS: usize = 200;
/// The dispatch-manifest fields safe to persist and replay.
pub const DELEGATION_TASK_FIELDS: &[&str] = &[
    "goal",
    "goals",
    "context",
    "toolsets",
    "role",
    "model",
    "is_batch",
    "task_indexes",
    "task_keys",
    "call_task_indexes",
    "inline",
];
/// Terminal task states that count as failures or never-started outcomes.
pub const DELEGATION_FAILURE_STATUSES: &[&str] = &[
    "cancelled",
    "error",
    "failed",
    "failure",
    "interrupted",
    "never_started",
    "refused",
    "stalled",
    "timeout",
    "unknown",
];

/// Delivery state stored with a completion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DelegationDelivery {
    /// Offered to the parent session.
    #[default]
    Pending,
    /// Recorded but not offered, because children report on their own.
    Delivered,
    /// No further delivery attempts remain.
    Dropped,
}

impl DelegationDelivery {
    /// Canonical stored spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Delivered => "delivered",
            Self::Dropped => "dropped",
        }
    }

    /// Parse a canonical stored spelling.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "pending" => Some(Self::Pending),
            "delivered" => Some(Self::Delivered),
            "dropped" => Some(Self::Dropped),
            _ => None,
        }
    }
}

/// The session selectors a finished-delegation read answers for.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegationSelectors {
    /// UI session id stamped at dispatch, when the producer had one.
    #[serde(default)]
    pub origin_ui_session_id: String,
    /// Stored parent session ids, including any trusted compression lineage.
    #[serde(default)]
    pub parent_session_ids: Vec<String>,
}

impl DelegationSelectors {
    /// Select no session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Select one stored parent session id.
    #[must_use]
    pub fn for_parent(parent_session_id: impl Into<String>) -> Self {
        Self {
            parent_session_ids: vec![parent_session_id.into()],
            ..Self::default()
        }
    }

    /// Add the UI session id stamped at dispatch.
    #[must_use]
    pub fn with_origin(mut self, origin_ui_session_id: impl Into<String>) -> Self {
        self.origin_ui_session_id = origin_ui_session_id.into();
        self
    }

    /// Add more stored ids of the same conversation.
    #[must_use]
    pub fn with_lineage<I, S>(mut self, parent_session_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.parent_session_ids
            .extend(parent_session_ids.into_iter().map(Into::into));
        self
    }

    fn is_empty(&self) -> bool {
        self.origin_ui_session_id.trim().is_empty()
            && !self
                .parent_session_ids
                .iter()
                .any(|id| !id.trim().is_empty())
    }

    fn normalized_parents(&self) -> Vec<String> {
        let mut parents: Vec<String> = self
            .parent_session_ids
            .iter()
            .map(|id| id.trim())
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .collect();
        parents.sort();
        parents.dedup();
        // The stored compression lineage is capped at the same bound, so a
        // caller cannot expand the SQL `OR` predicate without limit.
        parents.truncate(MAX_SESSION_LINEAGE_IDS);
        parents
    }
}

/// One async unit's dispatch manifest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DelegationDispatch {
    /// Unit identifier; a split call's units end in `-<k>`.
    pub delegation_id: String,
    /// Platform routing key that dispatched the unit.
    pub origin_session: String,
    /// UI session id stamped at dispatch.
    pub origin_ui_session_id: String,
    /// Stored parent session id.
    pub parent_session_id: Option<String>,
    /// Durable origin session id.
    pub origin_session_id: String,
    /// Unix seconds at dispatch.
    pub dispatched_at: f64,
    /// Dispatch manifest, including task indexes and keys.
    pub task: Value,
}

impl DelegationDispatch {
    /// Build a dispatch with the required identity, time, and manifest.
    #[must_use]
    pub fn new(delegation_id: impl Into<String>, dispatched_at: f64, task: Value) -> Self {
        Self {
            delegation_id: delegation_id.into(),
            dispatched_at,
            task,
            ..Self::default()
        }
    }

    /// Attach the stored parent session id.
    #[must_use]
    pub fn with_parent_session_id(mut self, parent_session_id: impl Into<String>) -> Self {
        self.parent_session_id = Some(parent_session_id.into());
        self
    }
}

/// One async unit's terminal result.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DelegationCompletion {
    /// Unit identifier.
    pub delegation_id: String,
    /// Terminal unit state.
    pub state: String,
    /// Unix seconds at completion.
    pub completed_at: f64,
    /// Completion event payload.
    pub event: Value,
    /// Settled result payload.
    pub result: Value,
    /// Delivery state recorded with the completion.
    pub delivery: DelegationDelivery,
}

impl DelegationCompletion {
    /// Build a pending completion.
    #[must_use]
    pub fn new(
        delegation_id: impl Into<String>,
        state: impl Into<String>,
        completed_at: f64,
        event: Value,
        result: Value,
    ) -> Self {
        Self {
            delegation_id: delegation_id.into(),
            state: state.into(),
            completed_at,
            event,
            result,
            delivery: DelegationDelivery::Pending,
        }
    }

    /// Set the delivery state recorded with the completion.
    #[must_use]
    pub fn with_delivery(mut self, delivery: DelegationDelivery) -> Self {
        self.delivery = delivery;
        self
    }
}

/// One terminal unit row as the reloaded-history reader sees it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FinishedDelegationRow {
    /// Unit identifier.
    pub delegation_id: String,
    /// Terminal state.
    pub state: String,
    /// Unix seconds at dispatch.
    pub dispatched_at: f64,
    /// Unix seconds at completion, when known.
    pub completed_at: Option<f64>,
    /// Dispatch manifest.
    pub task: Value,
    /// Settled result payload.
    pub result: Value,
}

/// One settled task of a finished unit.
#[derive(Debug, Clone, PartialEq)]
pub struct FinishedDelegationTask {
    /// Call-wide task index.
    pub task_index: usize,
    /// Task status.
    pub status: String,
    /// The task's result entry.
    pub entry: Value,
    /// The unit's whole result payload.
    pub result: Value,
}

/// One inflight unit row as the whole-call reader sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct InflightDelegationRow {
    /// Unit identifier; a split call's units end in `-<k>`.
    pub delegation_id: String,
    /// Stored parent session id.
    pub parent_session_id: Option<String>,
    /// Dispatch manifest.
    pub task: Value,
}

/// One failed task shown by the roster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailedDelegation {
    /// Unit identifier.
    pub delegation_id: String,
    /// Call-wide task index.
    pub task_index: usize,
    /// Failure status.
    pub status: String,
    /// The task goal, when the manifest carried one.
    pub goal: String,
    /// Failure detail, when one was recorded.
    pub error: Option<String>,
    /// Unix seconds at dispatch.
    pub dispatched_at: f64,
    /// Unix seconds at completion, when known.
    pub completed_at: Option<f64>,
}

/// One compact settled-task outcome returned by `subagent.list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DelegationOutcome {
    /// Unit identifier.
    pub delegation_id: String,
    /// Call-wide task index.
    pub task_index: usize,
    /// Settled task status.
    pub status: String,
}

/// Failed tasks and compact settled outcomes from one durable read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DelegationOutcomePage {
    /// Recently failed tasks, newest first.
    pub failed: Vec<FailedDelegation>,
    /// Settled tasks, oldest finished unit first.
    pub outcomes: Vec<DelegationOutcome>,
}

/// Return the delegate call a unit belongs to: split units are `<call>-<k>`.
#[must_use]
pub fn delegation_call_key(delegation_id: &str) -> &str {
    let bytes = delegation_id.as_bytes();
    let mut digit_start = bytes.len();
    while digit_start > 0 && bytes[digit_start - 1].is_ascii_digit() {
        digit_start -= 1;
    }
    if digit_start < bytes.len() && digit_start > 0 && bytes[digit_start - 1] == b'-' {
        &delegation_id[..digit_start - 1]
    } else {
        delegation_id
    }
}

/// Keep only the safe dispatch-manifest fields.
#[must_use]
pub fn sanitize_delegation_task(task: &Value) -> Value {
    let Some(object) = task.as_object() else {
        return Value::Object(Map::new());
    };
    let mut safe = Map::new();
    for field in DELEGATION_TASK_FIELDS {
        if let Some(value) = object.get(*field) {
            safe.insert((*field).to_owned(), value.clone());
        }
    }
    Value::Object(safe)
}

/// The task indexes a manifest names under `key`; absent means every goal.
#[must_use]
pub fn task_indexes_for(task: &Value, key: &str) -> BTreeSet<usize> {
    if let Some(indexes) = task.get(key).and_then(Value::as_array) {
        let parsed: BTreeSet<usize> = indexes.iter().filter_map(index_from_value).collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    let goal_count = task
        .get("goals")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    (0..goal_count.max(1)).collect()
}

/// Per call, the expected task indexes no read row covers.
///
/// A call expects the tasks it handed to its units (`call_task_indexes`;
/// absent: every goal), and a row covers the tasks its manifest names
/// (`task_indexes`; absent: every goal). A refused task never ran and is not
/// expected; a unit that fell back inline records a row of its own.
#[must_use]
pub fn missing_task_indexes(rows: &[FinishedDelegationRow]) -> BTreeMap<String, BTreeSet<usize>> {
    let mut covered: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut expected: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for row in rows {
        let call = delegation_call_key(&row.delegation_id).to_owned();
        covered
            .entry(call.clone())
            .or_default()
            .extend(task_indexes_for(&row.task, "task_indexes"));
        expected
            .entry(call)
            .or_default()
            .extend(task_indexes_for(&row.task, "call_task_indexes"));
    }
    expected
        .into_iter()
        .filter_map(|(call, want)| {
            let gap: BTreeSet<usize> = match covered.get(&call) {
                Some(have) => want.difference(have).copied().collect(),
                None => want,
            };
            (!gap.is_empty()).then_some((call, gap))
        })
        .collect()
}

/// Task indexes held by still-running units, by call.
#[must_use]
pub fn running_task_indexes(rows: &[InflightDelegationRow]) -> BTreeMap<String, BTreeSet<usize>> {
    let mut held: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for row in rows {
        held.entry(delegation_call_key(&row.delegation_id).to_owned())
            .or_default()
            .extend(task_indexes_for(&row.task, "task_indexes"));
    }
    held
}

/// Keep the rows of each call that is whole or still ongoing.
///
/// A call missing an expected task is ongoing when its running units hold
/// every missing task; else the call was truncated (a unit was pruned or
/// finished outside the read window) and is left out whole, so a reloaded
/// card never settles half of a split fan-out.
#[must_use]
pub fn uncut_finished_calls(
    rows: Vec<FinishedDelegationRow>,
    running: &BTreeMap<String, BTreeSet<usize>>,
) -> Vec<FinishedDelegationRow> {
    let missing = missing_task_indexes(&rows);
    rows.into_iter()
        .filter(|row| {
            let call = delegation_call_key(&row.delegation_id);
            missing
                .get(call)
                .is_none_or(|gap| running.get(call).is_some_and(|held| gap.is_subset(held)))
        })
        .collect()
}

/// One settled task projected from a stored row without copying it. The entry
/// and the unit's result are borrowed from the stored row, so reading
/// delegation outcomes never deep-clones a stored result per task; only the
/// stand-in entry of a task that never reported is owned.
struct DelegationTaskRef<'a> {
    /// Call-wide task index.
    task_index: usize,
    /// Task status, lowercased.
    status: String,
    /// The task's stored result entry, or a synthetic stand-in.
    entry: Cow<'a, Value>,
    /// The unit's whole stored result payload.
    result: &'a Value,
}

/// The settled tasks of one unit as borrowed projections of the stored row,
/// in settlement order.
fn delegation_task_refs(row: &FinishedDelegationRow) -> Vec<DelegationTaskRef<'_>> {
    if waiting_to_resume(&row.result) {
        return Vec::new();
    }
    let mut entries: Vec<Cow<'_, Value>> = result_task_entry_refs(row)
        .into_iter()
        .map(Cow::Borrowed)
        .collect();
    if entries.is_empty() && is_failure_status(&row.state) {
        entries = synthetic_task_entries(&row.task, &row.state)
            .into_iter()
            .map(Cow::Owned)
            .collect();
    }
    if is_batch_task(&row.task) {
        entries = indexed_batch_entry_refs(&row.task, entries);
    }
    entries
        .into_iter()
        .filter(|entry| !waiting_to_resume(entry))
        .map(|entry| DelegationTaskRef {
            task_index: task_index_for_entry(&entry, &row.task),
            status: entry
                .get("status")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|status| !status.is_empty())
                .map_or_else(|| row.state.to_ascii_lowercase(), str::to_ascii_lowercase),
            entry,
            result: &row.result,
        })
        .collect()
}

/// The settled tasks of one unit. A child waiting on automatic resume is not settled.
#[must_use]
pub fn finished_delegation_tasks(row: &FinishedDelegationRow) -> Vec<FinishedDelegationTask> {
    let batch = is_batch_task(&row.task);
    delegation_task_refs(row)
        .into_iter()
        .map(|task| {
            let mut entry = task.entry.into_owned();
            if batch {
                entry["task_index"] = json!(task.task_index);
            }
            FinishedDelegationTask {
                task_index: task.task_index,
                status: task.status,
                entry,
                result: task.result.to_owned(),
            }
        })
        .collect()
}

/// Collect the failed tasks of `rows`, preserving their newest-first order.
///
/// A unit marked `inline` ran inside the tool call, so its failures were
/// returned there and are never reported again here.
#[must_use]
pub fn failed_delegations_from_rows(
    rows: &[FinishedDelegationRow],
    limit: usize,
) -> Vec<FailedDelegation> {
    if limit == 0 {
        return Vec::new();
    }
    let mut failed = Vec::new();
    for row in rows {
        if row.task.get("inline").is_some_and(truthy) {
            continue;
        }
        for task in delegation_task_refs(row) {
            if !is_failure_status(&task.status) {
                continue;
            }
            let error = error_for_task(&task);
            failed.push(FailedDelegation {
                delegation_id: row.delegation_id.clone(),
                task_index: task.task_index,
                status: task.status,
                goal: goal_for_task(&row.task, task.task_index),
                error,
                dispatched_at: row.dispatched_at,
                completed_at: row.completed_at,
            });
            if failed.len() == limit {
                return failed;
            }
        }
    }
    failed
}

/// Collect compact task outcomes, oldest finished unit first.
#[must_use]
pub fn delegation_outcomes_from_rows(rows: &[FinishedDelegationRow]) -> Vec<DelegationOutcome> {
    let mut outcomes = Vec::new();
    for row in rows.iter().rev() {
        for task in delegation_task_refs(row) {
            outcomes.push(DelegationOutcome {
                delegation_id: row.delegation_id.clone(),
                task_index: task.task_index,
                status: task.status,
            });
        }
    }
    outcomes
}

/// Build the failed roster and compact outcomes from one projection per row.
///
/// `subagent.list` reads this on every chat open and on each poll while a
/// child runs, so every stored row is projected once and shared by both
/// readers: `failed` keeps newest-first order under the cap while `outcomes`
/// keeps oldest-finished-unit-first order.
fn delegation_page_from_rows(
    rows: &[FinishedDelegationRow],
    failed_limit: usize,
) -> DelegationOutcomePage {
    let mut failed = Vec::new();
    let mut outcomes = Vec::new();
    for row in rows {
        let tasks = delegation_task_refs(row);
        if !row.task.get("inline").is_some_and(truthy) {
            for task in &tasks {
                if failed.len() >= failed_limit {
                    break;
                }
                if !is_failure_status(&task.status) {
                    continue;
                }
                failed.push(FailedDelegation {
                    delegation_id: row.delegation_id.clone(),
                    task_index: task.task_index,
                    status: task.status.clone(),
                    goal: goal_for_task(&row.task, task.task_index),
                    error: error_for_task(task),
                    dispatched_at: row.dispatched_at,
                    completed_at: row.completed_at,
                });
            }
        }
        // Rows arrive newest first while outcomes leave oldest finished unit
        // first, so each row's tasks are pushed reversed and the whole list
        // is reversed once at the end.
        for task in tasks.iter().rev() {
            outcomes.push(DelegationOutcome {
                delegation_id: row.delegation_id.clone(),
                task_index: task.task_index,
                status: task.status.clone(),
            });
        }
    }
    outcomes.reverse();
    DelegationOutcomePage { failed, outcomes }
}

/// The stored result's task entries as references, without copying them: the
/// `results` array's items, or the whole result object for a single task.
fn result_task_entry_refs(row: &FinishedDelegationRow) -> Vec<&Value> {
    if let Some(results) = row.result.get("results").and_then(Value::as_array) {
        return results.iter().collect();
    }
    if is_batch_task(&row.task) {
        return Vec::new();
    }
    if row.result.is_object() {
        vec![&row.result]
    } else {
        Vec::new()
    }
}

fn synthetic_task_entries(task: &Value, state: &str) -> Vec<Value> {
    task_indexes_for(task, "task_indexes")
        .into_iter()
        .map(|task_index| {
            let key = task_key_for(task, task_index);
            let mut entry = json!({
                "task_index": task_index,
                "status": state.to_ascii_lowercase(),
            });
            if let Some(key) = key {
                entry["key"] = Value::String(key);
            }
            entry
        })
        .collect()
}

fn is_batch_task(task: &Value) -> bool {
    task.get("is_batch")
        .and_then(Value::as_bool)
        .is_some_and(|batch| batch)
}

/// A batch row's entries as borrowed projections: an entry that lost its task
/// index (corrupt or foreign row) is dropped, and every task no readable entry
/// covers is then reported `unknown`, never as another task's result. The
/// resolved index rides in the projection instead of being written into the
/// entry, so the stored result is never rewritten or copied. An entry carrying
/// a manifest key still resolves to that key's task index.
fn indexed_batch_entry_refs<'a>(task: &Value, entries: Vec<Cow<'a, Value>>) -> Vec<Cow<'a, Value>> {
    let mut readable: Vec<(usize, Cow<'a, Value>)> = Vec::new();
    let mut covered: BTreeSet<usize> = BTreeSet::new();
    let mut dropped = false;
    for entry in entries {
        match resolved_task_index(&entry, task) {
            Some(index) => {
                covered.insert(index);
                readable.push((index, entry));
            }
            None => dropped = true,
        }
    }
    if dropped {
        for index in task_indexes_for(task, "task_indexes") {
            if !covered.contains(&index) {
                readable.push((
                    index,
                    Cow::Owned(unfinished_task_entry(
                        task,
                        index,
                        "unknown",
                        "its result entry was unreadable (no valid task_index)",
                    )),
                ));
            }
        }
    }
    readable.sort_by_key(|(index, _)| *index);
    readable.into_iter().map(|(_, entry)| entry).collect()
}

/// The stand-in result of a task that never reported, still carrying the
/// caller's manifest key.
fn unfinished_task_entry(task: &Value, task_index: usize, status: &str, error: &str) -> Value {
    let mut entry = json!({
        "task_index": task_index,
        "status": status,
        "summary": Value::Null,
        "error": error,
    });
    if let Some(key) = task_key_for(task, task_index) {
        entry["key"] = Value::String(key);
    }
    entry
}

/// An entry's task index: its own integer, else its manifest key's index.
fn resolved_task_index(entry: &Value, task: &Value) -> Option<usize> {
    if let Some(index) = index_from_value(&entry["task_index"]) {
        return Some(index);
    }
    let key = entry.get("key").and_then(Value::as_str)?;
    let keys = task.get("task_keys").and_then(Value::as_object)?;
    keys.iter().find_map(|(index, value)| {
        (value.as_str() == Some(key))
            .then(|| index.parse::<usize>().ok())
            .flatten()
    })
}

fn task_index_for_entry(entry: &Value, task: &Value) -> usize {
    resolved_task_index(entry, task).unwrap_or(0)
}

fn task_key_for(task: &Value, task_index: usize) -> Option<String> {
    task.get("task_keys")
        .and_then(Value::as_object)
        .and_then(|keys| keys.get(&task_index.to_string()))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn goal_for_task(task: &Value, task_index: usize) -> String {
    if let Some(goals) = task.get("goals").and_then(Value::as_array)
        && let Some(goal) = goals.get(task_index).and_then(Value::as_str)
    {
        return goal.to_owned();
    }
    task.get("goal")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn error_for_task(finished: &DelegationTaskRef<'_>) -> Option<String> {
    finished
        .entry
        .get("error")
        .or_else(|| finished.result.get("error"))
        .filter(|value| !value.is_null())
        .map(value_text)
        .filter(|error| !error.is_empty())
}

fn value_text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

fn index_from_value(value: &Value) -> Option<usize> {
    if let Some(index) = value.as_u64() {
        return usize::try_from(index).ok();
    }
    if let Some(index) = value.as_i64() {
        return usize::try_from(index).ok();
    }
    value
        .as_str()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
}

fn waiting_to_resume(value: &Value) -> bool {
    // A ledger result entry (or whole result) for a child still waiting on its
    // promised automatic resume, or an automatic attempt that never started:
    // neither is an outcome the parent is told about yet.
    value.get("auto_resume").is_some_and(Value::is_object)
        || value.get("waiting_to_resume").is_some_and(truthy)
        || value.get("unstarted_auto").is_some_and(truthy)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

fn is_failure_status(status: &str) -> bool {
    DELEGATION_FAILURE_STATUSES.contains(&status.to_ascii_lowercase().as_str())
}

fn storage_error(error: &rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

fn now_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |duration| duration.as_secs_f64())
}

fn validate_delegation_id(delegation_id: &str) -> HermesResult<()> {
    if delegation_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "delegation_id must not be empty".to_owned(),
        ));
    }
    if delegation_id.len() > MAX_DELEGATION_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "delegation_id exceeds {MAX_DELEGATION_ID_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_timestamp(timestamp: f64, field: &str) -> HermesResult<()> {
    if !timestamp.is_finite() || timestamp < 0.0 {
        return Err(HermesError::Validation(format!(
            "{field} must be a finite non-negative Unix timestamp"
        )));
    }
    Ok(())
}

impl StateStore {
    /// Record one async unit's dispatch manifest.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an empty or oversized id or a bad
    /// timestamp, and a storage error when the transaction fails.
    pub fn record_delegation_dispatch(&self, dispatch: &DelegationDispatch) -> HermesResult<()> {
        self.record_delegation_dispatches(std::slice::from_ref(dispatch))
    }

    /// Record a call's units in one transaction.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an invalid row and a storage error when
    /// the transaction fails.
    pub fn record_delegation_dispatches(
        &self,
        dispatches: &[DelegationDispatch],
    ) -> HermesResult<()> {
        if dispatches.is_empty() {
            return Ok(());
        }
        let updated_at = now_seconds();
        let owner_pid = i64::from(std::process::id());
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| storage_error(&e))?;
        for dispatch in dispatches {
            validate_delegation_id(&dispatch.delegation_id)?;
            validate_timestamp(dispatch.dispatched_at, "dispatched_at")?;
            let task_json = serde_json::to_string(&sanitize_delegation_task(&dispatch.task))?;
            transaction
                .execute(
                    "INSERT INTO async_delegations \
                     (delegation_id, origin_session, origin_ui_session_id, parent_session_id, \
                      state, dispatched_at, updated_at, delivery_state, delivery_attempts, \
                      owner_pid, task_json, origin_session_id) \
                     VALUES (?1, ?2, ?3, ?4, 'running', ?5, ?6, 'pending', 0, ?7, ?8, ?9) \
                     ON CONFLICT(delegation_id) DO NOTHING",
                    params![
                        dispatch.delegation_id,
                        dispatch.origin_session,
                        dispatch.origin_ui_session_id,
                        dispatch.parent_session_id,
                        dispatch.dispatched_at,
                        updated_at,
                        owner_pid,
                        task_json,
                        dispatch.origin_session_id,
                    ],
                )
                .map_err(|e| storage_error(&e))?;
        }
        transaction.commit().map_err(|e| storage_error(&e))
    }

    /// Record a terminal result for one running unit.
    ///
    /// Returns `false` when no running dispatch row exists for the id, either
    /// because it is missing or because a terminal completion already settled
    /// it. A later completion never overwrites an earlier terminal state.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an invalid id, state, or timestamp, and
    /// a storage error when the transaction fails.
    pub fn record_delegation_completion(
        &self,
        completion: &DelegationCompletion,
    ) -> HermesResult<bool> {
        validate_delegation_id(&completion.delegation_id)?;
        validate_timestamp(completion.completed_at, "completed_at")?;
        let state = completion.state.trim().to_ascii_lowercase();
        if state.is_empty() {
            return Err(HermesError::Validation(
                "delegation completion state must not be empty".to_owned(),
            ));
        }
        let event_json = serde_json::to_string(&completion.event)?;
        let result_json = serde_json::to_string(&completion.result)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE async_delegations SET state = ?1, completed_at = ?2, updated_at = ?3, \
                 event_json = ?4, result_json = ?5, delivery_state = ?6 \
                 WHERE delegation_id = ?7 AND state = 'running'",
                params![
                    state,
                    completion.completed_at,
                    now_seconds(),
                    event_json,
                    result_json,
                    completion.delivery.as_str(),
                    completion.delegation_id,
                ],
            )
            .map_err(|e| storage_error(&e))?;
        Ok(changed == 1)
    }

    /// Merge one finished child into a still-running unit's partial result.
    ///
    /// Returns `false` when the unit is not running or no longer exists.
    ///
    /// # Errors
    ///
    /// Returns a validation error for an invalid id and a storage error when
    /// the transaction fails.
    pub fn record_delegation_unit_child(
        &self,
        delegation_id: &str,
        entry: &Value,
    ) -> HermesResult<bool> {
        validate_delegation_id(delegation_id)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| storage_error(&e))?;
        let existing: Option<Option<String>> = transaction
            .query_row(
                "SELECT result_json FROM async_delegations \
                 WHERE delegation_id = ?1 AND state = 'running'",
                params![delegation_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| storage_error(&e))?;
        let Some(existing) = existing else {
            return Ok(false);
        };
        let mut partial = existing
            .as_deref()
            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({}));
        let incoming_index = entry.get("task_index").and_then(Value::as_i64);
        let mut results: Vec<Value> = partial
            .get("results")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        results.retain(|item| {
            incoming_index.is_none()
                || item.get("task_index").and_then(Value::as_i64) != incoming_index
        });
        results.push(entry.clone());
        partial = json!({"results": results, "partial": true});
        let result_json = serde_json::to_string(&partial)?;
        transaction
            .execute(
                "UPDATE async_delegations SET result_json = ?1, updated_at = ?2 \
                 WHERE delegation_id = ?3 AND state = 'running'",
                params![result_json, now_seconds(), delegation_id],
            )
            .map_err(|e| storage_error(&e))?;
        transaction.commit().map_err(|e| storage_error(&e))?;
        Ok(true)
    }

    /// List finished units matching any selector, newest completion first.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn list_finished_delegations(
        &self,
        selectors: &DelegationSelectors,
        limit: usize,
        now: Option<f64>,
    ) -> HermesResult<Vec<FinishedDelegationRow>> {
        if limit == 0 || selectors.is_empty() {
            return Ok(Vec::new());
        }
        let Some(connection) = self.snapshot_connection()? else {
            let connection = self.lock()?;
            return list_finished_delegations_on(&connection, selectors, limit, now);
        };
        list_finished_delegations_on(&connection, selectors, limit, now)
    }

    /// Recently failed async tasks owned by a session, newest first.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn failed_delegations_for_session(
        &self,
        selectors: &DelegationSelectors,
        limit: usize,
        now: Option<f64>,
    ) -> HermesResult<Vec<FailedDelegation>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        // Read the bounded whole-call window before filtering an inline or
        // succeeded unit, so older failures are not hidden behind a page of
        // rows that cannot contribute a failure.
        let rows = self.list_finished_delegations(selectors, DELEGATION_OUTCOME_ROW_LIMIT, now)?;
        Ok(failed_delegations_from_rows(
            &rows,
            limit.min(DELEGATION_OUTCOME_ROW_LIMIT),
        ))
    }

    /// The newest running unit rows, bounded by
    /// [`DELEGATION_OUTCOME_ROW_LIMIT`], for whole-call reads that must know
    /// which tasks are still inflight.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn list_inflight_delegations(&self) -> HermesResult<Vec<InflightDelegationRow>> {
        let Some(connection) = self.snapshot_connection()? else {
            let connection = self.lock()?;
            return list_inflight_delegations_on(&connection);
        };
        list_inflight_delegations_on(&connection)
    }

    /// The stored ids of one conversation's physical segments: the session and
    /// every ancestor recorded through its `parent_session_id` chain, tip
    /// first.
    ///
    /// Unlike [`StateStore::session_compression_lineage`], this walk does not
    /// require a parent to have ended with the durable `compression` stop
    /// reason: a rewind can prune rows under any stored ancestor segment, and
    /// a recorded parent link remains a segment id even when the parent row
    /// itself was already pruned. The walk is bounded by
    /// [`MAX_SESSION_LINEAGE_IDS`] and stops on a repeated id.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn session_physical_lineage(&self, session_id: &str) -> HermesResult<Vec<String>> {
        let connection = self.lock()?;
        physical_lineage_on(&connection, session_id)
    }

    /// The stored ids of one session's conversation: the session and the
    /// ancestors it continues through verified compression links (a rotating
    /// compression moves a conversation to a new id while calls dispatched
    /// before it stay stamped with the old one). Each hop requires the parent
    /// to have ended with the durable `compression` stop reason, so branch,
    /// reset, and delegation parents are never traversed. The walk is bounded
    /// and cycle-safe.
    ///
    /// Each hop reads only the ancestor's `parent_session_id` and stop reason,
    /// once, never the rest of the session row.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn session_compression_lineage(&self, session_id: &str) -> HermesResult<Vec<String>> {
        let connection = self.lock()?;
        let mut lineage = vec![session_id.to_owned()];
        let mut current_row = lineage_row_on(&connection, session_id)?;
        while lineage.len() < MAX_SESSION_LINEAGE_IDS {
            let Some(row) = current_row.take() else {
                break;
            };
            let Some(parent) = row
                .parent_session_id
                .as_deref()
                .map(str::trim)
                .filter(|parent| !parent.is_empty())
            else {
                break;
            };
            if lineage.iter().any(|id| id == parent) {
                break;
            }
            let Some(parent_row) = lineage_row_on(&connection, parent)? else {
                break;
            };
            if parent_row.end_reason.as_deref().map(str::trim) != Some("compression") {
                break;
            }
            lineage.push(parent.to_owned());
            current_row = Some(parent_row);
        }
        Ok(lineage)
    }

    /// The newest continuation of `session_id`: the terminal session reached
    /// by walking forward along `parent_session_id` edges, taking the newest
    /// child whenever a session continued more than once.
    ///
    /// Returns `Ok(None)` when the session has no child continuation, and
    /// `Ok(Some(tip))` when a continuation chain exists. The walk is bounded
    /// by [`MAX_SESSION_LINEAGE_IDS`] and cycle-safe: a continuation cycle
    /// and a chain longer than the bound are corrupt lineage, answered with
    /// an error rather than a tip that no live session provably holds.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails, when the lineage contains
    /// a continuation cycle, or when the chain exceeds
    /// [`MAX_SESSION_LINEAGE_IDS`].
    pub fn session_continuation_tip(&self, session_id: &str) -> HermesResult<Option<String>> {
        let connection = self.lock()?;
        let mut seen = BTreeSet::from([session_id.to_owned()]);
        let mut current = session_id.to_owned();
        let mut continued = false;
        while seen.len() < MAX_SESSION_LINEAGE_IDS {
            let child: Option<String> = connection
                .query_row(
                    "SELECT id FROM sessions WHERE parent_session_id = ?1 \
                     ORDER BY created_at DESC, rowid DESC LIMIT 1",
                    params![current],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|e| storage_error(&e))?;
            let Some(child) = child else {
                return Ok(continued.then_some(current));
            };
            let child = child.trim();
            if child.is_empty() {
                return Ok(continued.then_some(current));
            }
            if !seen.insert(child.to_owned()) {
                return Err(HermesError::Storage(
                    "session continuation lineage contains a cycle".to_owned(),
                ));
            }
            continued = true;
            child.clone_into(&mut current);
        }
        Err(HermesError::Storage(
            "session continuation lineage exceeds the stored lineage limit".to_owned(),
        ))
    }

    /// Finished outcomes for a reloaded fan-out card.
    ///
    /// `failed` is newest first. `outcomes` is oldest finished unit first so a
    /// client's recency bound drops the oldest calls. A call is never cut: a
    /// call whose units were pruned or finished outside the read is left out
    /// whole, while a call whose other units still run keeps its finished
    /// tasks.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn delegation_outcomes_for_session(
        &self,
        selectors: &DelegationSelectors,
        now: Option<f64>,
    ) -> HermesResult<DelegationOutcomePage> {
        self.delegation_outcomes_for_session_with_limit(selectors, DELEGATION_FAILED_LIMIT, now)
    }

    /// Like [`StateStore::delegation_outcomes_for_session`] with a failed-task cap.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails.
    pub fn delegation_outcomes_for_session_with_limit(
        &self,
        selectors: &DelegationSelectors,
        failed_limit: usize,
        now: Option<f64>,
    ) -> HermesResult<DelegationOutcomePage> {
        let rows = self.finished_delegation_rows(selectors, now)?;
        // Filter the whole bounded row window, not a pre-sliced prefix:
        // inline and succeeded rows cannot consume the failure budget.
        Ok(delegation_page_from_rows(&rows, failed_limit))
    }

    /// The whole-call finished rows backing a reloaded fan-out history.
    ///
    /// When the read misses an expected task of any call, the running units
    /// are read before a fresh finished read, so units that finished between
    /// the two reads are covered; a call still missing tasks no running unit
    /// holds is truncated and left out whole.
    ///
    /// # Errors
    ///
    /// Returns a storage error when either read fails.
    fn finished_delegation_rows(
        &self,
        selectors: &DelegationSelectors,
        now: Option<f64>,
    ) -> HermesResult<Vec<FinishedDelegationRow>> {
        let rows = self.list_finished_delegations(selectors, DELEGATION_OUTCOME_ROW_LIMIT, now)?;
        if missing_task_indexes(&rows).is_empty() {
            return Ok(rows);
        }
        let inflight = self.list_inflight_delegations()?;
        let running = running_task_indexes(&inflight);
        let rows = self.list_finished_delegations(selectors, DELEGATION_OUTCOME_ROW_LIMIT, now)?;
        Ok(uncut_finished_calls(rows, &running))
    }
}

/// Walk recorded `parent_session_id` links without requiring a compression
/// stop reason or the parent row itself to still exist.
fn physical_lineage_on(connection: &Connection, session_id: &str) -> HermesResult<Vec<String>> {
    let mut lineage = vec![session_id.to_owned()];
    let mut current = session_id.to_owned();
    while lineage.len() < MAX_SESSION_LINEAGE_IDS {
        let parent = connection
            .query_row(
                "SELECT parent_session_id FROM sessions WHERE id = ?1",
                params![current],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()
            .map_err(|error| storage_error(&error))?
            .flatten();
        let Some(parent) = parent else {
            break;
        };
        let parent = parent.trim();
        if parent.is_empty() || lineage.iter().any(|id| id == parent) {
            break;
        }
        lineage.push(parent.to_owned());
        parent.clone_into(&mut current);
    }
    Ok(lineage)
}

/// One lineage hop's minimal session columns.
struct LineageRow {
    parent_session_id: Option<String>,
    end_reason: Option<String>,
}

/// Read only the columns a lineage hop needs, never a full session row.
fn lineage_row_on(connection: &Connection, session_id: &str) -> HermesResult<Option<LineageRow>> {
    connection
        .query_row(
            "SELECT s.parent_session_id, st.reason
             FROM sessions s
             LEFT JOIN session_stops st ON st.session_id = s.id
             WHERE s.id = ?1",
            params![session_id],
            |row| {
                Ok(LineageRow {
                    parent_session_id: row.get(0)?,
                    end_reason: row.get(1)?,
                })
            },
        )
        .optional()
        .map_err(|error| storage_error(&error))
}

fn list_finished_delegations_on(
    connection: &Connection,
    selectors: &DelegationSelectors,
    limit: usize,
    now: Option<f64>,
) -> HermesResult<Vec<FinishedDelegationRow>> {
    let mut selector_columns = Vec::new();
    let mut values = Vec::new();
    let origin = selectors.origin_ui_session_id.trim();
    if !origin.is_empty() {
        selector_columns.push("origin_ui_session_id");
        values.push(SqlValue::Text(origin.to_owned()));
    }
    for parent in selectors.normalized_parents() {
        selector_columns.push("parent_session_id");
        values.push(SqlValue::Text(parent));
    }
    if selector_columns.is_empty() {
        return Ok(Vec::new());
    }
    let owner_sql = selector_columns
        .iter()
        .enumerate()
        .map(|(index, column)| {
            let position = index + 1;
            format!("{column} = ?{position}")
        })
        .collect::<Vec<_>>()
        .join(" OR ");
    let cutoff_index = values.len() + 1;
    let limit_index = cutoff_index + 1;
    let cutoff = now
        .filter(|timestamp| timestamp.is_finite())
        .unwrap_or_else(now_seconds)
        - DELEGATION_FAILURE_WINDOW_SECONDS;
    values.push(SqlValue::Real(cutoff));
    values.push(SqlValue::Integer(i64::try_from(limit).unwrap_or(i64::MAX)));
    let sql = format!(
        "SELECT delegation_id, state, dispatched_at, completed_at, task_json, result_json \
         FROM async_delegations \
         WHERE ({owner_sql}) AND state != 'running' AND completed_at IS NOT NULL \
           AND completed_at >= ?{cutoff_index} \
         ORDER BY completed_at DESC, delegation_id DESC LIMIT ?{limit_index}"
    );
    let mut statement = connection.prepare(&sql).map_err(|e| storage_error(&e))?;
    let mapped = statement
        .query_map(params_from_iter(values.iter()), |row| {
            Ok(FinishedDelegationRow {
                delegation_id: row.get(0)?,
                state: row.get(1)?,
                dispatched_at: row.get(2)?,
                completed_at: row.get(3)?,
                task: json_object(row.get::<_, Option<String>>(4)?.as_deref()),
                result: json_object(row.get::<_, Option<String>>(5)?.as_deref()),
            })
        })
        .map_err(|e| storage_error(&e))?;
    let mut rows = Vec::new();
    for row in mapped {
        rows.push(row.map_err(|e| storage_error(&e))?);
    }
    Ok(rows)
}

fn json_object(raw: Option<&str>) -> Value {
    raw.and_then(|encoded| serde_json::from_str::<Value>(encoded).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| Value::Object(Map::new()))
}

fn list_inflight_delegations_on(
    connection: &Connection,
) -> HermesResult<Vec<InflightDelegationRow>> {
    let sql = format!(
        "SELECT delegation_id, parent_session_id, task_json \
         FROM async_delegations WHERE state = 'running' \
         ORDER BY dispatched_at DESC LIMIT {DELEGATION_OUTCOME_ROW_LIMIT}"
    );
    let mut statement = connection.prepare(&sql).map_err(|e| storage_error(&e))?;
    let mapped = statement
        .query_map([], |row| {
            Ok(InflightDelegationRow {
                delegation_id: row.get(0)?,
                parent_session_id: row.get(1)?,
                task: json_object(row.get::<_, Option<String>>(2)?.as_deref()),
            })
        })
        .map_err(|e| storage_error(&e))?;
    let mut rows = Vec::new();
    for row in mapped {
        rows.push(row.map_err(|e| storage_error(&e))?);
    }
    Ok(rows)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use hermes_core::{HermesError, SessionId, SessionMetadata, TokenUsage};
    use serde_json::json;
    use tempfile::tempdir;
    use time::OffsetDateTime;

    use super::*;

    fn dispatch(id: &str, dispatched_at: f64, task: Value) -> DelegationDispatch {
        DelegationDispatch {
            delegation_id: id.to_owned(),
            origin_ui_session_id: "ui-session".to_owned(),
            parent_session_id: Some("parent".to_owned()),
            dispatched_at,
            task,
            ..DelegationDispatch::default()
        }
    }

    fn completion(id: &str, completed_at: f64, results: &Value) -> DelegationCompletion {
        DelegationCompletion::new(
            id,
            "completed",
            completed_at,
            json!({"delegation_id": id, "status": "completed"}),
            json!({"results": results}),
        )
    }

    fn row(id: &str, completed_at: f64, task: Value, results: &Value) -> FinishedDelegationRow {
        FinishedDelegationRow {
            delegation_id: id.to_owned(),
            state: "completed".to_owned(),
            dispatched_at: completed_at - 10.0,
            completed_at: Some(completed_at),
            task,
            result: json!({"results": results}),
        }
    }

    #[test]
    fn call_key_strips_only_a_trailing_numeric_split_suffix() {
        assert_eq!(delegation_call_key("deleg-42"), "deleg");
        assert_eq!(delegation_call_key("deleg-42-17"), "deleg-42");
        assert_eq!(delegation_call_key("deleg-abc12"), "deleg-abc12");
        assert_eq!(delegation_call_key("deleg-"), "deleg-");
    }

    #[test]
    fn outcomes_keep_indexes_keys_and_failures_across_a_reload() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        let task = json!({
            "goal": "same goal",
            "goals": ["same goal", "same goal"],
            "is_batch": true,
            "task_indexes": [0, 1],
            "call_task_indexes": [0, 1],
            "task_keys": {"0": "alpha", "1": "beta"},
        });
        {
            let store = StateStore::open(&database).unwrap();
            store
                .record_delegation_dispatch(&dispatch("call-1", 100.0, task))
                .unwrap();
            store
                .record_delegation_completion(&completion(
                    "call-1",
                    200.0,
                    &json!([
                        {"task_index": 0, "key": "alpha", "status": "completed"},
                        {"task_index": 1, "key": "beta", "status": "error", "error": "boom"}
                    ]),
                ))
                .unwrap();
        }

        let reopened = StateStore::open(&database).unwrap();
        let selectors = DelegationSelectors::for_parent("parent").with_origin("ui-session");
        let page = reopened
            .delegation_outcomes_for_session(&selectors, Some(300.0))
            .unwrap();
        assert_eq!(
            page.outcomes,
            vec![
                DelegationOutcome {
                    delegation_id: "call-1".to_owned(),
                    task_index: 0,
                    status: "completed".to_owned(),
                },
                DelegationOutcome {
                    delegation_id: "call-1".to_owned(),
                    task_index: 1,
                    status: "error".to_owned(),
                },
            ]
        );
        assert_eq!(page.failed.len(), 1);
        assert_eq!(page.failed[0].task_index, 1);
        assert_eq!(page.failed[0].error.as_deref(), Some("boom"));

        let rows = reopened
            .list_finished_delegations(&selectors, 10, Some(300.0))
            .unwrap();
        assert_eq!(rows[0].task["task_keys"]["1"], json!("beta"));
        assert_eq!(rows[0].task["call_task_indexes"], json!([0, 1]));
    }

    #[test]
    fn failed_readers_filter_the_whole_window_before_applying_the_limit() {
        let store = StateStore::open_in_memory().unwrap();
        let selectors = DelegationSelectors::for_parent("parent").with_origin("ui-session");
        let inline = json!({"goal": "inline goal", "inline": true});
        let success = json!({"goal": "success"});
        let failed = json!({"goal": "older failure"});
        for (id, dispatched_at, task) in [
            ("call-inline", 100.0, inline),
            ("call-success", 101.0, success),
            ("call-failed", 102.0, failed),
        ] {
            store
                .record_delegation_dispatch(&dispatch(id, dispatched_at, task))
                .unwrap();
        }
        store
            .record_delegation_completion(&completion(
                "call-inline",
                220.0,
                &json!([{"task_index": 0, "status": "error", "error": "inline"}]),
            ))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-success",
                210.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-failed",
                200.0,
                &json!([{"task_index": 0, "status": "error", "error": "older"}]),
            ))
            .unwrap();

        let failures = store
            .failed_delegations_for_session(&selectors, 1, Some(300.0))
            .unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].delegation_id, "call-failed");
        assert_eq!(failures[0].error.as_deref(), Some("older"));

        let page = store
            .delegation_outcomes_for_session_with_limit(&selectors, 1, Some(300.0))
            .unwrap();
        assert_eq!(page.failed.len(), 1);
        assert_eq!(page.failed[0].delegation_id, "call-failed");
    }

    #[test]
    fn terminal_delegation_completion_is_never_overwritten() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .record_delegation_dispatch(&dispatch(
                "call-terminal",
                100.0,
                json!({"goal": "terminal"}),
            ))
            .unwrap();
        let first = DelegationCompletion::new(
            "call-terminal",
            "error",
            200.0,
            json!({"delegation_id": "call-terminal", "status": "error"}),
            json!({"results": [{"task_index": 0, "status": "error", "error": "first"}]}),
        );
        assert!(store.record_delegation_completion(&first).unwrap());
        assert!(
            !store
                .record_delegation_completion(&completion(
                    "call-terminal",
                    210.0,
                    &json!([{"task_index": 0, "status": "completed"}]),
                ))
                .unwrap()
        );

        let rows = store
            .list_finished_delegations(&DelegationSelectors::for_parent("parent"), 10, Some(300.0))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].state, "error");
        assert_eq!(rows[0].result["results"][0]["status"], json!("error"));
    }

    #[test]
    fn normalized_parents_are_bounded() {
        let parents = (0..MAX_SESSION_LINEAGE_IDS + 16)
            .map(|index| format!("parent-{index:03}"))
            .collect::<Vec<_>>();
        let selectors = DelegationSelectors::new().with_lineage(parents);
        assert_eq!(
            selectors.normalized_parents().len(),
            MAX_SESSION_LINEAGE_IDS
        );
    }

    #[test]
    fn outcomes_are_oldest_first_while_failures_are_newest_first() {
        let rows = vec![
            row(
                "call-new",
                300.0,
                json!({"goal": "new", "task_keys": {"0": "new-key"}}),
                &json!([{"task_index": 0, "status": "failed", "error": "new"}]),
            ),
            row(
                "call-old",
                200.0,
                json!({"goal": "old", "task_keys": {"0": "old-key"}}),
                &json!([{"task_index": 0, "status": "failed", "error": "old"}]),
            ),
        ];
        let outcomes = delegation_outcomes_from_rows(&rows);
        assert_eq!(
            outcomes
                .iter()
                .map(|outcome| outcome.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["call-old", "call-new"]
        );
        let failed = failed_delegations_from_rows(&rows, 20);
        assert_eq!(
            failed
                .iter()
                .map(|task| task.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["call-new", "call-old"]
        );
    }

    /// The 12 batch result entries of the delegation page fixture: task 3
    /// fails with `batch boom`, task 5 is unreadable (no task index and no
    /// manifest key) so it settles as `unknown`, and task 7 waits on resume.
    fn delegation_page_batch_results() -> Vec<Value> {
        let mut results = Vec::new();
        for index in 0..12 {
            let entry = if index == 5 {
                // Unreadable: no task index and no manifest key, so task 5 is
                // reported `unknown` instead of borrowing this entry's result.
                json!({"status": "completed", "summary": "orphan".repeat(64)})
            } else {
                let status = if index == 3 { "failed" } else { "completed" };
                let mut entry = json!({
                    "task_index": index,
                    "status": status,
                    "summary": format!("long report {index}").repeat(64),
                });
                if index == 3 {
                    entry["error"] = json!("batch boom");
                }
                if index == 7 {
                    entry["waiting_to_resume"] = json!(true);
                }
                entry
            };
            results.push(entry);
        }
        results
    }

    /// The five finished delegation rows of the page fixture: the 12-task
    /// batch, an inline failure, a waiting-on-resume unit, a single failed
    /// task, and an older two-failure call.
    fn delegation_page_fixture_rows() -> Vec<FinishedDelegationRow> {
        let goals: Vec<Value> = (0..12)
            .map(|index| json!(format!("goal {index}")))
            .collect();
        let task_indexes: Vec<usize> = (0..12).collect();
        vec![
            row(
                "call-batch",
                300.0,
                json!({
                    "goals": goals,
                    "is_batch": true,
                    "task_indexes": task_indexes.clone(),
                    "call_task_indexes": task_indexes,
                }),
                &json!(delegation_page_batch_results()),
            ),
            row(
                "call-inline",
                290.0,
                json!({"goal": "inline goal", "inline": true}),
                &json!([{"task_index": 0, "status": "error", "error": "returned inline"}]),
            ),
            FinishedDelegationRow {
                delegation_id: "call-wait".to_owned(),
                state: "completed".to_owned(),
                dispatched_at: 260.0,
                completed_at: Some(270.0),
                task: json!({"goal": "waits"}),
                result: json!({"waiting_to_resume": true}),
            },
            FinishedDelegationRow {
                delegation_id: "call-single".to_owned(),
                state: "error".to_owned(),
                dispatched_at: 250.0,
                completed_at: Some(260.0),
                task: json!({"goal": "single goal"}),
                result: json!({"status": "failed", "error": "single boom"}),
            },
            row(
                "call-old",
                200.0,
                json!({"goals": ["old one", "old two"]}),
                &json!([
                    {"task_index": 0, "status": "failed", "error": "old one boom"},
                    {"task_index": 1, "status": "error", "error": "old two boom"},
                ]),
            ),
        ]
    }

    /// Failed tasks stay newest first; the unreadable batch entry settles
    /// as an `unknown` failure; inline failures never consume the budget.
    fn assert_delegation_page_failed_roster(page: &DelegationOutcomePage) {
        assert_eq!(
            page.failed
                .iter()
                .map(|task| (task.delegation_id.as_str(), task.task_index))
                .collect::<Vec<_>>(),
            vec![
                ("call-batch", 3),
                ("call-batch", 5),
                ("call-single", 0),
                ("call-old", 0),
                ("call-old", 1),
            ]
        );
        assert_eq!(page.failed[0].error.as_deref(), Some("batch boom"));
        assert_eq!(page.failed[0].goal, "goal 3");
        assert_eq!(page.failed[1].status, "unknown");
        assert_eq!(
            page.failed[1].error.as_deref(),
            Some("its result entry was unreadable (no valid task_index)")
        );
        assert_eq!(page.failed[2].error.as_deref(), Some("single boom"));
        assert_eq!(page.failed[3].goal, "old one");
        assert!(
            page.failed
                .iter()
                .all(|task| task.delegation_id != "call-inline"),
            "an inline failure is returned inline and never rostered again"
        );
    }

    /// Tighter caps only shrink the roster, never the outcomes.
    fn assert_delegation_page_capped_cases(
        rows: &[FinishedDelegationRow],
        full_page: &DelegationOutcomePage,
    ) {
        let capped_cases: [(usize, Vec<(&str, usize)>); 3] = [
            (0, vec![]),
            (1, vec![("call-batch", 3)]),
            (2, vec![("call-batch", 3), ("call-batch", 5)]),
        ];
        for (limit, expected) in capped_cases {
            let capped = delegation_page_from_rows(rows, limit);
            assert_eq!(
                capped
                    .failed
                    .iter()
                    .map(|task| (task.delegation_id.as_str(), task.task_index))
                    .collect::<Vec<_>>(),
                expected,
                "failed cap {limit}"
            );
            assert_eq!(
                capped.outcomes, full_page.outcomes,
                "outcomes stay at cap {limit}"
            );
        }
    }

    /// Outcomes are oldest finished unit first; waiting-on-resume entries
    /// and units are never settled, and the unreadable batch entry settles
    /// as `unknown` at its task index.
    fn assert_delegation_page_outcomes(page: &DelegationOutcomePage) {
        assert_eq!(
            page.outcomes
                .iter()
                .map(|outcome| (
                    outcome.delegation_id.as_str(),
                    outcome.task_index,
                    outcome.status.as_str()
                ))
                .collect::<Vec<_>>(),
            vec![
                ("call-old", 0, "failed"),
                ("call-old", 1, "error"),
                ("call-single", 0, "failed"),
                ("call-inline", 0, "error"),
                ("call-batch", 0, "completed"),
                ("call-batch", 1, "completed"),
                ("call-batch", 2, "completed"),
                ("call-batch", 3, "failed"),
                ("call-batch", 4, "completed"),
                ("call-batch", 5, "unknown"),
                ("call-batch", 6, "completed"),
                ("call-batch", 8, "completed"),
                ("call-batch", 9, "completed"),
                ("call-batch", 10, "completed"),
                ("call-batch", 11, "completed"),
            ]
        );
    }

    /// One large multi-task window: a 12-task batch whose unreadable entry
    /// settles as an `unknown` failure, an inline call whose failure stays
    /// inline, a unit still waiting on resume, a single failed task, and an
    /// older two-failure call. The single-pass page must equal the two-reader
    /// composition exactly, at every cap, with the same ordering.
    #[test]
    fn delegation_page_projects_each_row_once_with_exact_order_and_caps() {
        let rows = delegation_page_fixture_rows();

        // Parity: projecting each row once equals the two separate readers at
        // every cap, and the outcomes never depend on the failed budget.
        for limit in [0, 1, 2, 5, DELEGATION_FAILED_LIMIT] {
            let page = delegation_page_from_rows(&rows, limit);
            assert_eq!(
                page.failed,
                failed_delegations_from_rows(&rows, limit),
                "failed parity at limit {limit}"
            );
            assert_eq!(
                page.outcomes,
                delegation_outcomes_from_rows(&rows),
                "outcomes parity at limit {limit}"
            );
        }

        let page = delegation_page_from_rows(&rows, DELEGATION_FAILED_LIMIT);
        assert_delegation_page_failed_roster(&page);
        assert_delegation_page_capped_cases(&rows, &page);
        assert_delegation_page_outcomes(&page);
    }

    /// The per-task projection borrows the stored result instead of
    /// deep-cloning it: every task's error source is the row's own result
    /// value, stored entries stay borrowed, and only synthetic stand-ins for
    /// tasks that never reported are owned.
    #[test]
    fn delegation_task_projection_borrows_the_stored_result() {
        let row = row(
            "call-borrow",
            200.0,
            json!({
                "goals": ["a", "b", "c"],
                "is_batch": true,
                "task_indexes": [0, 1, 2],
                "task_keys": {"1": "beta"},
            }),
            &json!([
                {"task_index": 0, "status": "completed", "summary": "first"},
                {"key": "beta", "status": "completed", "summary": "second"},
                {"status": "failed", "error": "orphan failure"},
            ]),
        );
        let tasks = delegation_task_refs(&row);
        assert_eq!(tasks.len(), 3);
        for task in &tasks {
            assert!(
                std::ptr::eq(
                    std::ptr::from_ref(task.result),
                    std::ptr::from_ref(&row.result),
                ),
                "the error source must be the stored result, never a copy"
            );
        }
        let Cow::Borrowed(first) = &tasks[0].entry else {
            panic!("a stored entry must stay borrowed");
        };
        assert!(std::ptr::eq(
            std::ptr::from_ref(*first),
            std::ptr::from_ref(&row.result["results"][0]),
        ));
        assert_eq!(tasks[0].task_index, 0);
        assert_eq!(tasks[0].status, "completed");
        let Cow::Borrowed(second) = &tasks[1].entry else {
            panic!("a manifest-key-resolved entry must stay borrowed");
        };
        assert!(std::ptr::eq(
            std::ptr::from_ref(*second),
            std::ptr::from_ref(&row.result["results"][1]),
        ));
        assert_eq!(tasks[1].task_index, 1);
        let Cow::Owned(third) = &tasks[2].entry else {
            panic!("the unreadable entry must be dropped and replaced by a stand-in");
        };
        assert_eq!(third["status"], json!("unknown"));
        assert_eq!(tasks[2].task_index, 2);
        assert_eq!(tasks[2].status, "unknown");
        assert_eq!(
            error_for_task(&tasks[2]).as_deref(),
            Some("its result entry was unreadable (no valid task_index)")
        );

        // Synthetic failure entries are owned stand-ins built from the
        // manifest, and still borrow the unit's stored result.
        let synthetic = FinishedDelegationRow {
            delegation_id: "call-synth".to_owned(),
            state: "error".to_owned(),
            dispatched_at: 100.0,
            completed_at: Some(200.0),
            task: json!({"goals": ["a", "b"], "is_batch": true, "task_indexes": [0, 1]}),
            result: json!({"results": []}),
        };
        let synthetic_tasks = delegation_task_refs(&synthetic);
        assert_eq!(synthetic_tasks.len(), 2);
        assert!(
            synthetic_tasks
                .iter()
                .all(|task| matches!(task.entry, Cow::Owned(_))),
            "synthetic entries are owned stand-ins"
        );
        assert_eq!(synthetic_tasks[0].task_index, 0);
        assert_eq!(synthetic_tasks[0].status, "error");
        assert_eq!(synthetic_tasks[1].task_index, 1);
        for task in &synthetic_tasks {
            assert!(std::ptr::eq(
                std::ptr::from_ref(task.result),
                std::ptr::from_ref(&synthetic.result),
            ));
        }
    }

    #[test]
    fn a_truncated_call_is_left_out_while_an_ongoing_one_keeps_finished_tasks() {
        let rows = vec![
            row(
                "split-1",
                600.0,
                json!({"goals": ["a", "b"], "task_indexes": [1], "call_task_indexes": [0, 1]}),
                &json!([{"task_index": 1, "status": "completed"}]),
            ),
            row(
                "early",
                500.0,
                json!({"goals": ["a"], "call_task_indexes": [0]}),
                &json!([{"task_index": 0, "status": "completed"}]),
            ),
            row(
                "mid",
                650.0,
                json!({"goals": ["a"], "call_task_indexes": [0]}),
                &json!([{"task_index": 0, "status": "completed"}]),
            ),
        ];
        // No running units: `split-1` misses task 0 nowhere running, so the
        // whole call is cut; the whole single-task calls stay.
        let uncut = uncut_finished_calls(rows, &BTreeMap::new());
        assert_eq!(
            uncut
                .iter()
                .map(|row| row.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["early", "mid"]
        );
    }

    #[test]
    fn a_call_whose_missing_tasks_are_running_keeps_its_finished_tasks() {
        let rows = vec![row(
            "split-1",
            600.0,
            json!({"goals": ["a", "b"], "task_indexes": [1], "call_task_indexes": [0, 1]}),
            &json!([{"task_index": 1, "status": "completed"}]),
        )];
        let inflight = vec![InflightDelegationRow {
            delegation_id: "split-2".to_owned(),
            parent_session_id: Some("parent".to_owned()),
            task: json!({"goals": ["a", "b"], "task_indexes": [0], "call_task_indexes": [0, 1]}),
        }];
        let running = running_task_indexes(&inflight);
        assert_eq!(
            running.get("split").map(std::collections::BTreeSet::len),
            Some(1)
        );
        let uncut = uncut_finished_calls(rows, &running);
        assert_eq!(
            uncut
                .iter()
                .map(|row| row.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["split-1"]
        );
    }

    #[test]
    fn list_inflight_delegations_reports_running_manifests() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .record_delegation_dispatch(&dispatch(
                "call-1",
                100.0,
                json!({"goals": ["a", "b"], "task_indexes": [0], "task_keys": {"0": "alpha"}}),
            ))
            .unwrap();
        store
            .record_delegation_dispatch(&dispatch("call-2", 110.0, json!({"goal": "single"})))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-2",
                120.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();
        let inflight = store.list_inflight_delegations().unwrap();
        assert_eq!(
            inflight
                .iter()
                .map(|row| row.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["call-1"]
        );
        assert_eq!(inflight[0].task["task_keys"]["0"], json!("alpha"));
        let running = running_task_indexes(&inflight);
        assert_eq!(
            running.get("call").map(std::collections::BTreeSet::len),
            Some(1)
        );
    }

    #[test]
    fn a_batch_entry_without_an_index_or_key_becomes_an_unknown_task() {
        let task = json!({
            "goals": ["a", "b"],
            "is_batch": true,
            "task_indexes": [0, 1],
            "call_task_indexes": [0, 1],
            "task_keys": {"0": "alpha", "1": "beta"},
        });
        let finished = FinishedDelegationRow {
            delegation_id: "call-1".to_owned(),
            state: "completed".to_owned(),
            dispatched_at: 100.0,
            completed_at: Some(200.0),
            task,
            result: json!({"results": [
                {"task_index": 0, "status": "completed"},
                {"status": "completed", "summary": "no index"}
            ]}),
        };
        let tasks = finished_delegation_tasks(&finished);
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].task_index, 0);
        assert_eq!(tasks[0].status, "completed");
        assert_eq!(tasks[1].task_index, 1);
        assert_eq!(tasks[1].status, "unknown");
        assert_eq!(
            tasks[1].entry["error"],
            json!("its result entry was unreadable (no valid task_index)")
        );
    }

    #[test]
    fn inline_units_never_report_failed_tasks_twice() {
        let rows = vec![row(
            "call-inline",
            200.0,
            json!({"goal": "inline goal", "inline": true}),
            &json!([{"task_index": 0, "status": "error", "error": "returned inline"}]),
        )];
        assert_eq!(failed_delegations_from_rows(&rows, 20), Vec::new());
        let outcomes = delegation_outcomes_from_rows(&rows);
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].status, "error");
    }

    #[test]
    fn a_waiting_on_resume_entry_is_not_settled() {
        let finished = FinishedDelegationRow {
            delegation_id: "call-1".to_owned(),
            state: "completed".to_owned(),
            dispatched_at: 100.0,
            completed_at: Some(200.0),
            task: json!({"goal": "resumes later"}),
            result: json!({
                "results": [
                    {"task_index": 0, "status": "completed", "auto_resume": {"eta": 5}},
                    {"task_index": 1, "status": "completed", "waiting_to_resume": true},
                    {"task_index": 2, "status": "completed"}
                ]
            }),
        };
        let tasks = finished_delegation_tasks(&finished);
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].task_index, 2);

        let waiting = FinishedDelegationRow {
            delegation_id: "call-2".to_owned(),
            state: "completed".to_owned(),
            dispatched_at: 100.0,
            completed_at: Some(200.0),
            task: json!({"goal": "whole unit waits"}),
            result: json!({"unstarted_auto": true}),
        };
        assert_eq!(finished_delegation_tasks(&waiting).len(), 0);
    }

    #[test]
    fn a_result_key_recovers_the_task_index_of_identical_goals() {
        let finished = FinishedDelegationRow {
            delegation_id: "call-1".to_owned(),
            state: "completed".to_owned(),
            dispatched_at: 100.0,
            completed_at: Some(200.0),
            task: json!({
                "goals": ["same", "same", "same"],
                "task_keys": {"0": "first", "1": "second", "2": "third"}
            }),
            result: json!({"results": [{"key": "third", "status": "completed"}]}),
        };
        let tasks = finished_delegation_tasks(&finished);
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].task_index, 2);
    }

    #[test]
    fn a_partial_child_merge_replaces_the_same_task_index() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .record_delegation_dispatch(&dispatch(
                "call-1",
                100.0,
                json!({"goals": ["a", "b"], "task_indexes": [0, 1]}),
            ))
            .unwrap();
        store
            .record_delegation_unit_child(
                "call-1",
                &json!({"task_index": 0, "status": "completed", "key": "a"}),
            )
            .unwrap();
        store
            .record_delegation_unit_child(
                "call-1",
                &json!({"task_index": 1, "status": "failed", "key": "b"}),
            )
            .unwrap();
        let rows = store
            .list_finished_delegations(&DelegationSelectors::for_parent("parent"), 10, Some(120.0))
            .unwrap();
        assert_eq!(rows, Vec::new());
        let selectors = DelegationSelectors::for_parent("parent");
        store
            .record_delegation_completion(&completion(
                "call-1",
                200.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();
        let page = store
            .delegation_outcomes_for_session(&selectors, Some(300.0))
            .unwrap();
        assert_eq!(page.outcomes[0].task_index, 0);
    }

    #[test]
    fn selectors_union_deduplicate_and_sort_parent_ids() {
        let selectors = DelegationSelectors::for_parent("now")
            .with_lineage(["now", "old-2", "", "old-1", "old-2"])
            .with_origin("ui");
        assert_eq!(
            selectors.normalized_parents(),
            vec!["now".to_owned(), "old-1".to_owned(), "old-2".to_owned()]
        );
        let empty = DelegationSelectors::new().with_lineage(["", "  "]);
        assert_eq!(empty.normalized_parents(), Vec::<String>::new());
    }

    #[test]
    fn list_without_selectors_returns_no_rows_without_reading() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .record_delegation_dispatch(&dispatch("call-1", 100.0, json!({"goal": "g"})))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-1",
                200.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();
        assert_eq!(
            store
                .list_finished_delegations(&DelegationSelectors::new(), 10, Some(300.0))
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            store
                .list_finished_delegations(&DelegationSelectors::new(), 0, Some(300.0))
                .unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn finished_rows_honor_the_failure_window_and_newest_first_order() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .record_delegation_dispatch(&dispatch("call-old", 10.0, json!({"goal": "old"})))
            .unwrap();
        store
            .record_delegation_dispatch(&dispatch("call-new", 20.0, json!({"goal": "new"})))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-old",
                30.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();
        store
            .record_delegation_completion(&completion(
                "call-new",
                40.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();

        let selectors = DelegationSelectors::for_parent("parent");
        let rows = store
            .list_finished_delegations(&selectors, 10, Some(100.0))
            .unwrap();
        assert_eq!(
            rows.iter()
                .map(|row| row.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["call-new", "call-old"]
        );
        // The oldest completion sits at the edge of the 24-hour failure
        // window: past it, only the newer row remains.
        assert_eq!(
            store
                .list_finished_delegations(
                    &selectors,
                    10,
                    Some(30.5 + DELEGATION_FAILURE_WINDOW_SECONDS)
                )
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn lineage_selectors_claim_rows_stamped_with_an_older_session_id() {
        let store = StateStore::open_in_memory().unwrap();
        let rotated = DelegationDispatch {
            delegation_id: "call-pre-rotation".to_owned(),
            parent_session_id: Some("conversation-old".to_owned()),
            dispatched_at: 100.0,
            task: json!({"goal": "before the rotation"}),
            ..DelegationDispatch::default()
        };
        store.record_delegation_dispatch(&rotated).unwrap();
        store
            .record_delegation_completion(&completion(
                "call-pre-rotation",
                200.0,
                &json!([{"task_index": 0, "status": "completed"}]),
            ))
            .unwrap();

        // Only the conversation's newest id selects: nothing matches yet.
        let selectors = DelegationSelectors::for_parent("conversation-new");
        assert_eq!(
            store
                .list_finished_delegations(&selectors, 10, Some(300.0))
                .unwrap()
                .len(),
            0
        );
        // The compression lineage of the newest id claims the older stamp.
        let selectors = selectors.with_lineage(["conversation-old"]);
        let rows = store
            .list_finished_delegations(&selectors, 10, Some(300.0))
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].delegation_id, "call-pre-rotation");
    }

    #[test]
    fn a_compression_lineage_walk_collects_continued_ancestors() {
        let store = StateStore::open_in_memory().unwrap();
        let session = |id: &str, parent: Option<&str>| SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("session {id}"),
            platform: "fixture".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        store.create_session(&session("grandparent", None)).unwrap();
        store
            .stop_session(&SessionId("grandparent".to_owned()), "compression")
            .unwrap();
        store
            .create_session(&session("parent", Some("grandparent")))
            .unwrap();
        store
            .stop_session(&SessionId("parent".to_owned()), "compression")
            .unwrap();
        store
            .create_session(&session("child", Some("parent")))
            .unwrap();

        assert_eq!(
            store.session_compression_lineage("child").unwrap(),
            vec![
                "child".to_owned(),
                "parent".to_owned(),
                "grandparent".to_owned()
            ]
        );
        assert_eq!(
            store.session_compression_lineage("grandparent").unwrap(),
            vec!["grandparent".to_owned()]
        );
        assert_eq!(
            store.session_compression_lineage("missing").unwrap(),
            vec!["missing".to_owned()]
        );

        // A deep compression chain reads each ancestor once and stays ordered
        // root-to-tip when collected without loading session prompts.
        for depth in 0..12 {
            let id = format!("deep-{depth:02}");
            let parent = (depth > 0).then(|| format!("deep-{:02}", depth - 1));
            store
                .create_session(&session(&id, parent.as_deref()))
                .unwrap();
            if depth < 11 {
                store
                    .stop_session(&SessionId(id.clone()), "compression")
                    .unwrap();
            }
        }
        let deep = store.session_compression_lineage("deep-11").unwrap();
        assert_eq!(deep.len(), 12);
        assert_eq!(deep.first().map(String::as_str), Some("deep-11"));
        assert_eq!(deep.last().map(String::as_str), Some("deep-00"));
        assert_eq!(
            deep.iter().collect::<std::collections::BTreeSet<_>>().len(),
            deep.len(),
            "every ancestor appears once"
        );
    }

    #[test]
    fn a_compression_lineage_walk_rejects_non_compression_parents() {
        let store = StateStore::open_in_memory().unwrap();
        let session = |id: &str, parent: Option<&str>| SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("session {id}"),
            platform: "fixture".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: String::new(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        };
        for (parent, reason) in [
            ("plain-parent", None),
            ("reset-parent", Some("session_reset")),
            ("branch-parent", Some("branched")),
            ("delegate-parent", Some("delegated")),
        ] {
            store.create_session(&session(parent, None)).unwrap();
            if let Some(reason) = reason {
                store
                    .stop_session(&SessionId(parent.to_owned()), reason)
                    .unwrap();
            }
            let child = format!("child-of-{parent}");
            store
                .create_session(&session(&child, Some(parent)))
                .unwrap();
            assert_eq!(
                store.session_compression_lineage(&child).unwrap(),
                vec![child.clone()],
                "{reason:?} parent must not join a compression lineage"
            );
        }
    }

    /// One session row of a continuation fixture.
    fn continued_session(id: &str, parent: Option<&str>) -> SessionMetadata {
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("session {id}"),
            platform: "fixture".to_owned(),
            provider: "fixture".to_owned(),
            model: "fixture".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: OffsetDateTime::UNIX_EPOCH,
            updated_at: OffsetDateTime::UNIX_EPOCH,
            turn_started_at: None,
        }
    }

    #[test]
    fn a_continuation_tip_walk_takes_the_newest_child_to_the_terminal() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .create_session(&continued_session("root", None))
            .unwrap();
        store
            .create_session(&continued_session("first", Some("root")))
            .unwrap();
        store
            .create_session(&continued_session("second", Some("root")))
            .unwrap();
        store
            .create_session(&continued_session("leaf", Some("second")))
            .unwrap();

        // The newest child of a branch wins, and the walk ends at that
        // branch's terminal session.
        assert_eq!(
            store.session_continuation_tip("root").unwrap(),
            Some("leaf".to_owned())
        );
        assert_eq!(
            store.session_continuation_tip("second").unwrap(),
            Some("leaf".to_owned())
        );
        // A session without a child continuation answers none.
        assert_eq!(store.session_continuation_tip("leaf").unwrap(), None);
        assert_eq!(store.session_continuation_tip("first").unwrap(), None);
        assert_eq!(store.session_continuation_tip("missing").unwrap(), None);
    }

    #[test]
    fn a_continuation_tip_cycle_and_overlong_chain_fail_closed() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .create_session(&continued_session("loop-a", Some("loop-b")))
            .unwrap();
        store
            .create_session(&continued_session("loop-b", Some("loop-a")))
            .unwrap();
        for id in ["loop-a", "loop-b"] {
            let error = store.session_continuation_tip(id).unwrap_err();
            assert!(
                matches!(&error, HermesError::Storage(message) if message.contains("cycle")),
                "{id}: {error}"
            );
        }

        // A chain longer than the stored lineage bound never claims a tip.
        let deep = MAX_SESSION_LINEAGE_IDS + 1;
        store
            .create_session(&continued_session("chain-0", None))
            .unwrap();
        for index in 1..deep {
            store
                .create_session(&continued_session(
                    &format!("chain-{index}"),
                    Some(&format!("chain-{}", index - 1)),
                ))
                .unwrap();
        }
        let error = store.session_continuation_tip("chain-0").unwrap_err();
        assert!(
            matches!(&error, HermesError::Storage(message) if message.contains("lineage limit")),
            "{error}"
        );
    }

    #[test]
    fn failed_tasks_expand_only_the_newest_row_window() {
        let rows = [
            row(
                "call-new",
                300.0,
                json!({"goal": "new"}),
                &json!([
                    {"task_index": 0, "status": "failed", "error": "new one"},
                    {"task_index": 1, "status": "failed", "error": "new two"}
                ]),
            ),
            row(
                "call-old",
                200.0,
                json!({"goal": "old"}),
                &json!([{"task_index": 0, "status": "failed", "error": "old one"}]),
            ),
        ];
        // The failed window is a row window first: only the newest row's
        // failed tasks are expanded under a one-row cap.
        let failed = failed_delegations_from_rows(&rows[..1], 20);
        assert_eq!(failed.len(), 2);
        assert_eq!(failed[0].error.as_deref(), Some("new one"));
        assert_eq!(failed[1].error.as_deref(), Some("new two"));
    }
}
