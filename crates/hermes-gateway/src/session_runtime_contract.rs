//! Session runtime contracts ported from the gateway and dashboard.
//!
//! The pieces here are deliberately transport-free: a wait notice survives a
//! viewer attaching mid-wait, a Stop button in one thread never ends the turn
//! that answered another, a provider pick that lands while a session build is
//! in flight waits for the real agent, and dashboard search keys every row by
//! the terminal session and the compression root that actually reaches it.

use std::collections::BTreeMap;

use hermes_storage::store::SessionLineageIndex;
use serde_json::{Value, json};

/// Event types after which a running turn's wait line no longer holds.
///
/// A wait's own status event precedes its wait frame, so only the frames here
/// end the displayed line, matching the desktop event reducer.
pub const WAIT_ENDING_EVENT_TYPES: &[&str] = &[
    "message.start",
    "message.delta",
    "message.interim",
    "message.complete",
    "reasoning.delta",
    "reasoning.available",
    "reasoning.started",
    "tool.generating",
    "tool.start",
    "tool.complete",
    "turn.finishing",
    "error",
];

/// Maximum UTF-8 bytes a wait notice retains.
///
/// A streamed thinking delta can arrive unbounded; the line a late viewer
/// attaches with is a status hint, so it is truncated on a character
/// boundary instead of growing with the stream.
pub const MAX_WAIT_NOTICE_BYTES: usize = 512;

/// Maximum entries a comma-separated query value may yield.
pub const MAX_CSV_ITEMS: usize = 128;

/// Maximum UTF-8 bytes of one comma-separated query entry.
pub const MAX_CSV_ITEM_BYTES: usize = 256;

/// Maximum session keys tracked by one [`RoutingFenceState`].
pub const MAX_ROUTING_FENCE_ENTRIES: usize = 4_096;

/// Maximum UTF-8 bytes of one fenced routing entry.
pub const MAX_ROUTING_ENTRY_JSON_BYTES: usize = 64 * 1024;

/// Truncate a string to at most `max_bytes` UTF-8 bytes on a char boundary.
fn truncate_on_char_boundary(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Newest live status line of one running execution generation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WaitNoticeProgress {
    generation: u64,
    notice: String,
}

impl WaitNoticeProgress {
    /// Create an empty progress tracker.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            generation: 0,
            notice: String::new(),
        }
    }

    /// Apply one streamed event to the tracker.
    ///
    /// `thinking.delta` replaces the line, truncated to
    /// [`MAX_WAIT_NOTICE_BYTES`] on a character boundary; a wait-ending event
    /// or a lifecycle `status.update` clears it. An event from a newer
    /// generation first discards the previous generation's line.
    pub fn apply(
        &mut self,
        generation: u64,
        event_type: &str,
        text: Option<&str>,
        status_kind: Option<&str>,
    ) {
        if self.generation != generation {
            self.generation = generation;
            self.notice.clear();
        }
        if event_type == "thinking.delta" {
            self.notice.clear();
            self.notice.push_str(truncate_on_char_boundary(
                text.unwrap_or(""),
                MAX_WAIT_NOTICE_BYTES,
            ));
        } else if WAIT_ENDING_EVENT_TYPES.contains(&event_type)
            || (event_type == "status.update" && status_kind == Some("lifecycle"))
        {
            self.notice.clear();
        }
    }

    /// The status line `generation` shows now, or `None` when it has none.
    #[must_use]
    pub fn wait_for(&self, generation: u64) -> Option<&str> {
        (self.generation == generation && !self.notice.is_empty()).then_some(self.notice.as_str())
    }
}

/// Canonical session snapshot fields a viewer attaches with.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CanonicalSnapshotInfo {
    /// Whether a turn is running.
    pub running: bool,
    /// Epoch seconds when the running turn started.
    pub turn_started_at: Option<f64>,
    /// Live status line the running turn shows now.
    pub wait_notice: Option<String>,
}

/// Build the canonical snapshot fields from one tracker observation.
#[must_use]
pub fn canonical_snapshot_info(
    running: bool,
    turn_started_at: Option<f64>,
    progress: &WaitNoticeProgress,
    generation: u64,
) -> CanonicalSnapshotInfo {
    let wait_notice = if running {
        progress.wait_for(generation).map(str::to_owned)
    } else {
        None
    };
    CanonicalSnapshotInfo {
        running,
        turn_started_at,
        wait_notice,
    }
}

/// One running chat turn a Stop button may address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunningChatTurn {
    /// Session key the run is registered under.
    pub session_key: String,
    /// Thread the running event came from, when the transport reports one.
    pub thread_id: Option<String>,
    /// Message id the running event came from, when known.
    pub message_id: Option<String>,
    /// Raw transport thread timestamp, when known.
    pub raw_thread_ts: Option<String>,
}

/// Restrict a Stop button in one thread to the turns that answered that thread.
///
/// A typed `/stop` carries no `stop_only_thread` and still ends the whole chat.
/// A one-session DM keys without the thread, so a late button click must not
/// end a turn that arrived after it.
#[must_use]
pub fn runs_a_stop_may_end(
    stop_only_thread: Option<&str>,
    runs: Vec<RunningChatTurn>,
) -> Vec<RunningChatTurn> {
    let Some(thread) = stop_only_thread
        .map(str::trim)
        .filter(|thread| !thread.is_empty())
    else {
        return runs;
    };
    runs.into_iter()
        .filter(|run| {
            run.thread_id.as_deref() == Some(thread)
                || run.message_id.as_deref() == Some(thread)
                || run.raw_thread_ts.as_deref() == Some(thread)
        })
        .collect()
}

/// Observable state of a session's agent build.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentBuildState {
    /// Whether a constructed agent already exists.
    pub agent_present: bool,
    /// Whether a build task has started.
    pub build_started: bool,
    /// The build's reported error, when it failed.
    pub agent_error: Option<String>,
    /// Whether the build has not signalled readiness yet.
    pub ready_pending: bool,
}

/// Whether `config.set` must await and start the session's agent build.
///
/// A pick that names a provider can land while the scheduled build is in
/// flight. Applying it with no agent would only write `model_override`, which
/// the captured build arguments never see. Waiting for an in-flight build
/// switches the real agent; a build that has not started keeps the
/// override-only path its first build reads.
#[must_use]
pub fn should_start_agent_build(
    state: &AgentBuildState,
    explicit_provider: &str,
    failed_agent_init: bool,
) -> bool {
    if state.agent_present || failed_agent_init {
        return false;
    }
    let build_in_flight = state.build_started && state.agent_error.is_none() && state.ready_pending;
    explicit_provider.trim().is_empty() || build_in_flight
}

/// One cron job known by profile and id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronJobIdentity {
    /// Profile holding the job.
    pub profile: String,
    /// Job id inside that profile's store.
    pub id: String,
}

/// Why an exact-profile cron lookup failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CronLookupError {
    /// The caller asked for an exact lookup without naming a profile.
    MissingProfile,
    /// The named profile's own store does not hold the job.
    NotFound,
}

/// Resolve a cron job inside exactly the named profile's store.
///
/// Two profiles can hold the same id (a copied profile), so a repeated delete
/// must find the job gone in its own store rather than another profile's copy.
pub fn exact_cron_job_profile(
    job_id: &str,
    profile: Option<&str>,
    jobs: &[CronJobIdentity],
) -> Result<String, CronLookupError> {
    let profile = profile
        .map(str::trim)
        .filter(|profile| !profile.is_empty())
        .ok_or(CronLookupError::MissingProfile)?;
    if jobs
        .iter()
        .any(|job| job.profile == profile && job.id == job_id)
    {
        Ok(profile.to_owned())
    } else {
        Err(CronLookupError::NotFound)
    }
}

/// Key one cron list row, optionally per holding profile.
#[must_use]
pub fn cron_job_list_key(profile: Option<&str>, id: &str, include_errors: bool) -> String {
    if include_errors {
        format!("{}\u{1f}{id}", profile.unwrap_or(""))
    } else {
        id.to_owned()
    }
}

/// Split a comma-separated query value into non-empty trimmed entries.
///
/// At most [`MAX_CSV_ITEMS`] entries are kept and an entry longer than
/// [`MAX_CSV_ITEM_BYTES`] is dropped, so one hostile query value can never
/// drive an unbounded or oversized filter list.
#[must_use]
pub fn query_csv_list(raw: Option<&str>) -> Vec<String> {
    raw.map_or_else(Vec::new, |value| {
        value
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty() && entry.len() <= MAX_CSV_ITEM_BYTES)
            .map(str::to_owned)
            .take(MAX_CSV_ITEMS)
            .collect()
    })
}

/// Count a full messaging slice once; a short slice is already the total.
#[must_use]
pub fn messaging_slice_total(returned: usize, cap: usize, count: impl FnOnce() -> usize) -> usize {
    if returned < cap { returned } else { count() }
}

/// One dashboard session-search row projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSearchRow {
    /// Terminal session a viewer opens.
    pub session_id: String,
    /// Compression root clients key the row by.
    pub lineage_root: String,
}

/// Project raw search session ids onto their display rows.
///
/// First hit wins per terminal session. A segment that reaches a different tip
/// stays listed under its own root, so rotated chats keep every match while a
/// shared lineage never repeats.
#[must_use]
pub fn dashboard_search_rows(
    index: &SessionLineageIndex,
    raw_session_ids: &[String],
    safe_limit: usize,
) -> Vec<SessionSearchRow> {
    let mut rows: Vec<SessionSearchRow> = Vec::new();
    for raw in raw_session_ids {
        if rows.len() >= safe_limit {
            break;
        }
        let identity = index.search_identity(raw);
        if rows.iter().any(|row| row.session_id == identity.session_id) {
            continue;
        }
        rows.push(SessionSearchRow {
            session_id: identity.session_id,
            lineage_root: identity.lineage_root,
        });
    }
    rows
}

/// Answer the Models picker's removed-provider question instead of a list.
#[must_use]
pub fn removed_provider_payload(provider_removed: bool) -> Value {
    json!({"providers": [], "provider_removed": provider_removed})
}

/// Why a managed worker's hydrated request could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerRequestError {
    /// `request_json` was not valid JSON.
    InvalidJson,
    /// `request_json` decoded to something other than an object.
    NotAnObject,
}

impl WorkerRequestError {
    /// Stable failure text the worker's bootstrap reports.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::InvalidJson | Self::NotAnObject => "invalid_managed_worker_bootstrap",
        }
    }
}

/// Decode the `request_json` every worker-side frame reader consults.
///
/// A missing or empty value becomes `{}`. Invalid JSON, a non-string value,
/// and JSON that is not an object are the same controlled bootstrap failure,
/// never a raw decode or attribute error in the worker.
pub fn hydrate_worker_request(raw: Option<&str>) -> Result<Value, WorkerRequestError> {
    let raw = raw.unwrap_or("");
    let decoded = if raw.is_empty() {
        json!({})
    } else {
        serde_json::from_str(raw).map_err(|_| WorkerRequestError::InvalidJson)?
    };
    if decoded.is_object() {
        Ok(decoded)
    } else {
        Err(WorkerRequestError::NotAnObject)
    }
}

/// Routing-index revisions and the fences a full save has not yet covered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoutingFenceState {
    key_revisions: BTreeMap<String, u64>,
    key_persistence_fences: BTreeMap<String, (u64, String)>,
    fences_pruned_generation: u64,
}

impl RoutingFenceState {
    /// Create an empty routing-fence state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            key_revisions: BTreeMap::new(),
            key_persistence_fences: BTreeMap::new(),
            fences_pruned_generation: 0,
        }
    }

    /// Fence `session_key` at a new revision, dropping fences a full save covered.
    ///
    /// Revisions only grow, so nothing new is covered until another full save
    /// lands. The fence map is walked once per save, not once per route, which
    /// keeps a boot that publishes every session under one lock linear.
    ///
    /// Both maps are bounded at [`MAX_ROUTING_FENCE_ENTRIES`]: when a new key
    /// arrives on a full state, the oldest tracked key is evicted, so a
    /// long-lived process cannot grow either map without bound. An
    /// `entry_json` longer than [`MAX_ROUTING_ENTRY_JSON_BYTES`] is refused:
    /// such an entry can never be persisted verbatim, so the route is left
    /// unfenced and the caller's next full save covers it.
    pub fn fence_route(
        &mut self,
        session_key: &str,
        entry_json: &str,
        persisted_generation: u64,
    ) -> u64 {
        if entry_json.len() > MAX_ROUTING_ENTRY_JSON_BYTES {
            return self.key_revisions.get(session_key).copied().unwrap_or(0);
        }
        if !self.key_revisions.contains_key(session_key)
            && self.key_revisions.len() >= MAX_ROUTING_FENCE_ENTRIES
            && let Some(oldest) = self.key_revisions.keys().next().cloned()
        {
            self.key_revisions.remove(&oldest);
            self.key_persistence_fences.remove(&oldest);
        }
        let revision = self
            .key_revisions
            .entry(session_key.to_owned())
            .or_insert(0);
        *revision = revision.saturating_add(1);
        let revision = *revision;
        if persisted_generation > self.fences_pruned_generation {
            let covered = persisted_generation;
            self.key_persistence_fences
                .retain(|_key, (fenced_revision, _entry)| *fenced_revision > covered);
            self.fences_pruned_generation = covered;
        }
        self.key_persistence_fences
            .insert(session_key.to_owned(), (revision, entry_json.to_owned()));
        revision
    }

    /// Current fence for `session_key`, when the route is still pending a save.
    #[must_use]
    pub fn fence(&self, session_key: &str) -> Option<&(u64, String)> {
        self.key_persistence_fences.get(session_key)
    }

    /// Full-save generation the fences were last pruned against.
    #[must_use]
    pub const fn pruned_generation(&self) -> u64 {
        self.fences_pruned_generation
    }

    /// Whether any route is still fenced.
    #[must_use]
    pub fn has_fences(&self) -> bool {
        !self.key_persistence_fences.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_storage::store::SessionLineageFacts;

    fn lineage_facts(
        id: &str,
        parent: Option<&str>,
        created_source: &str,
        end_reason: Option<&str>,
    ) -> SessionLineageFacts {
        SessionLineageFacts {
            id: id.to_owned(),
            parent_session_id: parent.map(str::to_owned),
            source: "cli".to_owned(),
            created_source: created_source.to_owned(),
            end_reason: end_reason.map(str::to_owned),
            model_config_markers: std::collections::BTreeMap::new(),
        }
    }

    #[test]
    fn wait_notice_survives_a_late_viewer_and_clears_on_output() {
        let mut progress = WaitNoticeProgress::new();
        progress.apply(7, "thinking.delta", Some("waiting for network"), None);
        let snapshot = canonical_snapshot_info(true, Some(10.0), &progress, 7);
        assert_eq!(snapshot.wait_notice.as_deref(), Some("waiting for network"));
        assert_eq!(progress.wait_for(6), None);

        progress.apply(7, "status.update", Some("tool"), Some("lifecycle"));
        assert_eq!(progress.wait_for(7), None);
        assert_eq!(
            canonical_snapshot_info(false, None, &progress, 7).wait_notice,
            None
        );

        progress.apply(8, "thinking.delta", Some("new generation"), None);
        assert_eq!(progress.wait_for(7), None);
        assert_eq!(progress.wait_for(8), Some("new generation"));
        progress.apply(8, "message.delta", Some("answer"), None);
        assert_eq!(progress.wait_for(8), None);
    }

    #[test]
    fn stop_button_scope_only_keeps_turns_that_answered_its_thread() {
        let runs = vec![
            RunningChatTurn {
                session_key: "a".to_owned(),
                thread_id: Some("thread-1".to_owned()),
                message_id: None,
                raw_thread_ts: None,
            },
            RunningChatTurn {
                session_key: "b".to_owned(),
                thread_id: None,
                message_id: Some("message-2".to_owned()),
                raw_thread_ts: None,
            },
            RunningChatTurn {
                session_key: "c".to_owned(),
                thread_id: None,
                message_id: None,
                raw_thread_ts: Some("thread-3".to_owned()),
            },
        ];
        let kept = runs_a_stop_may_end(Some("thread-3"), runs.clone());
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].session_key, "c");
        assert_eq!(runs_a_stop_may_end(Some("thread-1"), runs.clone()).len(), 1);
        assert_eq!(
            runs_a_stop_may_end(Some("message-2"), runs.clone()).len(),
            1
        );
        assert_eq!(runs_a_stop_may_end(None, runs.clone()).len(), 3);
        assert_eq!(runs_a_stop_may_end(Some(" "), runs).len(), 3);
        assert_eq!(runs_a_stop_may_end(Some("missing"), vec![]), Vec::new());
    }

    #[test]
    fn provider_pick_waits_for_an_in_flight_build_but_not_a_missing_one() {
        let empty = AgentBuildState::default();
        assert!(should_start_agent_build(&empty, "", false));
        assert!(!should_start_agent_build(&empty, "provider", false));

        let in_flight = AgentBuildState {
            build_started: true,
            ready_pending: true,
            ..AgentBuildState::default()
        };
        assert!(should_start_agent_build(&in_flight, "provider", false));

        let failed = AgentBuildState {
            build_started: true,
            ready_pending: true,
            agent_error: Some("boom".to_owned()),
            ..AgentBuildState::default()
        };
        assert!(!should_start_agent_build(&failed, "provider", false));

        let started = AgentBuildState {
            agent_present: true,
            ..AgentBuildState::default()
        };
        assert!(!should_start_agent_build(&started, "", false));
        assert!(!should_start_agent_build(&empty, "", true));
    }

    #[test]
    fn exact_cron_profile_answers_only_its_own_store() {
        let jobs = [
            CronJobIdentity {
                profile: "alpha".to_owned(),
                id: "job-1".to_owned(),
            },
            CronJobIdentity {
                profile: "beta".to_owned(),
                id: "job-1".to_owned(),
            },
        ];
        assert_eq!(
            exact_cron_job_profile("job-1", Some("alpha"), &jobs),
            Ok("alpha".to_owned())
        );
        assert_eq!(
            exact_cron_job_profile("job-1", Some("gamma"), &jobs),
            Err(CronLookupError::NotFound)
        );
        assert_eq!(
            exact_cron_job_profile("job-1", None, &jobs),
            Err(CronLookupError::MissingProfile)
        );
        assert_ne!(
            cron_job_list_key(Some("alpha"), "job-1", true),
            cron_job_list_key(Some("beta"), "job-1", true)
        );
        assert_eq!(
            cron_job_list_key(Some("alpha"), "job-1", false),
            cron_job_list_key(Some("beta"), "job-1", false)
        );
    }

    #[test]
    fn messaging_sources_and_totals_preserve_the_sidebar_contract() {
        assert_eq!(
            query_csv_list(Some(" telegram, slack ,, web ")),
            vec!["telegram".to_owned(), "slack".to_owned(), "web".to_owned()]
        );
        assert_eq!(query_csv_list(None), Vec::<String>::new());
        assert_eq!(messaging_slice_total(3, 100, || 999), 3);
        assert_eq!(messaging_slice_total(100, 100, || 140), 140);
        assert_eq!(
            removed_provider_payload(true),
            json!({"providers": [], "provider_removed": true})
        );
    }

    #[test]
    fn search_rows_keep_multi_match_tips_and_share_one_root() {
        let index = SessionLineageIndex::from_facts([
            lineage_facts("root", None, "cli", Some("compression")),
            lineage_facts("live", Some("root"), "compression", None),
            lineage_facts("other", None, "cli", None),
        ]);
        let rows = dashboard_search_rows(
            &index,
            &["live".to_owned(), "root".to_owned(), "other".to_owned()],
            10,
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].session_id, "live");
        assert_eq!(rows[0].lineage_root, "root");
        assert_eq!(rows[1].session_id, "other");
        assert_eq!(rows[1].lineage_root, "other");
        assert_eq!(
            dashboard_search_rows(&index, &["root".to_owned()], 0),
            Vec::new()
        );
    }

    #[test]
    fn worker_request_hydration_turns_every_corrupt_shape_into_one_refusal() {
        assert_eq!(hydrate_worker_request(None), Ok(json!({})));
        assert_eq!(hydrate_worker_request(Some("")), Ok(json!({})));
        let Ok(value) = hydrate_worker_request(Some(r#"{"turn_v1":{"step":3}}"#)) else {
            panic!("an object request must decode");
        };
        assert_eq!(value["turn_v1"]["step"], json!(3));
        assert_eq!(
            hydrate_worker_request(Some("not json")),
            Err(WorkerRequestError::InvalidJson)
        );
        assert_eq!(
            hydrate_worker_request(Some("[]")),
            Err(WorkerRequestError::NotAnObject)
        );
        assert_eq!(
            hydrate_worker_request(Some("\"text\"")),
            Err(WorkerRequestError::NotAnObject)
        );
        assert_eq!(
            WorkerRequestError::InvalidJson.message(),
            "invalid_managed_worker_bootstrap"
        );
    }

    #[test]
    fn routing_fences_prune_once_per_full_save_generation() {
        let mut state = RoutingFenceState::new();
        assert_eq!(state.fence_route("route-a", r#"{"a":1}"#, 0), 1);
        assert_eq!(state.fence_route("route-b", r#"{"b":1}"#, 0), 1);
        assert!(state.has_fences());

        assert_eq!(state.fence_route("route-a", r#"{"a":2}"#, 1), 2);
        assert!(state.fence("route-b").is_none());
        assert_eq!(state.pruned_generation(), 1);
        let Some((revision, entry)) = state.fence("route-a") else {
            panic!("a newly fenced route must remain pending");
        };
        assert_eq!(*revision, 2);
        assert_eq!(entry.as_str(), r#"{"a":2}"#);

        assert_eq!(state.fence_route("route-c", "{}", 1), 1);
        assert!(
            state.fence("route-a").is_some(),
            "another route at the same saved generation must not re-prune"
        );
    }

    #[test]
    fn wait_notice_csv_and_fence_inputs_are_bounded() {
        // A thinking delta is truncated on a character boundary, never split.
        let mut progress = WaitNoticeProgress::new();
        let multibyte = "é".repeat(MAX_WAIT_NOTICE_BYTES);
        progress.apply(1, "thinking.delta", Some(&multibyte), None);
        assert_eq!(
            progress.wait_for(1).map(str::len),
            Some(MAX_WAIT_NOTICE_BYTES)
        );
        let partial = format!("{}é", "a".repeat(MAX_WAIT_NOTICE_BYTES));
        progress.apply(1, "thinking.delta", Some(&partial), None);
        let notice = progress.wait_for(1).unwrap_or_default();
        assert_eq!(notice.len(), MAX_WAIT_NOTICE_BYTES);
        assert!(notice.is_char_boundary(notice.len()));

        let many = (0..MAX_CSV_ITEMS + 50)
            .map(|index| format!("src-{index}"))
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(query_csv_list(Some(&many)).len(), MAX_CSV_ITEMS);
        let oversized = format!("{}, {}", "telegram", "z".repeat(MAX_CSV_ITEM_BYTES + 1));
        assert_eq!(
            query_csv_list(Some(&oversized)),
            vec!["telegram".to_owned()],
            "an entry over the byte bound is dropped"
        );
    }

    #[test]
    fn routing_fence_maps_and_entries_are_bounded() {
        let mut state = RoutingFenceState::new();
        let oversized = "x".repeat(MAX_ROUTING_ENTRY_JSON_BYTES + 1);
        assert_eq!(
            state.fence_route("route-a", &oversized, 0),
            0,
            "an entry over the byte cap is refused without fencing"
        );
        assert!(!state.has_fences());

        for index in 0..MAX_ROUTING_FENCE_ENTRIES {
            state.fence_route(&format!("route-{index:05}"), "{}", 0);
        }
        assert_eq!(state.fence_route("route-new", "{}", 0), 1);
        assert!(
            state.fence("route-00000").is_none() && state.fence("route-new").is_some(),
            "a full state must evict its oldest key before tracking a new one"
        );
        assert_eq!(
            state.fence_route("route-00000", "{}", 0),
            1,
            "an evicted key restarts at revision 1"
        );
    }
}
