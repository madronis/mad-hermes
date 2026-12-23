//! Per-profile session change attribution and monotonic sequencing.
//!
//! The gateway broadcasts compact session deltas after projection writes.
//! Fingerprints capture the tree-relevant shape of each row. Tree workers and
//! delegated child sessions are excluded from project-tree notices so a
//! transient child never forces a full reload, while user-facing branches and
//! top-level task sessions remain visible. Sequence counters are kept per
//! profile and are recovered if a lock was poisoned.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Mutex, PoisonError};

/// Recent-row window used when fingerprints are read from a large store.
pub const MAX_TRACKED_ROWS: usize = 10_000;

/// Largest combined update and deletion delta sent without a full refresh.
pub const MAX_DELTA_SESSION_IDS: usize = 64;

/// Maximum number of distinct profiles retained by [`ChangeNoticeLog`].
pub const MAX_TRACKED_PROFILES: usize = 256;

/// Maximum normalized profile-key length in bytes.
pub const MAX_PROFILE_NAME_BYTES: usize = 128;

/// Sources that never appear in a project tree.
pub const ALWAYS_EXCLUDED_TREE_WORKER_SOURCES: &[&str] = &["kanban", "oneshot"];

/// Sources hidden from a project tree only when delegated as children.
pub const DELEGATE_CHILD_WORKER_SOURCES: &[&str] = &["subagent", "tool"];

const COMPRESSION_END_REASON: &str = "compression";

/// Compact projection fingerprint for one session row.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionFingerprint {
    /// Digest of the projection content that affects a session view.
    pub content: String,
    /// Digest of the fields that place the session in the project tree.
    pub placement: String,
    /// Reason the session ended, when known.
    pub end_reason: Option<String>,
    /// Parent session identifier for delegated or branched sessions.
    pub parent_session_id: Option<String>,
    /// Session source, such as a terminal or delegated-run label.
    pub source: String,
    /// Whether the session was created as a user-facing branch.
    pub is_branch: bool,
    /// Last observed projection update timestamp.
    pub updated_at: i64,
}

/// Last-broadcast snapshot for one profile.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProfileSessionSig {
    /// Fingerprints in the tracked window, or `None` when the snapshot is unreadable.
    pub fingerprints: Option<BTreeMap<String, SessionFingerprint>>,
    /// Store revision represented by the snapshot.
    pub revision: Option<u64>,
    /// Whether the snapshot only covers a truncated recent-row window.
    pub truncated: bool,
}

/// One notice describing how a profile's sessions changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileSessionsChange {
    /// Profile that owns the changed sessions.
    pub profile: String,
    /// Non-zero per-profile sequence number, monotonic within an epoch.
    pub seq: u64,
    /// Whether consumers must rebuild from scratch.
    pub full_refresh: bool,
    /// Whether the project tree changed.
    pub tree_changed: bool,
    /// Changed session identifiers in sorted order.
    pub session_ids: Vec<String>,
    /// Deleted session identifiers in sorted order.
    pub deleted_ids: Vec<String>,
}

impl ProfileSessionsChange {
    fn full(profile: &str, seq: u64) -> Self {
        Self {
            profile: profile.to_owned(),
            seq,
            full_refresh: true,
            tree_changed: true,
            session_ids: Vec::new(),
            deleted_ids: Vec::new(),
        }
    }
}

/// Thread-safe per-profile sequence counters with epoch rollover.
#[derive(Debug, Default)]
pub struct ChangeNoticeLog {
    counters: Mutex<NoticeCounters>,
}

#[derive(Debug, Default)]
struct NoticeCounters {
    sessions: BTreeMap<String, u64>,
    projects: BTreeMap<String, u64>,
    lru_profiles: VecDeque<String>,
}

#[derive(Debug, Clone, Copy)]
enum SequenceKind {
    Sessions,
    Projects,
}

impl ChangeNoticeLog {
    /// Advance and return the next session sequence for `profile`.
    ///
    /// Sequences are non-zero. A counter at `u64::MAX` rolls over to `1`,
    /// starting a fresh epoch rather than saturating forever.
    pub fn next_sessions_seq(&self, profile: &str) -> u64 {
        self.next_sequence(profile, SequenceKind::Sessions)
    }

    /// Advance and return the next project sequence for `profile`.
    ///
    /// Sequences are non-zero. A counter at `u64::MAX` rolls over to `1`,
    /// starting a fresh epoch rather than saturating forever.
    pub fn next_projects_seq(&self, profile: &str) -> u64 {
        self.next_sequence(profile, SequenceKind::Projects)
    }

    /// Remove every session and project sequence tracked for `profile`.
    pub fn remove_profile(&self, profile: &str) {
        let profile = normalize_profile(profile);
        let mut counters = self.counters.lock().unwrap_or_else(PoisonError::into_inner);
        counters.sessions.remove(&profile);
        counters.projects.remove(&profile);
        counters.lru_profiles.retain(|tracked| tracked != &profile);
    }

    /// Clear every profile's session and project sequence.
    pub fn reset(&self) {
        let mut counters = self.counters.lock().unwrap_or_else(PoisonError::into_inner);
        counters.sessions.clear();
        counters.projects.clear();
        counters.lru_profiles.clear();
    }

    fn next_sequence(&self, profile: &str, kind: SequenceKind) -> u64 {
        let mut counters = self.counters.lock().unwrap_or_else(PoisonError::into_inner);
        bump_sequence(&mut counters, profile, kind)
    }
}

/// True when a fingerprint is excluded from the project tree.
///
/// `kanban` and `oneshot` rows are always excluded. `subagent` and `tool`
/// rows are excluded only when they have a parent and are not user-facing
/// branch children. A top-level `tool` session therefore stays visible, as
/// does a branched child.
pub fn is_tree_excluded_worker(fingerprint: &SessionFingerprint) -> bool {
    let source = fingerprint.source.trim();
    if ALWAYS_EXCLUDED_TREE_WORKER_SOURCES
        .iter()
        .any(|excluded| source.eq_ignore_ascii_case(excluded))
    {
        return true;
    }
    DELEGATE_CHILD_WORKER_SOURCES
        .iter()
        .any(|excluded| source.eq_ignore_ascii_case(excluded))
        && has_parent(fingerprint)
        && !fingerprint.is_branch
}

/// True when a changed session rotates lineage or visibility.
///
/// A transition to the `compression` end reason, a new parented visible
/// session, an existing session whose parent or branch flag changed, or a
/// worker whose tree-exclusion status flipped requires a full refresh so
/// consumers rebuild lineage and tree state in one step.
pub fn has_lineage_transition(
    changed_ids: &[String],
    before: &BTreeMap<String, SessionFingerprint>,
    after: &BTreeMap<String, SessionFingerprint>,
) -> bool {
    changed_ids.iter().any(|session_id| {
        let Some(after_fingerprint) = after.get(session_id) else {
            return false;
        };
        let Some(before_fingerprint) = before.get(session_id) else {
            return has_parent(after_fingerprint) && !is_tree_excluded_worker(after_fingerprint);
        };
        if has_compression_end_reason(after_fingerprint)
            && !has_compression_end_reason(before_fingerprint)
        {
            return true;
        }
        before_fingerprint.parent_session_id != after_fingerprint.parent_session_id
            || before_fingerprint.is_branch != after_fingerprint.is_branch
            || is_tree_excluded_worker(before_fingerprint)
                != is_tree_excluded_worker(after_fingerprint)
    })
}

/// True when one changed session affects the project tree.
///
/// A creation, deletion, or placement move of a visible session affects the
/// tree. A worker that is excluded both before and after does not, even when
/// its own fields move.
pub fn affects_project_tree(
    session_id: &str,
    before: &BTreeMap<String, SessionFingerprint>,
    current: &BTreeMap<String, SessionFingerprint>,
) -> bool {
    let Some(after_fingerprint) = current.get(session_id) else {
        return true;
    };
    let before_fingerprint = before.get(session_id);
    if is_tree_excluded_worker(after_fingerprint)
        && before_fingerprint.is_none_or(is_tree_excluded_worker)
    {
        return false;
    }
    before_fingerprint
        .is_none_or(|fingerprint| fingerprint.placement != after_fingerprint.placement)
}

/// True when a session belongs in a human-facing listing.
///
/// Every tree-excluded worker source is hidden unless `show_subagents` is
/// enabled. Promoted user branches and top-level task sessions stay visible.
pub fn include_session_in_listing(fingerprint: &SessionFingerprint, show_subagents: bool) -> bool {
    show_subagents || !is_tree_excluded_worker(fingerprint)
}

/// Filter a listing iterator with the explicit `show_subagents` policy.
pub fn filter_session_listing<'a>(
    sessions: impl IntoIterator<Item = &'a SessionFingerprint>,
    show_subagents: bool,
) -> Vec<&'a SessionFingerprint> {
    sessions
        .into_iter()
        .filter(|fingerprint| include_session_in_listing(fingerprint, show_subagents))
        .collect()
}

/// Diff two profile snapshots and update monotonic sequencing.
///
/// Returns `None` when the snapshots describe the same public sessions. A
/// missing or unreadable snapshot, a truncated window, a revision-presence
/// change or regression, an oversized tracked window, a delta larger than
/// [`MAX_DELTA_SESSION_IDS`], or a lineage/visibility transition produces a
/// full refresh. Tree-excluded worker creations, updates, and deletions are
/// omitted from public deltas. Otherwise the notice names sorted changed and
/// deleted identifiers and reports whether the project tree moved.
pub fn diff_profile_sessions(
    profile: &str,
    before: Option<&ProfileSessionSig>,
    after: Option<&ProfileSessionSig>,
    log: &ChangeNoticeLog,
) -> Option<ProfileSessionsChange> {
    let (Some(before), Some(after)) = (before, after) else {
        return Some(full_change(profile, log));
    };
    let (Some(before_fingerprints), Some(after_fingerprints)) =
        (before.fingerprints.as_ref(), after.fingerprints.as_ref())
    else {
        return Some(full_change(profile, log));
    };
    if before.truncated || after.truncated {
        return Some(full_change(profile, log));
    }
    if before.revision.is_some() != after.revision.is_some() {
        return Some(full_change(profile, log));
    }
    if before
        .revision
        .zip(after.revision)
        .is_some_and(|(old, new)| new < old)
    {
        return Some(full_change(profile, log));
    }
    if before_fingerprints.len() > MAX_TRACKED_ROWS || after_fingerprints.len() > MAX_TRACKED_ROWS {
        return Some(full_change(profile, log));
    }

    let mut changed_ids = Vec::new();
    for (session_id, fingerprint) in after_fingerprints {
        if before_fingerprints.get(session_id) != Some(fingerprint) {
            changed_ids.push(session_id.clone());
        }
    }
    let mut deleted_ids = Vec::new();
    for session_id in before_fingerprints.keys() {
        if !after_fingerprints.contains_key(session_id) {
            deleted_ids.push(session_id.clone());
        }
    }
    if changed_ids.is_empty() && deleted_ids.is_empty() {
        return None;
    }
    if has_lineage_transition(&changed_ids, before_fingerprints, after_fingerprints) {
        return Some(full_change(profile, log));
    }

    changed_ids.retain(|session_id| {
        after_fingerprints
            .get(session_id)
            .is_some_and(|fingerprint| !is_tree_excluded_worker(fingerprint))
    });
    deleted_ids.retain(|session_id| {
        before_fingerprints
            .get(session_id)
            .is_some_and(|fingerprint| !is_tree_excluded_worker(fingerprint))
    });
    if changed_ids.is_empty() && deleted_ids.is_empty() {
        return None;
    }

    let delta_count = changed_ids.len().saturating_add(deleted_ids.len());
    if delta_count > MAX_DELTA_SESSION_IDS {
        return Some(full_change(profile, log));
    }

    let tree_changed =
        deleted_ids
            .iter()
            .any(|session_id| match before_fingerprints.get(session_id) {
                Some(fingerprint) => !is_tree_excluded_worker(fingerprint),
                None => true,
            })
            || changed_ids.iter().any(|session_id| {
                affects_project_tree(session_id, before_fingerprints, after_fingerprints)
            });

    Some(ProfileSessionsChange {
        profile: profile.to_owned(),
        seq: log.next_sessions_seq(profile),
        full_refresh: false,
        tree_changed,
        session_ids: changed_ids,
        deleted_ids,
    })
}

fn normalize_profile(profile: &str) -> String {
    let profile = profile.trim();
    if profile.len() <= MAX_PROFILE_NAME_BYTES {
        return profile.to_owned();
    }
    let mut end = MAX_PROFILE_NAME_BYTES;
    while !profile.is_char_boundary(end) {
        end -= 1;
    }
    match profile.get(..end) {
        Some(capped) => capped.to_owned(),
        None => String::new(),
    }
}

impl NoticeCounters {
    fn track_profile(&mut self, profile: &str) -> String {
        let profile = normalize_profile(profile);
        if let Some(index) = self
            .lru_profiles
            .iter()
            .position(|tracked| tracked == &profile)
        {
            if let Some(tracked) = self.lru_profiles.remove(index) {
                self.lru_profiles.push_back(tracked);
            }
            return profile;
        }

        if self.lru_profiles.len() >= MAX_TRACKED_PROFILES
            && let Some(evicted) = self.lru_profiles.pop_front()
        {
            self.sessions.remove(&evicted);
            self.projects.remove(&evicted);
        }
        self.lru_profiles.push_back(profile.clone());
        profile
    }
}

fn bump_sequence(counters: &mut NoticeCounters, profile: &str, kind: SequenceKind) -> u64 {
    let profile = counters.track_profile(profile);
    let sequences = match kind {
        SequenceKind::Sessions => &mut counters.sessions,
        SequenceKind::Projects => &mut counters.projects,
    };
    let next = sequences
        .get(&profile)
        .copied()
        .map_or(1, |previous| previous.checked_add(1).unwrap_or(1));
    sequences.insert(profile, next);
    next
}

fn full_change(profile: &str, log: &ChangeNoticeLog) -> ProfileSessionsChange {
    ProfileSessionsChange::full(profile, log.next_sessions_seq(profile))
}

fn has_parent(fingerprint: &SessionFingerprint) -> bool {
    fingerprint
        .parent_session_id
        .as_deref()
        .is_some_and(|parent| !parent.trim().is_empty())
}

fn has_compression_end_reason(fingerprint: &SessionFingerprint) -> bool {
    fingerprint
        .end_reason
        .as_deref()
        .is_some_and(|reason| reason.trim().eq_ignore_ascii_case(COMPRESSION_END_REASON))
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::unwrap_used
    )]

    use std::sync::Arc;

    use super::*;

    fn fingerprint(source: &str, placement: &str) -> SessionFingerprint {
        SessionFingerprint {
            source: source.to_owned(),
            placement: placement.to_owned(),
            ..SessionFingerprint::default()
        }
    }

    fn with_parent(mut fingerprint: SessionFingerprint, parent: &str) -> SessionFingerprint {
        fingerprint.parent_session_id = Some(parent.to_owned());
        fingerprint
    }

    fn as_branch(mut fingerprint: SessionFingerprint) -> SessionFingerprint {
        fingerprint.is_branch = true;
        fingerprint
    }

    fn signature(entries: &[(&str, SessionFingerprint)]) -> ProfileSessionSig {
        let mut fingerprints = BTreeMap::new();
        for (session_id, fingerprint) in entries {
            fingerprints.insert((*session_id).to_owned(), fingerprint.clone());
        }
        ProfileSessionSig {
            fingerprints: Some(fingerprints),
            revision: Some(1),
            truncated: false,
        }
    }

    fn expect_change(result: Option<ProfileSessionsChange>) -> ProfileSessionsChange {
        match result {
            Some(change) => change,
            None => panic!("expected a profile change notice"),
        }
    }

    #[test]
    fn new_visible_session_is_a_tree_delta() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let after = signature(&[
            ("s1", fingerprint("cli", "p1")),
            ("s2", fingerprint("cli", "p2")),
        ]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.session_ids.len(), 1);
        assert_eq!(change.session_ids[0], "s2");
        assert_eq!(change.deleted_ids.len(), 0);
        assert_eq!(change.seq, 1);
    }

    #[test]
    fn content_only_update_keeps_tree_stable() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let mut renamed = fingerprint("cli", "p1");
        renamed.content = "renamed".to_owned();
        let after = signature(&[("s1", renamed)]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(!change.tree_changed);
        assert_eq!(change.session_ids.len(), 1);
        assert_eq!(change.session_ids[0], "s1");
    }

    #[test]
    fn placement_change_moves_project_tree() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let after = signature(&[("s1", fingerprint("cli", "p2"))]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn deleting_a_visible_session_moves_project_tree() {
        let before = signature(&[
            ("s1", fingerprint("cli", "p1")),
            ("s2", fingerprint("cli", "p2")),
        ]);
        let after = signature(&[("s1", fingerprint("cli", "p1"))]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.session_ids.len(), 0);
        assert_eq!(change.deleted_ids.len(), 1);
        assert_eq!(change.deleted_ids[0], "s2");
    }

    #[test]
    fn new_delegated_child_is_hidden_from_public_notice() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let child = with_parent(fingerprint("subagent", "p-child"), "s1");
        let after = signature(&[("s1", fingerprint("cli", "p1")), ("sub1", child)]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
    }

    #[test]
    fn deleting_a_delegated_child_is_hidden_from_public_notice() {
        let child = with_parent(fingerprint("subagent", "p-child"), "s1");
        let before = signature(&[("s1", fingerprint("cli", "p1")), ("sub1", child)]);
        let after = signature(&[("s1", fingerprint("cli", "p1"))]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
    }

    #[test]
    fn branched_delegated_child_forces_a_full_refresh() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let child = as_branch(with_parent(fingerprint("subagent", "p-child"), "s1"));
        let after = signature(&[("s1", fingerprint("cli", "p1")), ("sub1", child)]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.session_ids.len(), 0);
        assert_eq!(change.deleted_ids.len(), 0);
    }

    #[test]
    fn top_level_tool_session_moves_project_tree() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let after = signature(&[
            ("s1", fingerprint("cli", "p1")),
            ("toolroot", fingerprint("tool", "p-tool")),
        ]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.session_ids[0], "toolroot");
    }

    #[test]
    fn tool_worker_visibility_depends_on_parent_and_branch() {
        let top_level = fingerprint("tool", "p");
        let child = with_parent(fingerprint("tool", "p"), "root");
        let branched = as_branch(child.clone());

        assert!(!is_tree_excluded_worker(&top_level));
        assert!(is_tree_excluded_worker(&child));
        assert!(!is_tree_excluded_worker(&branched));
    }

    #[test]
    fn parent_change_for_existing_session_forces_full_refresh() {
        let before = signature(&[("s1", with_parent(fingerprint("cli", "p1"), "root-a"))]);
        let after = signature(&[("s1", with_parent(fingerprint("cli", "p1"), "root-b"))]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn worker_visibility_flip_forces_full_refresh() {
        let before = signature(&[(
            "sub1",
            with_parent(fingerprint("subagent", "p-child"), "s1"),
        )]);
        let after = signature(&[(
            "sub1",
            as_branch(with_parent(fingerprint("subagent", "p-child"), "s1")),
        )]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn branch_flag_flip_forces_full_refresh() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let after = signature(&[("s1", as_branch(fingerprint("cli", "p1")))]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn always_excluded_sources_never_emit_public_notices() {
        let before = signature(&[]);
        let after = signature(&[
            ("k1", fingerprint("kanban", "p1")),
            ("o1", as_branch(fingerprint("oneshot", "p2"))),
        ]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
    }

    #[test]
    fn deleting_an_excluded_worker_is_hidden_from_public_notice() {
        let before = signature(&[
            ("s1", fingerprint("cli", "p1")),
            ("k1", fingerprint("kanban", "p-kanban")),
        ]);
        let after = signature(&[("s1", fingerprint("cli", "p1"))]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
    }

    #[test]
    fn updating_an_excluded_worker_is_hidden_from_public_notice() {
        let before = signature(&[("sub1", with_parent(fingerprint("tool", "p-child"), "s1"))]);
        let mut moved = with_parent(fingerprint("tool", "p-child-moved"), "s1");
        moved.content = "changed".to_owned();
        let after = signature(&[("sub1", moved)]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
    }

    #[test]
    fn public_deltas_omit_excluded_ids_when_visible_sessions_also_change() {
        let before = signature(&[
            ("s1", fingerprint("cli", "p1")),
            ("k1", fingerprint("kanban", "p-kanban")),
            ("sub1", with_parent(fingerprint("subagent", "p-sub"), "s1")),
        ]);
        let mut visible = fingerprint("cli", "p1");
        visible.content = "changed".to_owned();
        let mut worker = fingerprint("kanban", "p-kanban-moved");
        worker.content = "changed".to_owned();
        let after = signature(&[("s1", visible), ("k1", worker)]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(!change.full_refresh);
        assert!(!change.tree_changed);
        assert_eq!(change.session_ids, vec!["s1".to_owned()]);
        assert_eq!(change.deleted_ids, Vec::<String>::new());
    }

    #[test]
    fn compression_transition_forces_a_full_refresh() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let mut compressed = fingerprint("cli", "p1");
        compressed.end_reason = Some("compression".to_owned());
        let after = signature(&[("s1", compressed)]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.seq, 1);
    }

    #[test]
    fn unchanged_snapshot_produces_no_notice() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let after = signature(&[("s1", fingerprint("cli", "p1"))]);
        let log = ChangeNoticeLog::default();

        assert!(diff_profile_sessions("default", Some(&before), Some(&after), &log).is_none());
        assert_eq!(log.next_sessions_seq("default"), 1);
    }

    #[test]
    fn truncated_window_forces_a_full_refresh() {
        let before = signature(&[("s1", fingerprint("cli", "p1"))]);
        let mut after = signature(&[("s1", fingerprint("cli", "p1"))]);
        after.truncated = true;
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn missing_baseline_forces_a_full_refresh() {
        let after = signature(&[("s1", fingerprint("cli", "p1"))]);
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions("default", None, Some(&after), &log));

        assert!(change.full_refresh);
        assert!(change.tree_changed);
    }

    #[test]
    fn revision_presence_change_forces_a_full_refresh() {
        let before_with_revision = signature(&[("s1", fingerprint("cli", "p1"))]);
        let mut before_without_revision = before_with_revision.clone();
        before_without_revision.revision = None;
        let mut after_without_revision = before_with_revision.clone();
        after_without_revision.revision = None;
        let after_with_revision = before_with_revision.clone();
        let log = ChangeNoticeLog::default();

        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before_with_revision),
            Some(&after_without_revision),
            &log,
        ));
        assert!(change.full_refresh);

        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before_without_revision),
            Some(&after_with_revision),
            &log,
        ));
        assert!(change.full_refresh);
        assert_eq!(change.seq, 2);
    }

    #[test]
    fn oversized_tracked_windows_force_a_full_refresh() {
        let mut fingerprints = BTreeMap::new();
        for index in 0..=MAX_TRACKED_ROWS {
            fingerprints.insert(
                format!("s{index:05}"),
                fingerprint("cli", "p-oversized-window"),
            );
        }
        let before = ProfileSessionSig {
            fingerprints: Some(BTreeMap::new()),
            revision: Some(1),
            truncated: false,
        };
        let after = ProfileSessionSig {
            fingerprints: Some(fingerprints),
            revision: Some(1),
            truncated: false,
        };
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));

        assert!(change.full_refresh);
        assert!(change.tree_changed);

        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&after),
            Some(&before),
            &log,
        ));
        assert!(change.full_refresh);
        assert_eq!(change.seq, 2);
    }

    #[test]
    fn delta_cap_is_inclusive_and_overflow_forces_a_full_refresh() {
        let before = signature(&[]);
        let mut at_cap = BTreeMap::new();
        for index in 0..MAX_DELTA_SESSION_IDS {
            at_cap.insert(format!("s{index}"), fingerprint("cli", "p"));
        }
        let after = ProfileSessionSig {
            fingerprints: Some(at_cap),
            revision: Some(1),
            truncated: false,
        };
        let log = ChangeNoticeLog::default();
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&after),
            &log,
        ));
        assert!(!change.full_refresh);
        assert_eq!(change.session_ids.len(), MAX_DELTA_SESSION_IDS);

        let mut over_cap = BTreeMap::new();
        for index in 0..=MAX_DELTA_SESSION_IDS {
            over_cap.insert(format!("s{index}"), fingerprint("cli", "p"));
        }
        let overflow = ProfileSessionSig {
            fingerprints: Some(over_cap),
            revision: Some(1),
            truncated: false,
        };
        let change = expect_change(diff_profile_sessions(
            "default",
            Some(&before),
            Some(&overflow),
            &log,
        ));
        assert!(change.full_refresh);
        assert!(change.tree_changed);
        assert_eq!(change.seq, 2);
    }

    #[test]
    fn show_subagents_toggle_hides_every_tree_excluded_worker() {
        let top_level = fingerprint("cli", "p1");
        let top_level_tool = fingerprint("tool", "p-tool-root");
        let delegated_subagent = with_parent(fingerprint("subagent", "p2"), "s1");
        let delegated_tool = with_parent(fingerprint("tool", "p3"), "s1");
        let kanban = fingerprint("kanban", "p4");
        let oneshot = as_branch(fingerprint("oneshot", "p5"));
        let promoted_branch = as_branch(with_parent(fingerprint("subagent", "p6"), "s1"));

        for hidden in [&delegated_subagent, &delegated_tool, &kanban, &oneshot] {
            assert!(!include_session_in_listing(hidden, false));
            assert!(include_session_in_listing(hidden, true));
        }
        assert!(include_session_in_listing(&top_level, false));
        assert!(include_session_in_listing(&top_level_tool, false));
        assert!(include_session_in_listing(&promoted_branch, false));

        let hidden = filter_session_listing(
            [
                &top_level,
                &top_level_tool,
                &delegated_subagent,
                &delegated_tool,
                &kanban,
                &oneshot,
                &promoted_branch,
            ],
            false,
        );
        assert_eq!(hidden.len(), 3);
        assert!(hidden.iter().any(|row| row.source == "cli"));
        assert!(hidden.iter().any(|row| row.source == "tool"));
        assert!(hidden.iter().any(|row| row.is_branch));

        let visible =
            filter_session_listing([&top_level, &delegated_subagent, &kanban, &oneshot], true);
        assert_eq!(visible.len(), 4);
    }

    #[test]
    fn sequences_are_monotonic_and_partitioned_by_profile_and_kind() {
        let log = ChangeNoticeLog::default();
        assert_eq!(log.next_sessions_seq("alpha"), 1);
        assert_eq!(log.next_sessions_seq("alpha"), 2);
        assert_eq!(log.next_sessions_seq("beta"), 1);
        assert_eq!(log.next_projects_seq("alpha"), 1);
        assert_eq!(log.next_projects_seq("alpha"), 2);
        assert_eq!(log.next_projects_seq("beta"), 1);

        log.reset();
        assert_eq!(log.next_sessions_seq("alpha"), 1);
        assert_eq!(log.next_projects_seq("alpha"), 1);
    }

    #[test]
    fn profile_tracking_is_bounded_and_lru_evicts_oldest() {
        let log = ChangeNoticeLog::default();
        for index in 0..MAX_TRACKED_PROFILES {
            let profile = format!("profile-{index}");
            assert_eq!(log.next_sessions_seq(&profile), 1);
            if index <= 1 {
                assert_eq!(log.next_projects_seq(&profile), 1);
            }
        }

        assert_eq!(log.next_sessions_seq("profile-0"), 2);
        assert_eq!(log.next_sessions_seq("profile-new"), 1);
        assert_eq!(log.next_sessions_seq("profile-1"), 1);
        assert_eq!(log.next_sessions_seq("profile-0"), 3);
        assert_eq!(log.next_sessions_seq("profile-3"), 2);

        let counters = log.counters.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(counters.sessions.len(), MAX_TRACKED_PROFILES);
        assert_eq!(counters.lru_profiles.len(), MAX_TRACKED_PROFILES);
        assert_eq!(counters.sessions.get("profile-1"), Some(&1));
        assert!(!counters.sessions.contains_key("profile-2"));
        assert!(!counters.projects.contains_key("profile-1"));
        assert!(counters.projects.contains_key("profile-0"));
    }

    #[test]
    fn long_profile_keys_are_trimmed_and_capped_on_character_boundaries() {
        let long = format!(
            "  {}{}  ",
            "x".repeat(MAX_PROFILE_NAME_BYTES),
            "y".repeat(32)
        );
        let capped = normalize_profile(&long);
        assert_eq!(capped.len(), MAX_PROFILE_NAME_BYTES);
        assert_eq!(capped, "x".repeat(MAX_PROFILE_NAME_BYTES));

        let multibyte = "é".repeat(MAX_PROFILE_NAME_BYTES);
        let capped_multibyte = normalize_profile(&multibyte);
        assert!(capped_multibyte.len() <= MAX_PROFILE_NAME_BYTES);
        assert!(capped_multibyte.is_char_boundary(capped_multibyte.len()));

        let notice_log = ChangeNoticeLog::default();
        assert_eq!(notice_log.next_sessions_seq(&long), 1);
        assert_eq!(notice_log.next_sessions_seq(&capped), 2);
    }

    #[test]
    fn removing_a_profile_clears_both_sequence_kinds() {
        let log = ChangeNoticeLog::default();
        assert_eq!(log.next_sessions_seq("alpha"), 1);
        assert_eq!(log.next_sessions_seq("alpha"), 2);
        assert_eq!(log.next_projects_seq("alpha"), 1);

        log.remove_profile(" alpha ");
        assert_eq!(log.next_sessions_seq("alpha"), 1);
        assert_eq!(log.next_projects_seq("alpha"), 1);
    }

    #[test]
    fn sequence_overflow_rolls_to_a_fresh_nonzero_epoch() {
        let log = ChangeNoticeLog::default();
        let profile = normalize_profile("overflow");
        {
            let mut counters = log.counters.lock().unwrap_or_else(PoisonError::into_inner);
            counters.lru_profiles.push_back(profile.clone());
            counters.sessions.insert(profile.clone(), u64::MAX);
            counters.projects.insert(profile, u64::MAX);
        }

        assert_eq!(log.next_sessions_seq("overflow"), 1);
        assert_eq!(log.next_sessions_seq("overflow"), 2);
        assert_eq!(log.next_projects_seq("overflow"), 1);
        assert_eq!(log.next_projects_seq("overflow"), 2);
    }

    #[test]
    fn poisoned_counter_lock_still_advances() {
        let log = Arc::new(ChangeNoticeLog::default());
        let poisoner = Arc::clone(&log);
        let handle = std::thread::spawn(move || {
            let _guard = poisoner
                .counters
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            panic!("poison the counter lock");
        });
        assert!(handle.join().is_err());
        assert_eq!(log.next_sessions_seq("alpha"), 1);
    }
}
