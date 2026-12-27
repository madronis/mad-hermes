#![forbid(unsafe_code)]
//! Deterministic integration tests for grounded change-notice behavior.

use std::collections::BTreeMap;

use hermes_gateway::{
    ChangeNoticeLog, ProfileSessionSig, ProfileSessionsChange, SessionFingerprint,
    affects_project_tree, diff_profile_sessions, filter_session_listing, has_lineage_transition,
    include_session_in_listing, is_tree_excluded_worker,
};

fn fingerprint(source: &str, parent: Option<&str>) -> SessionFingerprint {
    SessionFingerprint {
        content: "content".to_string(),
        placement: "placement".to_string(),
        parent_session_id: parent.map(str::to_string),
        source: source.to_string(),
        ..SessionFingerprint::default()
    }
}

fn snapshot(
    fingerprints: BTreeMap<String, SessionFingerprint>,
    revision: u64,
) -> ProfileSessionSig {
    ProfileSessionSig {
        fingerprints: Some(fingerprints),
        revision: Some(revision),
        truncated: false,
    }
}

#[test]
fn counters_are_independent_and_removable() {
    let log = ChangeNoticeLog::default();
    assert_eq!(log.next_sessions_seq("alpha"), 1);
    assert_eq!(log.next_sessions_seq("alpha"), 2);
    assert_eq!(log.next_projects_seq("alpha"), 1);
    assert_eq!(log.next_sessions_seq("beta"), 1);
    log.remove_profile("alpha");
    assert_eq!(log.next_sessions_seq("alpha"), 1);
    assert_eq!(log.next_projects_seq("alpha"), 1);
    log.reset();
    assert_eq!(log.next_sessions_seq("beta"), 1);
    assert_eq!(log.next_projects_seq("alpha"), 1);
}

#[test]
fn worker_exclusion_and_listing_filters_honor_visibility() {
    let regular = fingerprint("user", None);
    let kanban = fingerprint("kanban", None);
    let oneshot = fingerprint("oneshot", None);
    let delegate = fingerprint("subagent", Some("parent"));
    let orphan_delegate = fingerprint("tool", None);
    assert!(!is_tree_excluded_worker(&regular));
    assert!(is_tree_excluded_worker(&kanban));
    assert!(is_tree_excluded_worker(&oneshot));
    assert!(is_tree_excluded_worker(&delegate));
    assert!(!is_tree_excluded_worker(&orphan_delegate));
    assert!(include_session_in_listing(&regular, false));
    assert!(!include_session_in_listing(&delegate, false));
    assert!(include_session_in_listing(&delegate, true));
    let visible = filter_session_listing([&regular, &delegate], false);
    assert_eq!(visible, vec![&regular]);
    assert!(std::ptr::eq(visible[0], &raw const regular));
    let all = filter_session_listing([&regular, &delegate], true);
    assert_eq!(all, vec![&regular, &delegate]);
    assert!(std::ptr::eq(all[0], &raw const regular));
    assert!(std::ptr::eq(all[1], &raw const delegate));
}

#[test]
fn lineage_and_project_tree_changes_are_detected() {
    let id = "session".to_string();
    let before = BTreeMap::from([(id.clone(), fingerprint("user", None))]);
    let mut changed = fingerprint("user", Some("new-parent"));
    changed.content = "updated".to_string();
    let after = BTreeMap::from([(id.clone(), changed)]);
    assert!(has_lineage_transition(
        std::slice::from_ref(&id),
        &before,
        &after
    ));
    let content_only = BTreeMap::from([(
        id.clone(),
        SessionFingerprint {
            content: "updated".to_string(),
            ..fingerprint("user", None)
        },
    )]);
    assert!(!has_lineage_transition(
        std::slice::from_ref(&id),
        &before,
        &content_only
    ));
    assert!(affects_project_tree(&id, &BTreeMap::new(), &before));
    assert!(!affects_project_tree(&id, &before, &before));
}

#[test]
fn equal_and_missing_snapshots_produce_expected_diffs() {
    let log = ChangeNoticeLog::default();
    let rows = BTreeMap::from([("s1".to_string(), fingerprint("user", None))]);
    let current = snapshot(rows, 3);
    assert_eq!(
        diff_profile_sessions("alpha", Some(&current), Some(&current), &log),
        None
    );
    let change = diff_profile_sessions("alpha", None, Some(&current), &log);
    assert!(matches!(change, Some(ProfileSessionsChange {
        full_refresh: true,
        ref profile,
        ..
    }) if profile == "alpha"));
}

#[test]
fn truncated_and_regressed_snapshots_force_full_refresh() {
    let log = ChangeNoticeLog::default();
    let rows = BTreeMap::from([("s1".to_string(), fingerprint("user", None))]);
    let before = snapshot(rows.clone(), 5);
    let truncated = ProfileSessionSig {
        fingerprints: Some(rows.clone()),
        revision: Some(6),
        truncated: true,
    };
    let regressed = snapshot(rows, 4);
    for after in [&truncated, &regressed] {
        let change = diff_profile_sessions("alpha", Some(&before), Some(after), &log);
        assert!(matches!(
            change,
            Some(ProfileSessionsChange {
                full_refresh: true,
                ..
            })
        ));
    }
}

#[test]
fn lineage_changes_force_full_tree_refresh() {
    let log = ChangeNoticeLog::default();
    let before = snapshot(
        BTreeMap::from([("s1".to_string(), fingerprint("user", None))]),
        1,
    );
    let after = snapshot(
        BTreeMap::from([("s1".to_string(), fingerprint("user", Some("parent")))]),
        2,
    );
    let change = diff_profile_sessions("alpha", Some(&before), Some(&after), &log);
    assert!(matches!(
        change,
        Some(ProfileSessionsChange {
            full_refresh: true,
            tree_changed: true,
            ..
        })
    ));
}
