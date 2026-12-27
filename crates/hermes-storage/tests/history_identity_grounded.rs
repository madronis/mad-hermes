#![forbid(unsafe_code)]
//! Grounded integration tests for history display identity resolution.

use hermes_storage::{
    CopyIdentity, DisplayDigest, HistoryCopy, HistoryCopyState, HistoryResolution, resolve_history,
    resolve_history_with_lineage, visible_history_ids,
};

#[test]
fn history_copy_builders_set_each_display_property() {
    let digest = DisplayDigest::text("user", "hello", 10);
    let copy = HistoryCopy::display(7, "root", digest.clone())
        .with_uid("uid-1")
        .with_absorbed_uids(vec!["old-1".to_owned()])
        .archived()
        .summary()
        .model_only()
        .later_copy();
    assert_eq!(copy.id, 7);
    assert_eq!(copy.segment, "root");
    assert_eq!(copy.uid.as_deref(), Some("uid-1"));
    assert_eq!(copy.absorbed_uids, vec!["old-1".to_owned()]);
    assert_eq!(copy.digest, digest);
    assert_eq!(copy.state, HistoryCopyState::Archived);
    assert!(copy.summary && copy.model_only && copy.later_copy);
    let removed = HistoryCopy::display(8, "root", digest).taken_back();
    assert_eq!(removed.state, HistoryCopyState::Removed);
}

#[test]
fn digest_constructors_and_copy_identities_compare_exactly() {
    let text = DisplayDigest::text("user", "same text", 20);
    assert_eq!(text, DisplayDigest::text("user", "same text", 20));
    assert_ne!(text, DisplayDigest::text("user", "other text", 20));
    let tooled =
        text.clone()
            .with_tools(Some("call-1".to_owned()), Some("lookup".to_owned()), "[]");
    assert_eq!(tooled.tool_call_id.as_deref(), Some("call-1"));
    assert_eq!(tooled.tool_name.as_deref(), Some("lookup"));
    assert_ne!(tooled.tool_calls_digest, text.tool_calls_digest);
    let hashed = DisplayDigest::hashed(
        "tool",
        "content-hash",
        21,
        Some("call-2".to_owned()),
        Some("lookup".to_owned()),
        "tools-hash",
    );
    assert_eq!(hashed.role, "tool");
    assert_eq!(hashed.content_digest, "content-hash");
    assert_eq!(hashed.timestamp, 21);
    assert_eq!(hashed.tool_calls_digest, "tools-hash");
    assert_eq!(
        CopyIdentity::Digest(hashed.clone()),
        CopyIdentity::Digest(hashed.clone())
    );
    assert_eq!(
        CopyIdentity::Nth(2, hashed.clone()),
        CopyIdentity::Nth(2, hashed)
    );
    assert_ne!(
        CopyIdentity::Uid("a".to_owned()),
        CopyIdentity::Uid("b".to_owned())
    );
}

#[test]
fn live_archived_model_only_and_superseded_copies_resolve() {
    let digest = DisplayDigest::text("assistant", "answer", 30);
    let copies = vec![
        HistoryCopy::display(1, "root", digest.clone()).with_uid("shared"),
        HistoryCopy::display(2, "child", digest.clone())
            .with_uid("shared")
            .archived(),
        HistoryCopy::display(3, "child", digest.clone())
            .with_uid("shared")
            .model_only(),
    ];
    let resolution = resolve_history(&copies);
    assert_eq!(resolution.visible_ids, vec![1, 2]);
    assert_eq!(resolution.removed_identities, 0);
    assert_eq!(resolution.resolved_identities, 2);
    let superseded = vec![
        HistoryCopy::display(10, "root", digest.clone())
            .with_uid("slot")
            .later_copy(),
        HistoryCopy::display(11, "root", digest).with_uid("slot"),
    ];
    assert_eq!(visible_history_ids(&superseded), vec![11]);
}

#[test]
fn removed_uid_stays_hidden_despite_model_only_lookalike() {
    let digest = DisplayDigest::text("user", "repeat", 40);
    let copies = vec![
        HistoryCopy::display(1, "root", digest.clone()).with_uid("gone"),
        HistoryCopy::display(2, "root", digest.clone())
            .with_uid("gone")
            .taken_back(),
        HistoryCopy::display(3, "root", digest)
            .with_uid("gone")
            .model_only(),
    ];
    assert_eq!(
        resolve_history(&copies),
        HistoryResolution {
            visible_ids: vec![],
            removed_identities: 1,
            resolved_identities: 2,
        }
    );
}

#[test]
fn summary_folds_absorbed_uid_into_original_slot() {
    let digest = DisplayDigest::text("assistant", "summary", 50);
    let copies = vec![
        HistoryCopy::display(1, "root", digest.clone()).with_uid("original"),
        HistoryCopy::display(2, "root", digest)
            .with_uid("merged")
            .with_absorbed_uids(vec!["original".to_owned()])
            .summary(),
    ];
    let resolution = resolve_history(&copies);
    assert_eq!(resolution.visible_ids, vec![1, 2]);
    assert_eq!(resolution.resolved_identities, 3);
}

#[test]
fn legacy_digest_pairing_spans_segments_but_not_same_segment_occurrences() {
    let digest = DisplayDigest::text("user", "legacy", 60);
    let across = vec![
        HistoryCopy::display(1, "root", digest.clone())
            .with_uid("old")
            .taken_back(),
        HistoryCopy::display(2, "child", digest.clone()).with_uid("new"),
    ];
    let resolution = resolve_history_with_lineage(&across, true);
    assert_eq!(resolution.visible_ids, vec![2]);
    assert_eq!(resolution.removed_identities, 1);
    assert_eq!(resolution.resolved_identities, 5);
    let within = vec![
        HistoryCopy::display(3, "root", digest.clone())
            .with_uid("first")
            .taken_back(),
        HistoryCopy::display(4, "root", digest).with_uid("second"),
    ];
    let resolution = resolve_history_with_lineage(&within, true);
    assert_eq!(resolution.visible_ids, vec![4]);
    assert_eq!(resolution.removed_identities, 2);
    assert_eq!(resolution.resolved_identities, 5);
}
