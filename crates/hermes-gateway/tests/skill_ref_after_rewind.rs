//! A rewind (`/undo`, a checkpoint restore, a retry) removes tool results, so
//! a repeat skill reference view must serve text again: the "unchanged" stub
//! the registry would return points at a turn the rewind just removed.
//!
//! The registry is the process-wide one the gateway's tool hosts record
//! through, so the resets the gateway's rewind paths issue are observed by
//! the very views a follow-up turn serves.

#![forbid(unsafe_code)]

use std::error::Error;

use hermes_skills::view_dedup::{SkillViewDedup, SkillViewOutcome};
use serde_json::{Value, json};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// One whole-skill view as the tool host serves it, returning the JSON the
/// model received (`dedup: true` marks the "unchanged" stub).
fn view(registry: &SkillViewDedup, task: &str, call_id: &str) -> TestResult<Value> {
    let payload = json!({
        "success": true,
        "name": "guide-skill",
        "content": "# Guide\n\nThe full reference body lives here.\n",
    });
    let outcome = SkillViewOutcome::document(serde_json::to_string(&payload)?);
    let served = registry
        .dedup_skill_view(
            Some(task),
            "guide-skill",
            None,
            Some(call_id),
            &payload,
            &outcome,
        )
        .unwrap_or_else(|| outcome.result.clone());
    Ok(serde_json::from_str(&served)?)
}

/// A unique task id per test: the registry is process-wide.
fn task(name: &str) -> String {
    format!("rewind-{name}")
}

#[test]
fn a_rewind_resets_read_tracking_so_references_return_in_full() -> TestResult {
    let registry = SkillViewDedup::shared();
    let task = task("full-again");

    // The turn read the guide: the first view serves it in full.
    let first = view(registry, &task, "call-1")?;
    assert_eq!(first["success"], Value::Bool(true));
    assert!(first["dedup"].is_null());

    // A repeat within the same conversation serves the stub instead.
    let repeat = view(registry, &task, "call-2")?;
    assert_eq!(repeat["dedup"], Value::Bool(true));
    assert_eq!(repeat["content_returned"], Value::Bool(false));

    // The rewind removed the turn holding the earlier read: the gateway
    // resets the session's tracking, so the next view is full again.
    registry.reset(Some(&task));
    let after = view(registry, &task, "call-3")?;
    assert!(after["dedup"].is_null());
    assert!(
        after["content"]
            .as_str()
            .is_some_and(|content| content.contains("full reference body")),
        "the repeat after a rewind must serve the full body: {after}"
    );
    Ok(())
}

#[test]
fn a_refused_rewind_keeps_the_stub_the_conversation_still_holds() -> TestResult {
    let registry = SkillViewDedup::shared();
    let task = task("refused");

    assert!(view(registry, &task, "call-1")?["dedup"].is_null());
    assert_eq!(view(registry, &task, "call-2")?["dedup"], Value::Bool(true));

    // Nothing was removed, so the stub is still right: the registry keeps
    // the session's views and the repeat stays a stub.
    let still = view(registry, &task, "call-3")?;
    assert_eq!(still["dedup"], Value::Bool(true));
    Ok(())
}

#[test]
fn one_sessions_reset_leaves_other_sessions_tracking_untouched() -> TestResult {
    let registry = SkillViewDedup::shared();
    let rewound = task("scoped");
    let bystander = task("bystander");

    assert!(view(registry, &rewound, "call-1")?["dedup"].is_null());
    assert!(view(registry, &bystander, "call-1")?["dedup"].is_null());
    assert_eq!(
        view(registry, &rewound, "call-2")?["dedup"],
        Value::Bool(true)
    );
    assert_eq!(
        view(registry, &bystander, "call-2")?["dedup"],
        Value::Bool(true)
    );

    // The rewind resets only the rewound session: another chat's earlier
    // read still backs its stub, so its file views survive the reset.
    registry.reset(Some(&rewound));
    assert!(view(registry, &rewound, "call-3")?["dedup"].is_null());
    assert_eq!(
        view(registry, &bystander, "call-3")?["dedup"],
        Value::Bool(true)
    );
    Ok(())
}

#[test]
fn the_shared_helper_clears_every_stored_id_of_a_conversation() -> TestResult {
    let registry = SkillViewDedup::shared();
    let temp = tempfile::tempdir()?;
    let store = hermes_storage::StateStore::open(&temp.path().join("lineage.db"))?;
    let session = |id: &str, parent: Option<&str>| hermes_core::SessionMetadata {
        id: hermes_core::SessionId(id.to_owned()),
        title: format!("session {id}"),
        platform: "fixture".to_owned(),
        provider: "fixture".to_owned(),
        model: "fixture".to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: parent.map(|parent| hermes_core::SessionId(parent.to_owned())),
        usage: hermes_core::TokenUsage::default(),
        message_count: 0,
        created_at: time::OffsetDateTime::UNIX_EPOCH,
        updated_at: time::OffsetDateTime::UNIX_EPOCH,
    };
    store.create_session(&session("ancestor", None))?;
    store.create_session(&session("current", Some("ancestor")))?;

    // The turn ran before the conversation rotated to `current`, so its view
    // was recorded under the ancestor's id.
    assert!(view(registry, "ancestor", "call-1")?["dedup"].is_null());
    assert_eq!(
        view(registry, "ancestor", "call-2")?["dedup"],
        Value::Bool(true)
    );

    // A rewind naming the current id clears the ancestor's tracking too,
    // because the store proves the conversation ran under both ids.
    assert_eq!(
        hermes_gateway::physical_segment_targets(&store, "current"),
        vec!["current".to_owned(), "ancestor".to_owned()]
    );
    hermes_gateway::reset_read_tracking(&store, "current");
    assert!(
        view(registry, "ancestor", "call-3")?["dedup"].is_null(),
        "the ancestor segment's tracking was cleared with the conversation's"
    );

    // The reset keeps every file view: an unrelated chat's tracking - the
    // source a stale-file warning reads - survives untouched.
    assert!(view(registry, "shared-bystander", "call-1")?["dedup"].is_null());
    assert_eq!(
        view(registry, "shared-bystander", "call-2")?["dedup"],
        Value::Bool(true)
    );
    hermes_gateway::reset_read_tracking(&store, "current");
    assert_eq!(
        view(registry, "shared-bystander", "call-3")?["dedup"],
        Value::Bool(true)
    );
    Ok(())
}
