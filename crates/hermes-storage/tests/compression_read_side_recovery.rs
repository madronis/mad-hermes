#![forbid(unsafe_code)]

//! Read-side compression recovery and closed-session write-fence contracts.

use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult, Message, SessionId, SessionMetadata, TokenUsage};
use hermes_storage::{MAX_SESSION_LINEAGE_IDS, StateStore};
use rusqlite::{Connection, params};
use tempfile::{TempDir, tempdir};
use time::OffsetDateTime;

fn id(value: &str) -> SessionId {
    SessionId(value.to_owned())
}

fn session(value: &str, parent: Option<&str>) -> SessionMetadata {
    let now = OffsetDateTime::now_utc();
    SessionMetadata {
        id: id(value),
        title: format!("Session {value}"),
        platform: "cli".to_owned(),
        provider: "fixture".to_owned(),
        model: "fixture".to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: parent.map(id),
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

fn session_on_platform(value: &str, parent: &str, platform: &str) -> SessionMetadata {
    let mut metadata = session(value, Some(parent));
    platform.clone_into(&mut metadata.platform);
    metadata
}

fn fixture() -> HermesResult<(TempDir, PathBuf, StateStore)> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    let store = StateStore::open(&database)?;
    Ok((directory, database, store))
}

fn raw(
    database: &Path,
    edit: impl FnOnce(&Connection) -> rusqlite::Result<()>,
) -> HermesResult<()> {
    let connection =
        Connection::open(database).map_err(|error| HermesError::Storage(error.to_string()))?;
    edit(&connection).map_err(|error| HermesError::Storage(error.to_string()))
}

fn raw_count(database: &Path, sql: &str, session_id: &str) -> HermesResult<i64> {
    let connection =
        Connection::open(database).map_err(|error| HermesError::Storage(error.to_string()))?;
    connection
        .query_row(sql, params![session_id], |row| row.get(0))
        .map_err(|error| HermesError::Storage(error.to_string()))
}

fn stop_reason(store: &StateStore, session_id: &SessionId) -> HermesResult<Option<String>> {
    Ok(store.session_stop(session_id)?.map(|stop| stop.reason))
}

fn assert_conflict<T>(result: &HermesResult<T>) {
    assert!(matches!(result, Err(HermesError::Conflict(_))));
}

fn assert_storage_lineage_error(result: &HermesResult<Option<SessionId>>) {
    assert!(matches!(result, Err(HermesError::Storage(_))));
}

#[test]
fn compression_stop_detection_trims_reasons_and_clears_after_reopen() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    assert!(!store.is_session_stopped_by_compression(&id("missing"))?);
    for name in ["open", "user", "compressed", "padded"] {
        store.create_session(&session(name, None))?;
    }
    assert!(!store.is_session_stopped_by_compression(&id("open"))?);
    store.stop_session(&id("user"), "user_stop")?;
    store.stop_session(&id("compressed"), "compression")?;
    store.stop_session(&id("padded"), "user_stop")?;
    raw(&database, |connection| {
        connection.execute(
            "UPDATE session_stops SET reason = ' \tcompression\n ' WHERE session_id = 'padded'",
            [],
        )?;
        Ok(())
    })?;

    assert!(!store.is_session_stopped_by_compression(&id("user"))?);
    assert!(store.is_session_stopped_by_compression(&id("compressed"))?);
    assert!(store.is_session_stopped_by_compression(&id("padded"))?);
    assert!(store.reopen_orphaned_compression_session(&id("padded"))?);
    assert!(!store.is_session_stopped_by_compression(&id("padded"))?);
    assert!(store.reopen_orphaned_compression_session(&id("compressed"))?);
    assert!(!store.is_session_stopped_by_compression(&id("compressed"))?);
    Ok(())
}

#[test]
fn continuation_tip_ignores_open_parent_and_follows_one_compression_hop() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("parent", None))?;
    store.create_session(&session("child", Some("parent")))?;
    assert_eq!(store.compression_continuation_tip(&id("parent"))?, None);

    store.stop_session(&id("parent"), "compression")?;
    assert_eq!(
        store.compression_continuation_tip(&id("parent"))?,
        Some(id("child"))
    );
    Ok(())
}

#[test]
fn continuation_tip_follows_multiple_hops_and_stops_at_open_tip() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("root", None))?;
    store.create_session(&session("mid", Some("root")))?;
    store.create_session(&session("tip", Some("mid")))?;
    store.create_session(&session("fork", Some("tip")))?;
    store.stop_session(&id("root"), "compression")?;
    store.stop_session(&id("mid"), "compression")?;

    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("tip"))
    );
    Ok(())
}

#[test]
fn continuation_tip_prefers_compression_child_and_continues_its_chain() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("root", None))?;
    store.create_session(&session("continued", Some("root")))?;
    store.create_session(&session("tip", Some("continued")))?;
    store.create_session(&session("newer-open", Some("root")))?;
    store.stop_session(&id("root"), "compression")?;
    store.stop_session(&id("continued"), "compression")?;
    raw(&database, |connection| {
        connection.execute(
            "UPDATE sessions SET updated_at = '2099-01-01T00:00:00Z'
             WHERE id = 'newer-open'",
            [],
        )?;
        Ok(())
    })?;

    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("tip"))
    );
    Ok(())
}

#[test]
fn continuation_tip_prefers_older_open_child_over_other_stop() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("root", None))?;
    store.create_session(&session("open", Some("root")))?;
    store.create_session(&session("stopped", Some("root")))?;
    store.stop_session(&id("root"), "compression")?;
    store.stop_session(&id("stopped"), "user_stop")?;
    raw(&database, |connection| {
        connection.execute_batch(
            "UPDATE sessions SET updated_at = '2000-01-01T00:00:00Z' WHERE id = 'open';
             UPDATE sessions SET updated_at = '2099-01-01T00:00:00Z' WHERE id = 'stopped';",
        )?;
        Ok(())
    })?;

    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("open"))
    );
    Ok(())
}

#[test]
fn continuation_tip_breaks_equal_priority_ties_in_stored_order() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("root", None))?;
    for child in ["newest-updated", "newest-created", "last-row"] {
        store.create_session(&session(child, Some("root")))?;
    }
    store.stop_session(&id("root"), "compression")?;
    raw(&database, |connection| {
        connection.execute_batch(
            "UPDATE sessions SET updated_at = '2026-03-01T00:00:00Z',
                created_at = '2020-01-01T00:00:00Z' WHERE id = 'newest-updated';
             UPDATE sessions SET updated_at = '2026-01-01T00:00:00Z',
                created_at = '2026-02-01T00:00:00Z' WHERE id = 'newest-created';
             UPDATE sessions SET updated_at = '2026-01-01T00:00:00Z',
                created_at = '2026-01-01T00:00:00Z' WHERE id = 'last-row';",
        )?;
        Ok(())
    })?;
    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("newest-updated"))
    );

    raw(&database, |connection| {
        connection.execute(
            "UPDATE sessions SET updated_at = '2026-01-01T00:00:00Z'
             WHERE id = 'newest-updated'",
            [],
        )?;
        Ok(())
    })?;
    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("newest-created"))
    );

    raw(&database, |connection| {
        connection.execute(
            "UPDATE sessions SET created_at = '2026-02-01T00:00:00Z' WHERE id = 'last-row'",
            [],
        )?;
        Ok(())
    })?;
    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("last-row"))
    );
    Ok(())
}

#[test]
fn continuation_tip_excludes_worker_children() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("root", None))?;
    let workers = [
        ("tool-child", " Tool "),
        ("subagent-child", " SUBAGENT "),
        ("kanban-child", "kanban"),
        ("oneshot-child", " OnEsHoT "),
    ];
    for (child, platform) in workers {
        store.create_session(&session_on_platform(child, "root", platform))?;
    }
    store.stop_session(&id("root"), "compression")?;
    assert_eq!(store.compression_continuation_tip(&id("root"))?, None);

    store.create_session(&session("cli-child", Some("root")))?;
    assert_eq!(
        store.compression_continuation_tip(&id("root"))?,
        Some(id("cli-child"))
    );
    Ok(())
}

#[test]
fn continuation_tip_fails_closed_on_self_and_two_node_cycles() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("self-cycle", None))?;
    store.stop_session(&id("self-cycle"), "compression")?;
    store.create_session(&session("a", None))?;
    store.create_session(&session("b", Some("a")))?;
    store.stop_session(&id("a"), "compression")?;
    store.stop_session(&id("b"), "compression")?;
    raw(&database, |connection| {
        connection.execute(
            "UPDATE sessions SET parent_session_id = 'self-cycle' WHERE id = 'self-cycle'",
            [],
        )?;
        connection.execute(
            "UPDATE sessions SET parent_session_id = 'b' WHERE id = 'a'",
            [],
        )?;
        Ok(())
    })?;

    assert_storage_lineage_error(&store.compression_continuation_tip(&id("self-cycle")));
    assert_storage_lineage_error(&store.compression_continuation_tip(&id("a")));
    Ok(())
}

#[test]
fn continuation_tip_fails_closed_at_stored_lineage_limit() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let mut parent = "lineage-0".to_owned();
    store.create_session(&session(&parent, None))?;
    for index in 1..MAX_SESSION_LINEAGE_IDS {
        let child = format!("lineage-{index}");
        store.create_session(&session(&child, Some(&parent)))?;
        store.stop_session(&id(&parent), "compression")?;
        parent = child;
    }

    assert_storage_lineage_error(&store.compression_continuation_tip(&id("lineage-0")));
    Ok(())
}

#[test]
fn reopen_clears_orphan_and_ignores_only_worker_children() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("orphan", None))?;
    store.stop_session(&id("orphan"), "compression")?;
    assert!(store.reopen_orphaned_compression_session(&id("orphan"))?);
    assert_eq!(stop_reason(&store, &id("orphan"))?, None);
    assert!(!store.reopen_orphaned_compression_session(&id("orphan"))?);

    store.create_session(&session("workers", None))?;
    for (child, platform) in [
        ("tool", "tool"),
        ("subagent", "subagent"),
        ("kanban", "kanban"),
        ("oneshot", "oneshot"),
    ] {
        store.create_session(&session_on_platform(child, "workers", platform))?;
    }
    store.stop_session(&id("workers"), "compression")?;
    assert!(store.reopen_orphaned_compression_session(&id("workers"))?);
    Ok(())
}

#[test]
fn reopen_reclaims_expired_compression_lease() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("expired", None))?;
    store.stop_session(&id("expired"), "compression")?;
    raw(&database, |connection| {
        connection.execute(
            "INSERT INTO session_compression_locks
                (session_id, holder, acquired_at, expires_at)
             VALUES ('expired', 'old-holder', '2026-01-01T00:00:00Z', 0)",
            [],
        )?;
        Ok(())
    })?;

    assert!(store.reopen_orphaned_compression_session(&id("expired"))?);
    assert_eq!(
        raw_count(
            &database,
            "SELECT COUNT(*) FROM session_compression_locks WHERE session_id = ?1",
            "expired",
        )?,
        0
    );
    assert_eq!(stop_reason(&store, &id("expired"))?, None);
    Ok(())
}

#[test]
fn reopen_keeps_live_compression_lease_and_stop() -> HermesResult<()> {
    let (_directory, database, store) = fixture()?;
    store.create_session(&session("live", None))?;
    store.stop_session(&id("live"), "compression")?;
    raw(&database, |connection| {
        connection.execute(
            "INSERT INTO session_compression_locks
                (session_id, holder, acquired_at, expires_at)
             VALUES ('live', 'live-holder', '2026-01-01T00:00:00Z', ?1)",
            params![i64::MAX],
        )?;
        Ok(())
    })?;

    assert!(!store.reopen_orphaned_compression_session(&id("live"))?);
    assert_eq!(
        raw_count(
            &database,
            "SELECT COUNT(*) FROM session_compression_locks WHERE session_id = ?1",
            "live",
        )?,
        1
    );
    assert_eq!(
        stop_reason(&store, &id("live"))?,
        Some("compression".to_owned())
    );
    Ok(())
}

#[test]
fn reopen_keeps_parent_closed_for_empty_non_worker_child() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("parent", None))?;
    store.create_session(&session("empty-child", Some("parent")))?;
    store.stop_session(&id("parent"), "compression")?;

    assert!(!store.reopen_orphaned_compression_session(&id("parent"))?);
    assert_eq!(
        stop_reason(&store, &id("parent"))?,
        Some("compression".to_owned())
    );
    Ok(())
}

#[test]
fn reopen_ignores_missing_open_and_non_compression_sessions() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("open", None))?;
    store.create_session(&session("user", None))?;
    store.stop_session(&id("user"), "user_stop")?;

    assert!(!store.reopen_orphaned_compression_session(&id("missing"))?);
    assert!(!store.reopen_orphaned_compression_session(&id("open"))?);
    assert!(!store.reopen_orphaned_compression_session(&id("user"))?);
    assert_eq!(
        stop_reason(&store, &id("user"))?,
        Some("user_stop".to_owned())
    );
    Ok(())
}

#[test]
fn compression_closed_session_rejects_every_write_even_with_live_lease() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("closed", None))?;
    let mut existing = Message::user("original");
    existing.uid = Some("uid-existing".to_owned());
    store.append_message(&id("closed"), &existing)?;
    assert!(store.try_acquire_compression_lock(&id("closed"), "holder", 60)?);
    let watermark = store.active_transcript_watermark(&id("closed"))?;
    store.stop_session(&id("closed"), "compression")?;
    let original = store.load_messages(&id("closed"))?;
    let replacement = [Message::user("replacement")];
    let mut overwrite_existing = Message::user("overwritten");
    overwrite_existing.uid = Some("uid-existing".to_owned());

    assert_conflict(&store.append_message(&id("closed"), &Message::user("blocked")));
    assert_conflict(&store.append_message_once(&id("closed"), &overwrite_existing));
    assert_conflict(&store.prepend_system_prompt_if_missing(
        &id("closed"),
        &Message::system("sys"),
        "note",
    ));
    assert_conflict(&store.replace_messages_compressed(&id("closed"), &replacement, "note"));
    assert_conflict(&store.replace_messages_compressed_if_unchanged(
        &id("closed"),
        &original,
        &replacement,
        "note",
    ));
    assert_conflict(&store.replace_messages_in_place_compressed(
        &id("closed"),
        &replacement,
        &[],
        watermark,
        "holder",
        "note",
    ));
    assert_eq!(store.load_messages(&id("closed"))?, original);
    assert_eq!(
        store.compression_lock_holder(&id("closed"))?.as_deref(),
        Some("holder")
    );
    Ok(())
}

#[test]
fn reopened_orphan_accepts_appends_and_both_compaction_forms() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("reopened", None))?;
    store.append_message(&id("reopened"), &Message::user("original"))?;
    store.stop_session(&id("reopened"), "compression")?;
    assert!(store.reopen_orphaned_compression_session(&id("reopened"))?);

    store.append_message(&id("reopened"), &Message::user("after-reopen"))?;
    store.replace_messages_compressed(&id("reopened"), &[Message::user("compressed")], "note")?;
    assert!(store.try_acquire_compression_lock(&id("reopened"), "holder", 60)?);
    let watermark = store.active_transcript_watermark(&id("reopened"))?;
    let outcome = store.replace_messages_in_place_compressed(
        &id("reopened"),
        &[Message::assistant("summary", None, Vec::new())],
        &[],
        watermark,
        "holder",
        "note",
    )?;
    assert_eq!(outcome.archived_rows, 1);
    assert_eq!(store.load_messages(&id("reopened"))?.len(), 1);
    Ok(())
}

#[test]
fn non_compression_stop_does_not_trigger_write_fence() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("user-stopped", None))?;
    store.stop_session(&id("user-stopped"), "user_stop")?;
    store.append_message(&id("user-stopped"), &Message::user("allowed"))?;
    let current = store.load_messages(&id("user-stopped"))?;
    assert!(store.replace_messages_compressed_if_unchanged(
        &id("user-stopped"),
        &current,
        &[Message::user("compressed")],
        "note",
    )?);

    assert!(store.try_acquire_compression_lock(&id("user-stopped"), "holder", 60)?);
    let watermark = store.active_transcript_watermark(&id("user-stopped"))?;
    store.replace_messages_in_place_compressed(
        &id("user-stopped"),
        &[Message::assistant("summary", None, Vec::new())],
        &[],
        watermark,
        "holder",
        "note",
    )?;
    assert_eq!(
        stop_reason(&store, &id("user-stopped"))?,
        Some("user_stop".to_owned())
    );
    Ok(())
}
