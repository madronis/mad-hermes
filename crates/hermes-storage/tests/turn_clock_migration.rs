#![forbid(unsafe_code)]

//! Turn clock schema migration, backup, and restore contracts.

use std::path::Path;

use hermes_core::{HermesError, HermesResult, SessionId, SessionMetadata, TokenUsage};
use hermes_storage::{SCHEMA_VERSION, StateStore};
use rusqlite::{Connection, params};
use tempfile::tempdir;
use time::OffsetDateTime;

#[allow(clippy::needless_pass_by_value)]
fn storage_error(error: rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

fn open_raw(database: &Path) -> HermesResult<Connection> {
    Connection::open(database).map_err(storage_error)
}

fn session_metadata(id: &str) -> SessionMetadata {
    let now = OffsetDateTime::now_utc();
    SessionMetadata {
        id: SessionId(id.to_owned()),
        title: format!("Session {id}"),
        platform: "cli".to_owned(),
        provider: "fixture".to_owned(),
        model: "fixture".to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

fn current_schema_version(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
            row.get(0)
        })
        .map_err(storage_error)
}

fn schema_version_row_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0))
        .map_err(storage_error)
}

fn turn_clock_column_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('sessions')
             WHERE name = 'turn_started_at'",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)
}

fn turn_clock_generation_column_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('sessions')
             WHERE name = 'turn_clock_generation'",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)
}

fn turn_clock_index_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master
             WHERE type = 'index' AND tbl_name = 'sessions'
               AND COALESCE(sql, '') LIKE '%turn_started_at%'",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)
}

fn downgrade_to_v22(database: &Path) -> HermesResult<()> {
    let connection = open_raw(database)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN turn_started_at", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN turn_clock_generation", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN title_source", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN hidden", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN lineage_kind", [])
        .map_err(storage_error)?;
    connection
        .execute("DELETE FROM schema_version WHERE version >= 23", [])
        .map_err(storage_error)?;
    Ok(())
}

fn downgrade_to_v24(database: &Path) -> HermesResult<()> {
    let connection = open_raw(database)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN title_source", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN hidden", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN lineage_kind", [])
        .map_err(storage_error)?;
    connection
        .execute("DELETE FROM schema_version WHERE version >= 25", [])
        .map_err(storage_error)?;
    Ok(())
}

fn downgrade_to_v25(database: &Path) -> HermesResult<()> {
    let connection = open_raw(database)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN title_source", [])
        .map_err(storage_error)?;
    connection
        .execute("ALTER TABLE sessions DROP COLUMN hidden", [])
        .map_err(storage_error)?;
    connection
        .execute("DELETE FROM schema_version WHERE version >= 26", [])
        .map_err(storage_error)?;
    Ok(())
}

fn lineage_kind_column_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('sessions')
             WHERE name = 'lineage_kind'",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)
}

fn title_source_column_count(connection: &Connection) -> HermesResult<i64> {
    connection
        .query_row(
            "SELECT COUNT(*) FROM pragma_table_info('sessions')
             WHERE name = 'title_source'",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)
}

#[test]
fn v22_database_upgrades_once_and_existing_sessions_read_null() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v22-session"))?;
    }
    downgrade_to_v22(&database)?;
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, 22);
        assert_eq!(turn_clock_column_count(&connection)?, 0);
        assert_eq!(turn_clock_generation_column_count(&connection)?, 0);
        assert_eq!(title_source_column_count(&connection)?, 0);
    }

    assert_eq!(SCHEMA_VERSION, 27);
    let session_id = SessionId("v22-session".to_owned());
    {
        let store = StateStore::open(&database)?;
        let migrated = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(migrated.turn_started_at, None);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
    }
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
        assert_eq!(turn_clock_column_count(&connection)?, 1);
        assert_eq!(turn_clock_generation_column_count(&connection)?, 1);
        assert_eq!(turn_clock_index_count(&connection)?, 0);
        assert_eq!(title_source_column_count(&connection)?, 1);
        let generation: i64 = connection
            .query_row(
                "SELECT turn_clock_generation FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(generation, 0);
    }

    let reopened = StateStore::open(&database)?;
    assert_eq!(reopened.session_turn_started_at(&session_id)?, None);
    let existing = reopened
        .get_session(&session_id)?
        .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
    assert_eq!(existing.turn_started_at, None);
    drop(reopened);

    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(turn_clock_column_count(&connection)?, 1);
    assert_eq!(turn_clock_index_count(&connection)?, 0);
    assert_eq!(schema_version_row_count(&connection)?, SCHEMA_VERSION);
    Ok(())
}

#[test]
fn fresh_database_has_turn_started_at() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("fresh.db");
    let session_id = SessionId("fresh-turn-clock".to_owned());
    {
        let store = StateStore::open(&database)?;
        assert_eq!(SCHEMA_VERSION, 27);
        store.create_session(&session_metadata("fresh-turn-clock"))?;
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        let stored = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(stored.turn_started_at, None);
    }

    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(turn_clock_column_count(&connection)?, 1);
    assert_eq!(turn_clock_generation_column_count(&connection)?, 1);
    assert_eq!(lineage_kind_column_count(&connection)?, 1);
    assert_eq!(title_source_column_count(&connection)?, 1);
    assert_eq!(turn_clock_index_count(&connection)?, 0);
    let stored: Option<f64> = connection
        .query_row(
            "SELECT turn_started_at FROM sessions WHERE id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .map_err(storage_error)?;
    assert_eq!(stored, None);
    let generation: i64 = connection
        .query_row(
            "SELECT turn_clock_generation FROM sessions WHERE id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .map_err(storage_error)?;
    assert_eq!(generation, 0);
    Ok(())
}

#[test]
fn v24_database_upgrades_idempotently_and_adds_the_lineage_kind_column() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v24-session"))?;
    }
    downgrade_to_v24(&database)?;
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, 24);
        assert_eq!(lineage_kind_column_count(&connection)?, 0);
    }

    assert_eq!(SCHEMA_VERSION, 27);
    let session_id = SessionId("v24-session".to_owned());
    {
        let store = StateStore::open(&database)?;
        let migrated = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(migrated.parent_session_id, None);
    }
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
        assert_eq!(lineage_kind_column_count(&connection)?, 1);
        let lineage: Option<String> = connection
            .query_row(
                "SELECT lineage_kind FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(lineage, None);
    }

    // Reopening keeps the migration idempotent: the column stays single and
    // exactly one schema version row exists per applied version.
    let reopened = StateStore::open(&database)?;
    drop(reopened);
    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(lineage_kind_column_count(&connection)?, 1);
    assert_eq!(schema_version_row_count(&connection)?, SCHEMA_VERSION);
    Ok(())
}

#[test]
fn v24_database_with_an_existing_lineage_kind_column_upgrades_cleanly() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v24-preexisting-column"))?;
    }
    // Simulate an interrupted upgrade: the V25 column is already present,
    // but the V25 schema version row was never stamped.
    {
        let connection = open_raw(&database)?;
        connection
            .execute("DELETE FROM schema_version WHERE version >= 25", [])
            .map_err(storage_error)?;
        assert_eq!(current_schema_version(&connection)?, 24);
        assert_eq!(lineage_kind_column_count(&connection)?, 1);
    }

    // The V25 migration upgrades this V24 database cleanly without error:
    // the presence check skips the ALTER instead of failing on a duplicate
    // column, and the version row is stamped exactly once.
    assert_eq!(SCHEMA_VERSION, 27);
    let session_id = SessionId("v24-preexisting-column".to_owned());
    {
        let store = StateStore::open(&database)?;
        let migrated = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(migrated.parent_session_id, None);
    }
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
        assert_eq!(lineage_kind_column_count(&connection)?, 1);
        let lineage: Option<String> = connection
            .query_row(
                "SELECT lineage_kind FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(lineage, None);
    }

    // Reopening keeps the upgrade idempotent: the column stays single and
    // exactly one schema version row exists per applied version.
    let reopened = StateStore::open(&database)?;
    drop(reopened);
    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(lineage_kind_column_count(&connection)?, 1);
    assert_eq!(title_source_column_count(&connection)?, 1);
    assert_eq!(schema_version_row_count(&connection)?, SCHEMA_VERSION);
    Ok(())
}

#[test]
fn v25_database_upgrades_idempotently_and_adds_the_title_source_column() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v25-session"))?;
    }
    downgrade_to_v25(&database)?;
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, 25);
        assert_eq!(title_source_column_count(&connection)?, 0);
    }

    assert_eq!(SCHEMA_VERSION, 27);
    let session_id = SessionId("v25-session".to_owned());
    {
        let store = StateStore::open(&database)?;
        let migrated = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(migrated.parent_session_id, None);
        assert_eq!(store.get_title_source(&session_id)?, None);
    }
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
        assert_eq!(title_source_column_count(&connection)?, 1);
        let title_source: Option<String> = connection
            .query_row(
                "SELECT title_source FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(title_source, None);
    }

    // Reopening keeps the migration idempotent: the column stays single and
    // exactly one schema version row exists per applied version.
    let reopened = StateStore::open(&database)?;
    drop(reopened);
    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(title_source_column_count(&connection)?, 1);
    assert_eq!(schema_version_row_count(&connection)?, SCHEMA_VERSION);
    Ok(())
}

#[test]
fn v25_database_with_an_existing_title_source_column_upgrades_cleanly() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("state.db");
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v25-preexisting-column"))?;
    }
    // Simulate an interrupted upgrade: the V26 column is already present,
    // but the V26 schema version row was never stamped.
    {
        let connection = open_raw(&database)?;
        connection
            .execute("DELETE FROM schema_version WHERE version >= 26", [])
            .map_err(storage_error)?;
        assert_eq!(current_schema_version(&connection)?, 25);
        assert_eq!(title_source_column_count(&connection)?, 1);
    }

    // The V26 migration upgrades this V25 database cleanly without error:
    // the presence check skips the ALTER instead of failing on a duplicate
    // column, and the version row is stamped exactly once.
    assert_eq!(SCHEMA_VERSION, 27);
    let session_id = SessionId("v25-preexisting-column".to_owned());
    {
        let store = StateStore::open(&database)?;
        let migrated = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(migrated.parent_session_id, None);
        assert_eq!(store.get_title_source(&session_id)?, None);
    }
    {
        let connection = open_raw(&database)?;
        assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
        assert_eq!(title_source_column_count(&connection)?, 1);
        let title_source: Option<String> = connection
            .query_row(
                "SELECT title_source FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(title_source, None);
    }

    let reopened = StateStore::open(&database)?;
    drop(reopened);
    let connection = open_raw(&database)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(title_source_column_count(&connection)?, 1);
    assert_eq!(schema_version_row_count(&connection)?, SCHEMA_VERSION);
    Ok(())
}

#[test]
fn backup_roundtrip_preserves_turn_started_at() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("live.db");
    let backup = directory.path().join("backup.db");
    let session_id = SessionId("backup-turn-clock".to_owned());
    let start = 1_700_123_456.5;
    let lease = {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("backup-turn-clock"))?;
        let lease = store.set_turn_started_at(&session_id, start)?;
        assert_eq!(lease.started_at().to_bits(), start.to_bits());
        store.backup_to(&backup)?;
        lease
    };

    let restored = StateStore::open(&backup)?;
    assert_eq!(restored.session_turn_started_at(&session_id)?, Some(start));
    let metadata = restored
        .get_session(&session_id)?
        .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
    assert_eq!(metadata.turn_started_at, Some(start));
    let adopted = restored.adopt_turn_started_at(&session_id, lease.started_at())?;
    assert_eq!(adopted.session_id(), &session_id);
    assert_eq!(adopted.started_at().to_bits(), start.to_bits());
    // The restored generation counter survives the backup, so the adopted
    // lease still owns the clock and can clear it.
    assert!(restored.clear_turn_started_at(&adopted)?);
    assert_eq!(restored.session_turn_started_at(&session_id)?, None);
    Ok(())
}

#[test]
fn restoring_a_v22_backup_adds_the_column_without_backfill() -> HermesResult<()> {
    let directory = tempdir()?;
    let database = directory.path().join("live.db");
    let backup = directory.path().join("v22-backup.db");
    let session_id = SessionId("v22-backup-session".to_owned());
    {
        let store = StateStore::open(&database)?;
        store.create_session(&session_metadata("v22-backup-session"))?;
        let start = 1_700_999_000.0;
        let lease = store.set_turn_started_at(&session_id, start)?;
        assert_eq!(lease.started_at().to_bits(), start.to_bits());
        store.backup_to(&backup)?;
    }
    downgrade_to_v22(&backup)?;
    {
        let connection = open_raw(&backup)?;
        assert_eq!(current_schema_version(&connection)?, 22);
        assert_eq!(turn_clock_column_count(&connection)?, 0);
        assert_eq!(turn_clock_generation_column_count(&connection)?, 0);
    }

    let restored = StateStore::open(&backup)?;
    let stored = restored
        .get_session(&session_id)?
        .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
    assert_eq!(stored.turn_started_at, None);
    assert_eq!(restored.session_turn_started_at(&session_id)?, None);
    drop(restored);

    let connection = open_raw(&backup)?;
    assert_eq!(current_schema_version(&connection)?, SCHEMA_VERSION);
    assert_eq!(turn_clock_column_count(&connection)?, 1);
    assert_eq!(turn_clock_generation_column_count(&connection)?, 1);
    let turn_started_at: Option<f64> = connection
        .query_row(
            "SELECT turn_started_at FROM sessions WHERE id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .map_err(storage_error)?;
    assert_eq!(turn_started_at, None);
    Ok(())
}
