//! `hermes-storage`: a transactional SQLite state engine for Hermes Agent.
//!
//! The crate owns persistent sessions, transcripts, full-text search indexes,
//! compression audit records, durable memories, and cron schedules. Access is
//! serialized through [`StateStore`], which is `Send + Sync` and safe to share
//! across the TUI, gateway, and scheduler tasks.

#![forbid(unsafe_code)]

pub mod chat_routing;
pub mod compaction_phase2_pr_b;
pub mod compaction_resume_and_branch_thinking_parity;
pub mod coordination;
pub mod history_identity;
pub mod lineage_tail;
pub mod local_chat_delete_lineage;
pub mod models;
pub mod reactions;
pub mod saved_results;
pub mod schema;
pub mod store;
pub mod worker_exec_id_and_store_identity_parity;

pub use chat_routing::{
    InMemoryRoutingRepository, RoutingSessionRow, init_routing_schema, insert_routing_session,
    session_for_origin_on,
};
pub use coordination::{
    DELEGATION_FAILED_LIMIT, DELEGATION_FAILURE_STATUSES, DELEGATION_FAILURE_WINDOW_SECONDS,
    DELEGATION_OUTCOME_ROW_LIMIT, DELEGATION_TASK_FIELDS, DelegationCompletion, DelegationDelivery,
    DelegationDispatch, DelegationOutcome, DelegationOutcomePage, DelegationSelectors,
    FailedDelegation, FinishedDelegationRow, FinishedDelegationTask, InflightDelegationRow,
    MAX_DELEGATION_ID_BYTES, MAX_SESSION_LINEAGE_IDS, delegation_call_key,
    delegation_outcomes_from_rows, failed_delegations_from_rows, finished_delegation_tasks,
    missing_task_indexes, running_task_indexes, sanitize_delegation_task, task_indexes_for,
    uncut_finished_calls,
};
pub use history_identity::{
    CopyIdentity, DisplayDigest, HistoryCopy, HistoryCopyState, HistoryResolution, resolve_history,
    resolve_history_with_lineage, visible_history_ids,
};
pub use models::{
    AnchoredView, AnchoredWindow, CANONICAL_BOT_CHAT_TITLE, CompressionRecord, CronJobRecord,
    CronRunRecord, MemoryEntry, MemoryScope, MessageEnds, MessagePage, RowVisibility, SearchHit,
    SearchSort, SenderScope, SessionOrigin, SessionStop, SteerEvidence, StoredMessage,
    StoredResponse, TitleSource, ToolPin, ToolSnapshotPin,
};
pub use reactions::{
    MessageReaction, REACTIONS_METADATA_KEY, UnseenReaction, decode_display_metadata,
    preserve_stored_reactions, reaction_list_from_meta, reaction_list_from_raw,
};
pub use schema::{HERMES_RUST_APPLICATION_ID, SCHEMA_VERSION};
pub use store::{
    AppendOnceOutcome, ConversationRevision, CronUnreachableRetryRecord,
    DEFAULT_COMPRESSION_LOCK_TTL_SECS, DetachedStoreOutcome, InPlaceCompactionOutcome,
    LOCAL_OWNER_PREFIX, LOCAL_SESSION_SOURCES, LostTurnAdmissionRecord, LostTurnAdmissionState,
    MAX_COMPRESSION_LOCK_HOLDER_BYTES, MAX_WEBHOOK_REPLY_BYTES, REFUSED_ASK_DISPLAY_KIND,
    RemovedMessageRow, RetryTakeback, StateStore, StoredLostTurnAdmissionRow, TranscriptView,
    TurnClockLease, WebhookEventClaim, WebhookEventStatus, is_refused_ask_row,
    is_valid_display_cursor,
};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use hermes_core::{
        HermesError, Message, Role, SessionId, SessionMetadata, TokenUsage, ToolCall,
    };
    use rusqlite::Connection;
    use tempfile::tempdir;
    use time::format_description::well_known::Rfc3339;
    use time::{Duration, OffsetDateTime};

    use super::*;

    fn test_result<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
        match result {
            Ok(value) => value,
            Err(error) => panic!("test operation failed: {error:?}"),
        }
    }

    fn test_session(id: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "cli".to_owned(),
            provider: "test-provider".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn test_job(id: &str) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: "Morning brief".to_owned(),
            schedule: "0 8 * * *".to_owned(),
            prompt: "Summarize overnight events.".to_owned(),
            platform: "telegram".to_owned(),
            target: Some("chat-42".to_owned()),
            enabled: true,
            next_run_at: Some(OffsetDateTime::now_utc() + Duration::hours(1)),
            last_run_at: None,
            last_status: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    fn explain_query_plan(connection: &Connection, sql: &str) -> Vec<String> {
        let explain = format!("EXPLAIN QUERY PLAN {sql}");
        let mut statement = connection.prepare(&explain).unwrap();
        let rows = statement
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap();
        rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
    }

    fn query_strings(connection: &Connection, sql: &str) -> Vec<String> {
        let mut statement = connection.prepare(sql).unwrap();
        let rows = statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap();
        rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
    }

    fn max_schema_version(connection: &Connection) -> i64 {
        connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get::<_, i64>(0)
            })
            .unwrap()
    }

    #[test]
    fn crate_version_and_shared_state_store_contract() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_ne!(CRATE_VERSION, "");
        assert_send_sync::<StateStore>();
    }

    #[test]
    fn open_creates_parent_and_enables_wal_and_full_synchronous() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("nested/state.db");
        let store = StateStore::open(&database).unwrap();
        assert_eq!(store.synchronous_mode().unwrap(), 2);
        store.create_session(&test_session("wal-session")).unwrap();
        drop(store);

        let reopened = StateStore::open(&database).unwrap();
        assert_eq!(reopened.synchronous_mode().unwrap(), 2);
        drop(reopened);

        assert!(database.is_file());
        let connection = Connection::open(&database).unwrap();
        let mode: String = connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn opening_existing_database_is_idempotent() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        {
            let store = StateStore::open(&database).unwrap();
            store.create_session(&test_session("reopen")).unwrap();
        }
        {
            let store = StateStore::open(&database).unwrap();
            let session = store
                .get_session(&SessionId("reopen".to_owned()))
                .unwrap()
                .unwrap();
            assert_eq!(session.title, "Session reopen");
        }
        let connection = Connection::open(&database).unwrap();
        let versions: i64 = connection
            .query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(versions, SCHEMA_VERSION);
    }

    #[cfg(unix)]
    #[test]
    fn newly_created_database_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let database = directory.path().join("private.db");
        let store = StateStore::open(&database).unwrap();
        drop(store);
        let mode = std::fs::metadata(&database).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[test]
    fn session_crud_and_rename_roundtrip() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("crud");
        store.create_session(&session).unwrap();
        assert_eq!(
            store
                .get_session(&SessionId("crud".to_owned()))
                .unwrap()
                .unwrap(),
            session
        );
        assert!(
            store
                .rename_session(&SessionId("crud".to_owned()), "Renamed")
                .unwrap()
        );
        assert_eq!(
            store
                .get_session(&SessionId("crud".to_owned()))
                .unwrap()
                .unwrap()
                .title,
            "Renamed"
        );
        assert!(store.delete_session(&SessionId("crud".to_owned())).unwrap());
        assert!(
            store
                .get_session(&SessionId("crud".to_owned()))
                .unwrap()
                .is_none()
        );
        assert!(!store.delete_session(&SessionId("crud".to_owned())).unwrap());
        assert!(
            !store
                .rename_session(&SessionId("missing".to_owned()), "No")
                .unwrap()
        );
    }

    #[test]
    fn session_tool_pin_round_trip_preserves_memory_provider_ownership() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        let store = StateStore::open(&database).unwrap();
        let session_id = SessionId("tool-pin".to_owned());
        store
            .create_session(&test_session(session_id.as_str()))
            .unwrap();
        let pin = ToolPin::Snapshot(ToolSnapshotPin {
            version: "build-a".to_owned(),
            tools: vec![serde_json::json!({
                "name": "mem_recall",
                "description": "Recall memory",
                "parameters": {"type": "object"}
            })],
            delegation_backend: Some("local".to_owned()),
            memory_provider_tool_names: Some(vec!["mem_recall".to_owned()]),
            owed_output_schema: None,
        });
        assert!(store.set_session_tool_pin(&session_id, Some(&pin)).unwrap());
        assert_eq!(
            store.get_session_tool_pin(&session_id).unwrap(),
            Some(pin.clone())
        );
        drop(store);

        let reopened = StateStore::open(&database).unwrap();
        assert_eq!(
            reopened.get_session_tool_pin(&session_id).unwrap(),
            Some(pin)
        );
        assert!(reopened.set_session_tool_pin(&session_id, None).unwrap());
        assert_eq!(reopened.get_session_tool_pin(&session_id).unwrap(), None);
        assert!(
            !reopened
                .set_session_tool_pin(&SessionId("missing".to_owned()), None)
                .unwrap()
        );
    }

    #[test]
    fn failed_durable_row_reads_are_errors_not_missing_rows() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        let store = StateStore::open(&database).unwrap();
        store.create_session(&test_session("broken")).unwrap();
        store.upsert_cron_job(&test_job("broken-job")).unwrap();
        let connection = Connection::open(&database).unwrap();
        connection
            .execute(
                "UPDATE sessions SET created_at = 'not-a-timestamp' WHERE id = 'broken'",
                [],
            )
            .unwrap();
        connection
            .execute(
                "UPDATE cron_jobs SET created_at = 'not-a-timestamp' WHERE id = 'broken-job'",
                [],
            )
            .unwrap();

        assert!(matches!(
            store.get_session(&SessionId("broken".to_owned())),
            Err(hermes_core::HermesError::Storage(_))
        ));
        assert!(matches!(
            store.get_cron_job("broken-job"),
            Err(hermes_core::HermesError::Storage(_))
        ));
        assert!(matches!(
            store.get_session(&SessionId("missing".to_owned())),
            Ok(None)
        ));
        assert!(matches!(store.get_cron_job("missing-job"), Ok(None)));
    }

    #[test]
    fn duplicate_session_creation_is_rejected() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("duplicate");
        store.create_session(&session).unwrap();
        assert!(store.create_session(&session).is_err());
    }

    #[test]
    fn session_usage_update_roundtrips() {
        let store = StateStore::open_in_memory().unwrap();
        store.create_session(&test_session("usage")).unwrap();
        let usage = TokenUsage {
            input_tokens: 101,
            output_tokens: 202,
            cache_read_tokens: 303,
            cache_write_tokens: 404,
            reasoning_tokens: 505,
        };
        store
            .update_session_usage(&SessionId("usage".to_owned()), usage, 9)
            .unwrap();
        let stored = store
            .get_session(&SessionId("usage".to_owned()))
            .unwrap()
            .unwrap();
        assert_eq!(stored.usage, usage);
        assert_eq!(stored.message_count, 9);
        let missing = SessionId("missing".to_owned());
        store.update_session_usage(&missing, usage, 0).unwrap();
        let created = store.get_session(&missing).unwrap().unwrap();
        assert_eq!(created.usage, usage);
        assert_eq!(created.platform, "unknown");
    }

    #[test]
    fn session_usage_update_with_seed_creates_real_metadata() {
        let store = StateStore::open_in_memory().unwrap();
        store.create_session(&test_session("seed-parent")).unwrap();
        let mut seed = test_session("seeded-usage");
        seed.title = "Seeded usage".to_owned();
        seed.platform = "websocket".to_owned();
        seed.provider = "provider-a".to_owned();
        seed.model = "route-a".to_owned();
        seed.cwd = "/srv/session".to_owned();
        seed.parent_session_id = Some(SessionId("seed-parent".to_owned()));
        seed.created_at = OffsetDateTime::UNIX_EPOCH + Duration::seconds(123);
        let usage = TokenUsage {
            input_tokens: 11,
            output_tokens: 12,
            cache_read_tokens: 13,
            cache_write_tokens: 14,
            reasoning_tokens: 15,
        };

        store
            .update_session_usage_with_seed(&seed, usage, 16)
            .unwrap();

        let stored = store.get_session(&seed.id).unwrap().unwrap();
        assert_eq!(stored.title, seed.title);
        assert_eq!(stored.platform, seed.platform);
        assert_eq!(stored.provider, seed.provider);
        assert_eq!(stored.model, seed.model);
        assert_eq!(stored.cwd, seed.cwd);
        assert_eq!(stored.parent_session_id, seed.parent_session_id);
        assert_eq!(stored.created_at, seed.created_at);
        assert_eq!(stored.usage, usage);
        assert_eq!(stored.message_count, 16);
    }

    #[test]
    fn session_usage_update_rolls_back_missing_session_when_counter_write_fails() {
        let store = StateStore::open_in_memory().unwrap();
        let id = SessionId("acct-new".to_owned());
        let seed = test_session(id.as_str());
        let usage = TokenUsage {
            input_tokens: 7,
            output_tokens: 1,
            ..TokenUsage::default()
        };
        {
            let connection = store.lock().unwrap();
            connection
                .execute_batch(
                    "CREATE TRIGGER plant_usage_failure BEFORE UPDATE OF input_tokens ON sessions \
                     BEGIN SELECT RAISE(ABORT, 'planted'); END;",
                )
                .unwrap();
        }
        assert!(
            store
                .update_session_usage_with_seed(&seed, usage, 1)
                .is_err()
        );
        assert!(
            store.get_session(&id).unwrap().is_none(),
            "a failed counter write must not leave a phantom session row"
        );
        {
            let connection = store.lock().unwrap();
            connection
                .execute_batch("DROP TRIGGER plant_usage_failure;")
                .unwrap();
        }
        store
            .update_session_usage_with_seed(&seed, usage, 1)
            .unwrap();
        let stored = store.get_session(&id).unwrap().unwrap();
        assert_eq!(stored.platform, seed.platform);
        assert_eq!(stored.provider, seed.provider);
        assert_eq!(stored.model, seed.model);
        assert_eq!(stored.usage, usage);
        assert_eq!(stored.message_count, 1);
    }

    #[test]
    fn existing_session_usage_never_recreates_a_deleted_session() {
        let store = StateStore::open_in_memory().unwrap();
        let existing = test_session("existing-usage");
        let deleted = test_session("deleted-usage");
        store.create_session(&existing).unwrap();
        store.create_session(&deleted).unwrap();
        store.delete_session(&deleted.id).unwrap();
        let usage = TokenUsage {
            input_tokens: 21,
            output_tokens: 22,
            cache_read_tokens: 23,
            cache_write_tokens: 24,
            reasoning_tokens: 25,
        };

        assert!(
            store
                .update_existing_session_usage(&existing.id, usage, 26)
                .unwrap()
        );
        let stored = store.get_session(&existing.id).unwrap().unwrap();
        assert_eq!(stored.platform, existing.platform);
        assert_eq!(stored.provider, existing.provider);
        assert_eq!(stored.model, existing.model);
        assert_eq!(stored.usage, usage);
        assert_eq!(stored.message_count, 26);
        assert!(
            !store
                .update_existing_session_usage(&deleted.id, usage, 27)
                .unwrap()
        );
        assert!(store.get_session(&deleted.id).unwrap().is_none());
    }

    #[test]
    fn sessions_list_with_limit_and_offset_in_recent_order() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::now_utc();
        for (index, id) in ["oldest", "middle", "newest"].iter().enumerate() {
            let mut session = test_session(id);
            let delta = i64::try_from(index).unwrap() - 3;
            session.updated_at = base + Duration::seconds(delta);
            store.create_session(&session).unwrap();
        }

        let first_page = store.list_sessions(2, 0).unwrap();
        assert_eq!(first_page.len(), 2);
        assert_eq!(first_page[0].id.as_str(), "newest");
        assert_eq!(first_page[1].id.as_str(), "middle");
        let second_page = store.list_sessions(2, 2).unwrap();
        assert_eq!(second_page.len(), 1);
        assert_eq!(second_page[0].id.as_str(), "oldest");
        assert_eq!(store.list_sessions(0, 0).unwrap().len(), 0);
    }

    #[test]
    fn schema_v2_upgrades_session_ordering_index_idempotently() {
        let directory = test_result(tempdir());
        let database = directory.path().join("legacy.db");
        let connection = test_result(Connection::open(&database));
        test_result(connection.execute_batch(
            "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
             INSERT INTO schema_version(version) VALUES (1);
             CREATE TABLE sessions (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
             INSERT INTO sessions(id, updated_at) VALUES ('kept', '2026-01-01T00:00:00Z');
             CREATE INDEX idx_sessions_updated_at ON sessions(updated_at DESC);
             CREATE TABLE cron_jobs (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 schedule TEXT NOT NULL,
                 prompt TEXT NOT NULL,
                 platform TEXT NOT NULL,
                 target TEXT NULL,
                 enabled INTEGER NOT NULL DEFAULT 1,
                 next_run_at TEXT NULL,
                 last_run_at TEXT NULL,
                 last_status TEXT NULL,
                 created_at TEXT NOT NULL
             );
             INSERT INTO cron_jobs(id, name, schedule, prompt, platform, enabled, created_at)
             VALUES ('legacy-job', 'legacy', '* * * * *', 'ping', 'cli', 1, '2026-01-01T00:00:00Z');",
        ));
        drop(connection);

        let store = test_result(StateStore::open(&database));
        drop(store);
        let connection = test_result(Connection::open(&database));
        let index_sql: String = test_result(connection.query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'index'
                 AND name = 'idx_sessions_updated_at'",
            [],
            |row| row.get(0),
        ));
        assert!(index_sql.contains("updated_at DESC, id DESC"));
        let generation: i64 = test_result(connection.query_row(
            "SELECT schedule_generation FROM cron_jobs WHERE id = 'legacy-job'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(generation, 0);
        let version: i64 = test_result(connection.query_row(
            "SELECT MAX(version) FROM schema_version",
            [],
            |row| row.get(0),
        ));
        assert_eq!(version, SCHEMA_VERSION);
        drop(connection);

        let store = test_result(StateStore::open(&database));
        drop(store);
        let connection = test_result(Connection::open(&database));
        let versions: i64 =
            test_result(
                connection.query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0)),
            );
        let retained: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM sessions WHERE id = 'kept'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(versions, SCHEMA_VERSION);
        assert_eq!(retained, 1);
    }

    fn seed_v3_database(database: &std::path::Path) {
        let connection = test_result(Connection::open(database));
        test_result(connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
             INSERT INTO schema_version(version) VALUES (1), (2), (3);
             CREATE TABLE sessions (
                 id TEXT PRIMARY KEY,
                 title TEXT NOT NULL,
                 platform TEXT NOT NULL,
                 provider TEXT NOT NULL,
                 model TEXT NOT NULL,
                 cwd TEXT NOT NULL,
                 parent_session_id TEXT NULL,
                 input_tokens INTEGER NOT NULL DEFAULT 0,
                 output_tokens INTEGER NOT NULL DEFAULT 0,
                 cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                 cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                 reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                 message_count INTEGER NOT NULL DEFAULT 0,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL
             );
             CREATE INDEX idx_sessions_updated_at ON sessions(updated_at DESC, id DESC);
             CREATE TABLE messages (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                 seq INTEGER NOT NULL,
                 role TEXT NOT NULL,
                 content TEXT NOT NULL,
                 reasoning TEXT NULL,
                 tool_calls_json TEXT NULL,
                 tool_call_id TEXT NULL,
                 tool_name TEXT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE VIRTUAL TABLE messages_fts USING fts5(
                 session_id UNINDEXED,
                 content,
                 tokenize='porter unicode61'
             );
             CREATE TABLE session_compressions (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                 before_count INTEGER NOT NULL,
                 after_count INTEGER NOT NULL,
                 summary_note TEXT NOT NULL,
                 created_at TEXT NOT NULL
             );
             CREATE TABLE memories (
                 id TEXT PRIMARY KEY,
                 scope TEXT NOT NULL,
                 key TEXT NOT NULL,
                 content TEXT NOT NULL,
                 tags_json TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 UNIQUE(scope, key)
             );
             CREATE TABLE cron_jobs (
                 id TEXT PRIMARY KEY,
                 name TEXT NOT NULL,
                 schedule TEXT NOT NULL,
                 prompt TEXT NOT NULL,
                 platform TEXT NOT NULL,
                 target TEXT NULL,
                 enabled INTEGER NOT NULL DEFAULT 1,
                 next_run_at TEXT NULL,
                 last_run_at TEXT NULL,
                 last_status TEXT NULL,
                 created_at TEXT NOT NULL,
                 schedule_generation INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE cron_runs (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 job_id TEXT NOT NULL REFERENCES cron_jobs(id) ON DELETE CASCADE,
                 started_at TEXT NOT NULL,
                 finished_at TEXT NULL,
                 status TEXT NOT NULL,
                 summary TEXT NOT NULL
             );
             INSERT INTO sessions(
                 id, title, platform, provider, model, cwd, created_at, updated_at
             ) VALUES
                 ('v3-migrated', 'Migrated v3', 'cli', 'openai', 'gpt-test', '/workspace', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'),
                 ('v3-kept', 'Kept v3', 'cli', 'openai', 'gpt-test', '/workspace', '2026-01-02T00:00:00Z', '2026-01-02T00:00:00Z');
             INSERT INTO cron_jobs(
                 id, name, schedule, prompt, platform, enabled, created_at, schedule_generation
             ) VALUES (
                 'v3-cron', 'v3 job', '*/5 * * * *', 'check', 'cli', 1, '2026-01-01T00:00:00Z', 7
             );",
        ));
        let pre_stops_table: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'session_stops'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(pre_stops_table, 0);
    }

    #[test]
    fn schema_v3_upgrades_to_v4_and_cascades_session_stops_on_delete() {
        let directory = test_result(tempdir());
        let database = directory.path().join("v3-upgrade.db");
        seed_v3_database(&database);

        let store = test_result(StateStore::open(&database));
        let migrated_id = SessionId("v3-migrated".to_owned());
        let kept_id = SessionId("v3-kept".to_owned());
        let migrated = test_result(store.get_session(&migrated_id));
        assert_eq!(
            migrated.as_ref().map(|session| session.title.as_str()),
            Some("Migrated v3")
        );
        let kept = test_result(store.get_session(&kept_id));
        assert_eq!(
            kept.as_ref().map(|session| session.title.as_str()),
            Some("Kept v3")
        );
        let cron_job = test_result(store.get_cron_job("v3-cron"));
        assert_eq!(
            cron_job.as_ref().map(|job| job.name.as_str()),
            Some("v3 job")
        );
        drop(store);

        let connection = test_result(Connection::open(&database));
        let version: i64 = test_result(connection.query_row(
            "SELECT MAX(version) FROM schema_version",
            [],
            |row| row.get(0),
        ));
        let stops_table: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'session_stops'",
            [],
            |row| row.get(0),
        ));
        let generation: i64 = test_result(connection.query_row(
            "SELECT schedule_generation FROM cron_jobs WHERE id = 'v3-cron'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(stops_table, 1);
        assert_eq!(generation, 7);
        drop(connection);

        // Reopen a second time to verify v4 migration idempotency.
        let store = test_result(StateStore::open(&database));
        let connection = test_result(Connection::open(&database));
        let version_rows: i64 =
            test_result(
                connection.query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0)),
            );
        assert_eq!(version_rows, SCHEMA_VERSION);
        drop(connection);

        // Exercise stop/query/clear on the migrated session.
        let stop = test_result(store.stop_session(&migrated_id, "migrated-stop"));
        assert_eq!(stop.reason, "migrated-stop");
        assert_eq!(test_result(store.session_stop(&migrated_id)), Some(stop));
        assert!(test_result(store.clear_session_stop(&migrated_id)));
        assert!(test_result(store.session_stop(&migrated_id)).is_none());

        // Verify delete_session removes the corresponding session_stops row via ON DELETE CASCADE.
        let _ = test_result(store.stop_session(&migrated_id, "stop-before-delete"));
        let kept_stop = test_result(store.stop_session(&kept_id, "kept-stop"));
        assert!(test_result(store.delete_session(&migrated_id)));
        assert!(test_result(store.session_stop(&migrated_id)).is_none());
        assert_eq!(test_result(store.session_stop(&kept_id)), Some(kept_stop));
        drop(store);

        let connection = test_result(Connection::open(&database));
        let remaining_migrated_stops: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM session_stops WHERE session_id = 'v3-migrated'",
            [],
            |row| row.get(0),
        ));
        let remaining_kept_stops: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM session_stops WHERE session_id = 'v3-kept'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(remaining_migrated_stops, 0);
        assert_eq!(remaining_kept_stops, 1);
    }

    #[test]
    fn schema_v4_upgrades_to_v5() {
        let directory = test_result(tempdir());
        let database = directory.path().join("v4-upgrade.db");
        seed_v3_database(&database);
        let connection = test_result(Connection::open(&database));
        test_result(connection.execute_batch(
            "CREATE TABLE session_stops (
                 session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                 reason TEXT NOT NULL,
                 stopped_at TEXT NOT NULL
             );
             INSERT INTO schema_version(version) VALUES (4);
             INSERT INTO session_stops(session_id, reason, stopped_at)
             VALUES ('v3-kept', 'kept-v4-stop', '2026-01-02T00:00:00Z');",
        ));
        let pre_webhook_table: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'webhook_events'",
            [],
            |row| row.get(0),
        ));
        assert_eq!(pre_webhook_table, 0);
        drop(connection);

        let store = test_result(StateStore::open(&database));
        let kept_id = SessionId("v3-kept".to_owned());
        let kept_stop = test_result(store.session_stop(&kept_id));
        assert_eq!(
            kept_stop.as_ref().map(|stop| stop.reason.as_str()),
            Some("kept-v4-stop")
        );
        assert_eq!(
            test_result(store.claim_webhook_event("webhook", "v5-event", 100, 600)),
            WebhookEventClaim::Claimed
        );
        assert!(test_result(store.finish_webhook_event(
            "webhook",
            "v5-event",
            WebhookEventStatus::Completed,
            101
        )));
        drop(store);

        let connection = test_result(Connection::open(&database));
        let version: i64 = test_result(connection.query_row(
            "SELECT MAX(version) FROM schema_version",
            [],
            |row| row.get(0),
        ));
        let webhook_objects: i64 = test_result(connection.query_row(
            "SELECT COUNT(*) FROM sqlite_master
             WHERE name IN ('webhook_events', 'idx_webhook_events_created_at')",
            [],
            |row| row.get(0),
        ));
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(webhook_objects, 2);
        drop(connection);

        let store = test_result(StateStore::open(&database));
        assert_eq!(
            test_result(store.claim_webhook_event("webhook", "v5-event", 102, 600)),
            WebhookEventClaim::Duplicate
        );
        drop(store);
        let connection = test_result(Connection::open(&database));
        let version_rows: i64 =
            test_result(
                connection.query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0)),
            );
        assert_eq!(version_rows, SCHEMA_VERSION);
    }

    #[test]
    fn legacy_fts_database_is_stamped_with_rust_application_id_and_upgrades() {
        let directory = test_result(tempdir());
        let database = directory.path().join("v3-stamp.db");
        seed_v3_database(&database);
        let connection = test_result(Connection::open(&database));
        let pre_open_application_id: i32 =
            test_result(connection.query_row("PRAGMA application_id", [], |row| row.get(0)));
        assert_eq!(pre_open_application_id, 0);
        drop(connection);

        let store = test_result(StateStore::open(&database));
        assert_eq!(
            test_result(store.get_session(&SessionId("v3-kept".to_owned())))
                .map(|session| session.title),
            Some("Kept v3".to_owned())
        );
        drop(store);

        let connection = test_result(Connection::open(&database));
        let application_id: i32 =
            test_result(connection.query_row("PRAGMA application_id", [], |row| row.get(0)));
        assert_eq!(application_id, HERMES_RUST_APPLICATION_ID);
        let version: i64 = test_result(connection.query_row(
            "SELECT MAX(version) FROM schema_version",
            [],
            |row| row.get(0),
        ));
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn state_store_open_rejects_foreign_databases_without_quarantine_or_mutation() {
        let directory = test_result(tempdir());
        let cases = [
            (
                "mismatched-app-id.db",
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL);
                 INSERT INTO sessions(id, title) VALUES ('foreign', 'keep');
                 PRAGMA application_id = 0x51515151;",
                0x5151_5151_i32,
            ),
            (
                "upstream-state.db",
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL);
                 INSERT INTO sessions(id, source) VALUES ('upstream', 'cli');",
                0,
            ),
        ];
        for (name, sql, expected_application_id) in cases {
            let database = directory.path().join(name);
            let connection = test_result(Connection::open(&database));
            test_result(connection.execute_batch(sql));
            drop(connection);
            let before = test_result(std::fs::read(&database));

            let Err(error) = StateStore::open_with_wal_quarantine(&database) else {
                panic!("{name} unexpectedly opened");
            };
            assert!(
                matches!(
                    &error,
                    HermesError::Storage(message)
                        if message.contains("different application")
                            && message.contains("application_id")
                ),
                "{name}: {error:?}"
            );
            assert_eq!(test_result(std::fs::read(&database)), before, "{name}");

            let connection = test_result(Connection::open(&database));
            let application_id: i32 =
                test_result(connection.query_row("PRAGMA application_id", [], |row| row.get(0)));
            assert_eq!(application_id, expected_application_id, "{name}");
            let schema_version_tables: i64 = test_result(connection.query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name = 'schema_version'",
                [],
                |row| row.get(0),
            ));
            assert_eq!(schema_version_tables, 0, "{name}");
        }
    }

    #[test]
    fn large_profiles_use_indexed_recent_pages_without_losing_old_writes() {
        const SESSION_COUNT: i64 = 10_001;
        let directory = test_result(tempdir());
        let database = directory.path().join("large.db");
        let store = test_result(StateStore::open(&database));
        drop(store);

        let Ok(base) = OffsetDateTime::from_unix_timestamp(1_600_000_000) else {
            panic!("invalid fixed test timestamp");
        };
        let mut connection = test_result(Connection::open(&database));
        let transaction = test_result(connection.transaction());
        for index in 0..SESSION_COUNT {
            let id = format!("session-{index:05}");
            let updated_at = (base + Duration::seconds(index / 2))
                .format(&Rfc3339)
                .unwrap();
            test_result(transaction.execute(
                "INSERT INTO sessions (
                     id, title, platform, provider, model, cwd, created_at, updated_at
                 ) VALUES (?1, 'bulk', 'cli', 'test', 'test', '/workspace', ?2, ?2)",
                rusqlite::params![id, updated_at],
            ));
        }
        // Mix delegated worker rows (both interleaved and newer than the newest
        // root session) so the table reflects real multi-agent lineage.
        for index in 0..50_i64 {
            let worker_id = format!("worker-{index:03}");
            let parent_id = if index % 2 == 0 {
                "session-10000"
            } else {
                "session-00000"
            };
            let updated_at = (base + Duration::seconds(SESSION_COUNT + index))
                .format(&Rfc3339)
                .unwrap();
            test_result(transaction.execute(
                "INSERT INTO sessions (
                     id, title, platform, provider, model, cwd, parent_session_id,
                     created_at, updated_at
                 ) VALUES (?1, 'delegated', 'cli', 'test', 'test', '/workspace', ?2, ?3, ?3)",
                rusqlite::params![worker_id, parent_id, updated_at],
            ));
        }
        test_result(transaction.commit());

        let list_query = StateStore::list_sessions_query();
        assert!(list_query.contains("WHERE +parent_session_id IS NULL"));
        let plan = {
            let explain = format!("EXPLAIN QUERY PLAN {list_query}");
            let mut statement = test_result(connection.prepare(&explain));
            let rows = test_result(
                statement.query_map(rusqlite::params![100_i64, 0_i64], |row| {
                    row.get::<_, String>(3)
                }),
            );
            test_result(rows.collect::<rusqlite::Result<Vec<_>>>())
        };
        assert!(
            plan.iter()
                .any(|step| step.contains("USING INDEX idx_sessions_updated_at")),
            "query plan did not use the session ordering index: {plan:?}"
        );
        assert!(
            !plan.iter().any(|step| step.contains("idx_sessions_parent")),
            "query plan unexpectedly selected idx_sessions_parent: {plan:?}"
        );
        assert!(
            !plan.iter().any(|step| step.contains("TEMP B-TREE")),
            "large-profile listing required a temporary sort: {plan:?}"
        );
        drop(connection);

        let store = test_result(StateStore::open(&database));
        let recent = test_result(store.list_sessions(100, 0));
        assert_eq!(recent.len(), 100);
        assert!(
            recent
                .iter()
                .all(|session| session.parent_session_id.is_none())
        );
        assert_eq!(recent[0].id.as_str(), "session-10000");
        assert_eq!(recent[99].id.as_str(), "session-09901");
        let next = test_result(store.list_sessions(1, 100));
        assert_eq!(next[0].id.as_str(), "session-09900");
        assert_eq!(
            test_result(store.list_child_sessions(&SessionId("session-10000".to_owned()))).len(),
            25
        );

        let oldest = SessionId("session-00000".to_owned());
        assert!(test_result(
            store.rename_session(&oldest, "Old session reopened")
        ));
        let promoted = test_result(store.list_sessions(1, 0));
        assert_eq!(promoted[0].id, oldest);
        assert_eq!(promoted[0].title, "Old session reopened");
        assert!(test_result(store.delete_session(&oldest)));
        assert!(
            !test_result(store.list_sessions(100, 0))
                .iter()
                .any(|session| session.id == oldest)
        );
    }

    #[test]
    fn child_sessions_preserve_lineage() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = test_session("parent");
        store.create_session(&parent).unwrap();
        let now = OffsetDateTime::now_utc();
        for (index, id) in ["child-a", "child-b"].iter().enumerate() {
            let mut child = test_session(id);
            child.parent_session_id = Some(parent.id.clone());
            child.created_at = now + Duration::seconds(i64::try_from(index).unwrap());
            store.create_session(&child).unwrap();
        }
        store.create_session(&test_session("unrelated")).unwrap();

        let children = store.list_child_sessions(&parent.id).unwrap();
        assert_eq!(
            children
                .iter()
                .map(|session| session.id.as_str())
                .collect::<Vec<_>>(),
            vec!["child-a", "child-b"]
        );
    }

    #[test]
    fn user_facing_session_discovery_excludes_workers_and_their_recency() {
        let store = StateStore::open_in_memory().unwrap();
        let chat = test_session("chat");
        let other = test_session("other");
        store.create_session(&chat).unwrap();
        store.create_session(&other).unwrap();

        // Delegated Rust children inherit the chat's platform, so filtering
        // cannot depend on a marker or a distinct source label.
        let mut worker = test_session("worker");
        worker.platform.clone_from(&chat.platform);
        worker.parent_session_id = Some(chat.id.clone());
        store.create_session(&worker).unwrap();

        store
            .append_message(
                &chat.id,
                &Message::user("visible sharedneedle and punctuation ???"),
            )
            .unwrap();
        store
            .append_message(&other.id, &Message::user("ordinary root activity"))
            .unwrap();
        store
            .append_message(
                &worker.id,
                &Message::user("hiddenworkerphrase sharedneedle and punctuation ???"),
            )
            .unwrap();

        let listed = store.list_sessions(10, 0).unwrap();
        assert_eq!(
            listed
                .iter()
                .map(|session| session.id.as_str())
                .collect::<Vec<_>>(),
            vec!["other", "chat"],
            "the newest worker activity must not create or promote a picker row"
        );
        assert_eq!(store.list_sessions(1, 0).unwrap()[0].id, other.id);
        assert_eq!(
            store.list_child_sessions(&chat.id).unwrap()[0].id,
            worker.id
        );
        assert!(store.get_session(&worker.id).unwrap().is_some());

        for query in ["sharedneedle", "hiddenworkerphrase"] {
            let hits = store.search_sessions(query, 10).unwrap();
            assert_eq!(hits.len(), usize::from(query == "sharedneedle"));
            if query == "sharedneedle" {
                assert_eq!(hits[0].session_id, chat.id);
            }
        }
        let fallback_hits = store.search_sessions("???", 10).unwrap();
        assert_eq!(fallback_hits.len(), 1);
        assert_eq!(fallback_hits[0].session_id, chat.id);
    }

    #[test]
    fn session_stop_is_durable_first_write_wins_and_scoped() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("stops.db");
        let parent = test_session("stopped-parent");
        let sibling = test_session("independent-parent");
        let store = StateStore::open(&database).unwrap();
        store.create_session(&parent).unwrap();
        store.create_session(&sibling).unwrap();

        let first = store.stop_session(&parent.id, " stop-command ").unwrap();
        let original_updated_at = store.get_session(&parent.id).unwrap().unwrap().updated_at;
        let repeated = store
            .stop_session(&parent.id, "later-close-with-retries-enabled")
            .unwrap();
        assert_eq!(repeated, first);
        assert_eq!(first.reason, "stop-command");
        assert_eq!(
            store.get_session(&parent.id).unwrap().unwrap().updated_at,
            original_updated_at
        );
        assert!(store.session_stop(&sibling.id).unwrap().is_none());
        assert!(store.stop_session(&sibling.id, "  ").is_err());
        assert!(store.stop_session(&parent.id, "").is_err());
        assert!(
            store
                .stop_session(&SessionId("missing".to_owned()), "stop")
                .is_err()
        );
        drop(store);

        let store = StateStore::open(&database).unwrap();
        assert_eq!(store.session_stop(&parent.id).unwrap(), Some(first));
        assert!(store.clear_session_stop(&parent.id).unwrap());
        assert!(!store.clear_session_stop(&parent.id).unwrap());
        assert!(store.session_stop(&parent.id).unwrap().is_none());
        assert!(store.session_stop(&sibling.id).unwrap().is_none());
    }

    #[test]
    fn stop_retains_durable_admission_marker() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("stop-admission.db");
        let session = test_session("stop-admission");
        let store = StateStore::open(&database).unwrap();
        store.create_session(&session).unwrap();

        let first = store.stop_session(&session.id, "stop-command").unwrap();
        let repeated = store
            .stop_session(&session.id, "later-stop-request")
            .unwrap();
        assert_eq!(repeated, first);
        assert_eq!(
            store.session_stop(&session.id).unwrap().unwrap().reason,
            "stop-command",
            "a repeated /stop must not clear the durable admission marker"
        );
        drop(store);

        let store = StateStore::open(&database).unwrap();
        assert_eq!(store.session_stop(&session.id).unwrap(), Some(first));
    }

    #[test]
    fn deleting_session_cascades_transcript_and_search_rows() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("cascade");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("unique cascade marker"))
            .unwrap();
        assert_eq!(store.search_sessions("cascade", 10).unwrap().len(), 1);
        assert!(store.delete_session(&session.id).unwrap());
        assert_eq!(store.load_messages(&session.id).unwrap().len(), 0);
        assert_eq!(store.search_sessions("cascade", 10).unwrap().len(), 0);
    }

    #[test]
    fn load_messages_page_paginates_by_cursor_offset_and_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("paged");
        store.create_session(&session).unwrap();
        for index in 1..=5 {
            store
                .append_message(&session.id, &Message::user(format!("msg-{index:02}")))
                .unwrap();
        }

        // Cursor-based pagination walks all rows deterministically.
        let p1 = store.load_messages_page(&session.id, None, 0, 2).unwrap();
        assert_eq!(
            p1.messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["msg-01", "msg-02"]
        );
        assert!(p1.has_more);
        assert_eq!(p1.next_after_seq, Some(2));

        let p2 = store
            .load_messages_page(&session.id, p1.next_after_seq, 0, 2)
            .unwrap();
        assert_eq!(
            p2.messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["msg-03", "msg-04"]
        );
        assert!(p2.has_more);
        assert_eq!(p2.next_after_seq, Some(4));

        let p3 = store
            .load_messages_page(&session.id, p2.next_after_seq, 0, 2)
            .unwrap();
        assert_eq!(
            p3.messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["msg-05"]
        );
        assert!(!p3.has_more);
        assert_eq!(p3.next_after_seq, Some(5));

        // Offset and zero limit work cleanly.
        let off = store.load_messages_page(&session.id, None, 3, 10).unwrap();
        assert_eq!(
            off.messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["msg-04", "msg-05"]
        );
        assert!(!off.has_more);

        let zero = store.load_messages_page(&session.id, None, 0, 0).unwrap();
        assert_eq!(zero.messages.len(), 0);
        assert!(zero.has_more);
        assert_eq!(zero.next_after_seq, None);

        // Byte budget stops early while always making forward progress with at least 1 row.
        let tiny = store
            .load_messages_page_bounded(&session.id, None, 0, 10, 1)
            .unwrap();
        assert_eq!(tiny.messages.len(), 1);
        assert_eq!(tiny.messages[0].content, "msg-01");
        assert!(tiny.has_more);
        assert_eq!(tiny.next_after_seq, Some(1));

        // Each newly appended row is minted a 36-byte UUID occurrence identity,
        // so "msg-01" + uid = 42 bytes and two rows fit inside 84 bytes.
        let one_msg = store
            .load_messages_page_bounded(&session.id, None, 0, 10, 83)
            .unwrap();
        assert_eq!(one_msg.messages.len(), 1);
        assert!(one_msg.has_more);
        assert_eq!(one_msg.next_after_seq, Some(1));

        let two_msgs = store
            .load_messages_page_bounded(&session.id, None, 0, 10, 84)
            .unwrap();
        assert_eq!(two_msgs.messages.len(), 2);
        assert!(two_msgs.has_more);
        assert_eq!(two_msgs.next_after_seq, Some(2));
    }

    /// Seed `count` user messages with stable, ordered content.
    fn seed_numbered_messages(store: &StateStore, session_id: &str, count: usize) {
        let session = test_session(session_id);
        store.create_session(&session).unwrap();
        for index in 1..=count {
            store
                .append_message(&session.id, &Message::user(format!("msg-{index:03}")))
                .unwrap();
        }
    }

    #[test]
    fn load_message_ends_returns_the_visible_ends_of_a_long_session() {
        let directory = tempdir().unwrap();
        let store = test_result(StateStore::open(&directory.path().join("state.db")));
        seed_numbered_messages(&store, "long", 80);

        let ends = test_result(store.load_message_ends(&SessionId("long".to_owned()), 20, 10));
        assert_eq!(ends.total, 80);
        let contents: Vec<String> = ends
            .messages
            .iter()
            .map(|message| message.content.clone())
            .collect();
        let expected: Vec<String> = (1..=20)
            .chain(71..=80)
            .map(|index| format!("msg-{index:03}"))
            .collect();
        assert_eq!(contents, expected);
    }

    #[test]
    fn load_message_ends_returns_every_message_when_they_fit() {
        let directory = tempdir().unwrap();
        let store = test_result(StateStore::open(&directory.path().join("state.db")));
        seed_numbered_messages(&store, "fits", 25);

        let ends = test_result(store.load_message_ends(&SessionId("fits".to_owned()), 20, 10));
        assert_eq!(ends.total, 25);
        assert_eq!(ends.messages.len(), 25);
        assert_eq!(ends.messages.first().unwrap().content, "msg-001");
        assert_eq!(ends.messages.last().unwrap().content, "msg-025");
    }

    #[test]
    fn load_message_ends_reads_a_pinned_snapshot_while_the_writer_is_busy() {
        let directory = tempdir().unwrap();
        let store = test_result(StateStore::open(&directory.path().join("state.db")));
        seed_numbered_messages(&store, "pinned", 45);

        // Some platforms cannot attach a committed snapshot read-only. They
        // use the writer fallback covered below, so skip only this lock check.
        if store.snapshot_connection().unwrap().is_none() {
            return;
        }

        // A held writer lock must not delay the ends read: the pinned reads
        // answer from the committed snapshot without waiting for it.
        let writer = store.lock().unwrap();
        let ends = test_result(store.load_message_ends(&SessionId("pinned".to_owned()), 20, 10));
        drop(writer);
        assert_eq!(ends.total, 45);
        assert_eq!(ends.messages.len(), 30);
        assert_eq!(ends.messages.first().unwrap().content, "msg-001");
        assert_eq!(ends.messages.last().unwrap().content, "msg-045");
    }

    #[test]
    fn load_message_ends_uses_bounded_writer_reads_without_a_snapshot_reader() {
        // An in-memory store has no second connection to pin a generation, so
        // all three bounded reads share one transaction on the writer.
        let store = StateStore::open_in_memory().unwrap();
        seed_numbered_messages(&store, "fallback", 45);

        let ends = test_result(store.load_message_ends(&SessionId("fallback".to_owned()), 20, 10));
        assert_eq!(ends.total, 45);
        assert_eq!(ends.messages.len(), 30);
        assert_eq!(ends.messages.first().unwrap().content, "msg-001");
        assert_eq!(ends.messages.last().unwrap().content, "msg-045");

        let absent = test_result(store.load_message_ends(&SessionId("missing".to_owned()), 20, 10));
        assert_eq!(absent.total, 0);
        assert_eq!(absent.messages, Vec::<hermes_core::Message>::new());
    }

    #[test]
    fn load_message_ends_omits_exactly_one_middle_message_when_ends_leave_one_out() {
        let directory = tempdir().unwrap();
        let store = test_result(StateStore::open(&directory.path().join("state.db")));
        seed_numbered_messages(&store, "one-short", 31);

        // `head + tail == total - 1`: the transcript is longer than the
        // visible ends, so one middle message is dropped.
        let ends = test_result(store.load_message_ends(&SessionId("one-short".to_owned()), 20, 10));
        assert_eq!(ends.total, 31);
        let contents: Vec<String> = ends
            .messages
            .iter()
            .map(|message| message.content.clone())
            .collect();
        let expected: Vec<String> = (1..=20)
            .chain(22..=31)
            .map(|index| format!("msg-{index:03}"))
            .collect();
        assert_eq!(contents, expected);
    }

    #[test]
    fn load_message_ends_handles_zero_head() {
        let store = StateStore::open_in_memory().unwrap();
        seed_numbered_messages(&store, "zero-head", 5);

        let ends = test_result(store.load_message_ends(&SessionId("zero-head".to_owned()), 0, 2));
        assert_eq!(ends.total, 5);
        let contents: Vec<&str> = ends
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, ["msg-004", "msg-005"]);
    }

    #[test]
    fn load_message_ends_handles_zero_tail() {
        let store = StateStore::open_in_memory().unwrap();
        seed_numbered_messages(&store, "zero-tail", 5);

        let ends = test_result(store.load_message_ends(&SessionId("zero-tail".to_owned()), 2, 0));
        assert_eq!(ends.total, 5);
        let contents: Vec<&str> = ends
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, ["msg-001", "msg-002"]);
    }

    #[test]
    fn load_message_ends_handles_an_empty_transcript() {
        let store = StateStore::open_in_memory().unwrap();

        let ends = test_result(store.load_message_ends(&SessionId("empty".to_owned()), 20, 10));
        assert_eq!(ends.total, 0);
        assert_eq!(ends.messages, Vec::<hermes_core::Message>::new());
    }

    #[test]
    fn load_message_ends_rejects_an_overflowing_end_sum() {
        let store = StateStore::open_in_memory().unwrap();

        // Both `head + tail` overflowing and `head + tail + 1` overflowing
        // are validation failures, not wrapped reads.
        for (head, tail) in [(usize::MAX, 0), (usize::MAX, 1), (usize::MAX, usize::MAX)] {
            let error = store
                .load_message_ends(&SessionId("overflow".to_owned()), head, tail)
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "head {head}, tail {tail} must fail validation: {error:?}"
            );
        }
    }

    #[test]
    fn append_and_load_messages_preserve_roles_and_tool_calls() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("messages");
        store.create_session(&session).unwrap();
        let call = ToolCall {
            id: "call-7".to_owned(),
            name: "read_file".to_owned(),
            arguments: serde_json::json!({"path": "src/lib.rs"}),
        };
        let messages = vec![
            Message::system("You are Hermes."),
            Message::user("Inspect the crate."),
            Message::assistant(
                "I will inspect it.",
                Some("internal plan".to_owned()),
                vec![call],
            ),
            Message::tool_result("call-7", "read_file", "file contents"),
        ];
        let mut ids = Vec::new();
        for message in &messages {
            ids.push(store.append_message(&session.id, message).unwrap());
        }
        assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));

        let loaded = store.load_messages(&session.id).unwrap();
        assert!(loaded.iter().all(|message| message.uid.is_some()));
        let mut normalized = loaded.clone();
        for message in &mut normalized {
            message.uid = None;
        }
        assert_eq!(normalized, messages);
        assert_eq!(loaded[2].role, Role::Assistant);
        assert_eq!(loaded[3].role, Role::Tool);
        assert_eq!(loaded[3].tool_call_id.as_deref(), Some("call-7"));
        let stored = store.get_session(&session.id).unwrap().unwrap();
        assert_eq!(stored.message_count, messages.len());
    }

    #[test]
    fn append_to_missing_session_returns_not_found() {
        let store = StateStore::open_in_memory().unwrap();
        let error = store
            .append_message(&SessionId("absent".to_owned()), &Message::user("hello"))
            .unwrap_err();
        assert!(matches!(error, hermes_core::HermesError::NotFound(_)));
        assert_eq!(
            store
                .load_messages(&SessionId("absent".to_owned()))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn fts_search_returns_session_hit_and_snippet() {
        let store = StateStore::open_in_memory().unwrap();
        let mut session = test_session("search-hit");
        session.title = "Rust architecture".to_owned();
        store.create_session(&session).unwrap();
        store
            .append_message(
                &session.id,
                &Message::user("Ownership and borrowing keep Rust memory safe."),
            )
            .unwrap();

        let hits = store.search_sessions("borrowing", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session_id, session.id);
        assert_eq!(hits[0].session_title, "Rust architecture");
        assert!(hits[0].snippet.to_lowercase().contains("borrowing"));
        assert!(hits[0].rank.is_finite());
    }

    #[test]
    fn fts_search_sanitizes_punctuation_and_operator_text() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("punctuation");
        store.create_session(&session).unwrap();
        store
            .append_message(
                &session.id,
                &Message::user("Rust: ownership, borrowing & lifetimes; NEAR(agent)."),
            )
            .unwrap();

        assert_ne!(
            store
                .search_sessions("ownership, borrowing!", 10)
                .unwrap()
                .len(),
            0
        );
        assert_ne!(store.search_sessions("lifetimes?!)", 10).unwrap().len(), 0);
        assert_ne!(store.search_sessions("NEAR(agent)", 10).unwrap().len(), 0);
        assert_eq!(store.search_sessions("(?:[]{}^~)", 10).unwrap().len(), 0);
    }

    #[test]
    fn fts_search_falls_back_to_like_for_tokenless_query() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("fallback");
        store.create_session(&session).unwrap();
        store
            .append_message(
                &session.id,
                &Message::user("Release candidate C++ !!! is ready."),
            )
            .unwrap();

        let hits = store.search_sessions("!!!", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.contains("!!!"));
    }

    #[test]
    fn fts_search_honors_limit_and_empty_queries() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("limit");
        store.create_session(&session).unwrap();
        for text in ["quantum one", "quantum two", "quantum three"] {
            store
                .append_message(&session.id, &Message::user(text))
                .unwrap();
        }
        assert_eq!(store.search_sessions("quantum", 2).unwrap().len(), 2);
        assert_eq!(store.search_sessions("quantum", 0).unwrap().len(), 0);
        assert_eq!(store.search_sessions("   ", 10).unwrap().len(), 0);
    }

    #[test]
    fn compression_replaces_transcript_searches_and_records_audit() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("compress");
        store.create_session(&session).unwrap();
        for text in [
            "ancient obsolete xyzzy one",
            "ancient obsolete xyzzy two",
            "ancient obsolete xyzzy three",
        ] {
            store
                .append_message(&session.id, &Message::user(text))
                .unwrap();
        }
        let compressed = vec![
            Message::user("Summary of the old work."),
            Message::assistant("Fresh compressed context is ready.", None, Vec::new()),
        ];
        store
            .replace_messages_compressed(&session.id, &compressed, "kept recent turns")
            .unwrap();

        assert_eq!(store.load_messages(&session.id).unwrap(), compressed);
        assert_eq!(store.search_sessions("xyzzy", 10).unwrap().len(), 0);
        assert_eq!(store.search_sessions("compressed", 10).unwrap().len(), 1);
        assert_eq!(
            store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            compressed.len()
        );
        let records = store.list_compressions(&session.id).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].before_count, 3);
        assert_eq!(records[0].after_count, 2);
        assert_eq!(records[0].summary_note, "kept recent turns");
    }

    #[test]
    fn compression_preserves_occurrence_identity_and_timestamps() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("occurrence-identity");
        store.create_session(&session).unwrap();
        let stamp = OffsetDateTime::UNIX_EPOCH + Duration::seconds(42);
        let mut first = Message::user("same prompt");
        first.created_at = stamp;
        first.uid = Some("occurrence-1".to_owned());
        let mut second = Message::user("same prompt");
        second.created_at = stamp;
        second.uid = Some("occurrence-2".to_owned());
        store.append_message(&session.id, &first).unwrap();
        store.append_message(&session.id, &second).unwrap();
        let held = store.load_messages(&session.id).unwrap();
        assert_eq!(held.len(), 2);
        assert_eq!(held[0].created_at, stamp);
        assert_eq!(held[1].created_at, stamp);
        assert_ne!(held[0].uid, held[1].uid);

        let replacement = vec![Message::user("summary"), held[0].clone(), held[1].clone()];
        assert!(
            store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &held,
                    &replacement,
                    "identity-preserving compaction",
                )
                .unwrap()
        );
        let compacted = store.load_messages(&session.id).unwrap();
        assert_eq!(compacted.len(), replacement.len());
        assert_eq!(compacted[0].uid, None);
        assert_eq!(compacted[1].uid.as_deref(), Some("occurrence-1"));
        assert_eq!(compacted[2].uid.as_deref(), Some("occurrence-2"));
        assert_eq!(compacted[1].created_at, stamp);
        assert_eq!(compacted[2].created_at, stamp);

        let mut stale = compacted.clone();
        stale[1].uid = Some("different-occurrence".to_owned());
        let shorter = vec![compacted[0].clone()];
        assert!(
            !store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &stale,
                    &shorter,
                    "stale identity must not replace the transcript",
                )
                .unwrap()
        );
        assert_eq!(store.load_messages(&session.id).unwrap(), compacted);
    }

    #[test]
    fn schema_v10_backfills_legacy_message_uids_once() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        {
            let store = StateStore::open(&database).unwrap();
            store.create_session(&test_session("uid-backfill")).unwrap();
            store
                .append_message(
                    &SessionId("uid-backfill".to_owned()),
                    &Message::user("first"),
                )
                .unwrap();
            store
                .append_message(
                    &SessionId("uid-backfill".to_owned()),
                    &Message::user("second"),
                )
                .unwrap();
        }
        let connection = Connection::open(&database).unwrap();
        connection
            .execute("UPDATE messages SET message_uid = NULL", [])
            .unwrap();
        connection
            .execute("DELETE FROM schema_version WHERE version >= 10", [])
            .unwrap();
        drop(connection);

        let store = StateStore::open(&database).unwrap();
        let messages = store
            .load_messages(&SessionId("uid-backfill".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 2);
        assert!(messages.iter().all(|message| message.uid.is_some()));
        assert_ne!(messages[0].uid, messages[1].uid);

        // Reopening must not mint new identities for rows already stamped.
        let before = messages
            .iter()
            .map(|message| message.uid.clone())
            .collect::<Vec<_>>();
        drop(store);
        let store = StateStore::open(&database).unwrap();
        let after = store
            .load_messages(&SessionId("uid-backfill".to_owned()))
            .unwrap()
            .iter()
            .map(|message| message.uid.clone())
            .collect::<Vec<_>>();
        assert_eq!(after, before);
    }

    #[test]
    fn schema_v11_adds_display_kind_and_round_trips_message_classification() {
        assert_eq!(SCHEMA_VERSION, 31);
        let directory = tempdir().unwrap();
        let database = directory.path().join("v10-to-v11.db");
        let connection = Connection::open(&database).unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (10);
                 CREATE TABLE sessions (
                     id TEXT PRIMARY KEY,
                     title TEXT NOT NULL,
                     platform TEXT NOT NULL,
                     provider TEXT NOT NULL,
                     model TEXT NOT NULL,
                     cwd TEXT NOT NULL,
                     parent_session_id TEXT NULL,
                     input_tokens INTEGER NOT NULL DEFAULT 0,
                     output_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                     reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                     message_count INTEGER NOT NULL DEFAULT 0,
                     created_at TEXT NOT NULL,
                     updated_at TEXT NOT NULL
                 );
                 CREATE TABLE messages (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                     seq INTEGER NOT NULL,
                     role TEXT NOT NULL,
                     content TEXT NOT NULL,
                     reasoning TEXT NULL,
                     tool_calls_json TEXT NULL,
                     tool_call_id TEXT NULL,
                     tool_name TEXT NULL,
                     created_at TEXT NOT NULL,
                     message_uid TEXT NULL
                 );
                 CREATE INDEX idx_messages_session_seq
                     ON messages(session_id, seq, id);
                 INSERT INTO sessions(
                     id, title, platform, provider, model, cwd,
                     created_at, updated_at
                 ) VALUES (
                     'v11-session', 'v11 session', 'cli', 'test', 'test', '/',
                     '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                 );
                 INSERT INTO messages(
                     session_id, seq, role, content, created_at, message_uid
                 ) VALUES (
                     'v11-session', 1, 'user', 'legacy message',
                     '2026-01-01T00:00:00Z', 'legacy-uid'
                 );",
            )
            .unwrap();
        drop(connection);

        let store = StateStore::open(&database).unwrap();
        let session = SessionId("v11-session".to_owned());
        let migrated = store.load_messages(&session).unwrap();
        assert_eq!(migrated.len(), 1);
        assert_eq!(migrated[0].display_kind, None);

        let mut classified = Message::user("classified message");
        classified.display_kind = Some("process_complete".to_owned());
        classified.created_at = OffsetDateTime::UNIX_EPOCH;
        store.append_message(&session, &classified).unwrap();
        drop(store);

        let connection = Connection::open(&database).unwrap();
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let display_kind_columns: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('messages') WHERE name = 'display_kind'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(display_kind_columns, 1);
        let origin_columns: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('sessions')
                 WHERE name IN ('user_id', 'chat_id', 'chat_type')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(origin_columns, 3);
        let compression_lock_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name = 'session_compression_locks'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(compression_lock_tables, 1);
        drop(connection);

        let store = StateStore::open(&database).unwrap();
        let reloaded = store.load_messages(&session).unwrap();
        assert_eq!(reloaded.len(), 2);
        assert_eq!(reloaded[0].display_kind, None);
        assert_eq!(
            reloaded[1].display_kind.as_deref(),
            Some("process_complete")
        );
    }

    #[test]
    fn stale_held_tail_cannot_overwrite_a_merged_compression_summary() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("held-tail");
        store.create_session(&session).unwrap();
        let original = vec![
            Message::system("byte-stable system prompt"),
            Message::user("old request"),
            Message::assistant("old response", None, Vec::new()),
            Message::user("held tail request"),
        ];
        for message in &original {
            store.append_message(&session.id, message).unwrap();
        }
        let held = store.load_messages(&session.id).unwrap();

        // The winning summary is folded into the retained tail value rather
        // than receiving a new UID (Rust messages have no UID at all).
        let mut merged_tail = held.last().unwrap().clone();
        merged_tail.content = format!("FIRST SUMMARY\n\n{}", merged_tail.content);
        let winner = vec![held[0].clone(), merged_tail];
        assert!(winner.len() < held.len());
        assert!(
            store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &held,
                    &winner,
                    "winner merged summary into held tail",
                )
                .unwrap()
        );
        assert_eq!(store.load_messages(&session.id).unwrap(), winner);

        let mut stale_tail = held.last().unwrap().clone();
        stale_tail.content = format!("SECOND SUMMARY\n\n{}", stale_tail.content);
        let stale_replacement = vec![held[0].clone(), stale_tail];
        assert!(
            !store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &held,
                    &stale_replacement,
                    "stale loser must not commit",
                )
                .unwrap()
        );
        assert_eq!(store.load_messages(&session.id).unwrap(), winner);
        assert_eq!(store.list_compressions(&session.id).unwrap().len(), 1);

        // A holder which actually contains the committed values is current,
        // not stale merely because its tail descends from an older message.
        let current = store.load_messages(&session.id).unwrap();
        assert!(
            store
                .replace_messages_compressed_if_unchanged(
                    &session.id,
                    &current,
                    &stale_replacement,
                    "current holder may compact",
                )
                .unwrap()
        );
        assert_eq!(store.load_messages(&session.id).unwrap(), stale_replacement);
        assert_eq!(store.list_compressions(&session.id).unwrap().len(), 2);
    }

    #[test]
    fn compression_rejects_missing_session_without_touching_other_data() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("safe");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("original"))
            .unwrap();
        assert!(
            store
                .replace_messages_compressed(
                    &SessionId("missing".to_owned()),
                    &[Message::user("replacement")],
                    "no-op",
                )
                .is_err()
        );
        assert_eq!(store.load_messages(&session.id).unwrap().len(), 1);
    }

    #[test]
    fn memory_upsert_keeps_stable_id_and_supports_delete() {
        let store = StateStore::open_in_memory().unwrap();
        let tags = vec!["style".to_owned(), "rust".to_owned()];
        let first = store
            .upsert_memory(MemoryScope::Agent, "style", "Use explicit types.", &tags)
            .unwrap();
        let second = store
            .upsert_memory(MemoryScope::Agent, "style", "Prefer explicit types.", &tags)
            .unwrap();
        assert_eq!(first.id, second.id);
        assert_eq!(second.content, "Prefer explicit types.");
        assert_eq!(second.tags, tags);
        assert_eq!(
            store.list_memory(Some(MemoryScope::Agent)).unwrap().len(),
            1
        );
        assert!(store.delete_memory(MemoryScope::Agent, "style").unwrap());
        assert!(!store.delete_memory(MemoryScope::Agent, "style").unwrap());
        assert_eq!(store.list_memory(None).unwrap().len(), 0);
    }

    #[test]
    fn memory_scopes_parse_and_serialize() {
        assert_eq!(MemoryScope::parse(" AGENT "), Some(MemoryScope::Agent));
        assert_eq!(MemoryScope::parse("User"), Some(MemoryScope::User));
        assert_eq!(MemoryScope::parse("global"), None);
        assert_eq!(MemoryScope::Agent.as_str(), "agent");
        assert_eq!(
            serde_json::to_string(&MemoryScope::User).unwrap(),
            "\"user\""
        );
    }

    #[test]
    fn memory_search_matches_content_key_and_tags() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(
                MemoryScope::User,
                "meal",
                "Miso soup is a favorite.",
                &["food".to_owned(), "japanese".to_owned()],
            )
            .unwrap();
        store
            .upsert_memory(
                MemoryScope::Agent,
                "editor",
                "Use four-space indentation.",
                &["style".to_owned()],
            )
            .unwrap();

        assert_eq!(store.search_memory("miso", 10).unwrap().len(), 1);
        assert_eq!(store.search_memory("food", 10).unwrap().len(), 1);
        assert_eq!(store.search_memory("EDITOR", 10).unwrap().len(), 1);
        assert_eq!(store.search_memory("   ", 10).unwrap().len(), 0);
        assert_eq!(store.search_memory("miso", 0).unwrap().len(), 0);
    }

    #[test]
    fn memory_render_is_bounded_and_grouped_by_scope() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "agent-a", "Alpha", &[])
            .unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "agent-b", "Beta", &[])
            .unwrap();
        store
            .upsert_memory(MemoryScope::User, "user-a", "Gamma", &[])
            .unwrap();
        store
            .upsert_memory(MemoryScope::User, "user-b", "Delta", &[])
            .unwrap();

        let rendered = store.render_memory_block(3).unwrap();
        assert!(rendered.starts_with("# Memory"));
        assert!(rendered.contains("## Agent"));
        assert_eq!(
            rendered
                .lines()
                .filter(|line| line.starts_with("- **"))
                .count(),
            3
        );
        assert_eq!(store.render_memory_block(0).unwrap(), "");
        assert_eq!(store.render_memory_block(100).unwrap().lines().count(), 9);
    }

    #[test]
    fn memory_render_is_empty_for_empty_store() {
        let store = StateStore::open_in_memory().unwrap();
        assert_eq!(store.render_memory_block(5).unwrap(), "");
    }

    #[test]
    fn cron_job_upsert_get_list_and_delete_roundtrip() {
        let store = StateStore::open_in_memory().unwrap();
        let job = test_job("job-1");
        let created_at = job.created_at;
        store.upsert_cron_job(&job).unwrap();
        assert_eq!(store.get_cron_job("job-1").unwrap().unwrap(), job);
        assert_eq!(store.list_cron_jobs().unwrap().len(), 1);

        let mut updated = job.clone();
        updated.name = "Updated job".to_owned();
        updated.enabled = false;
        updated.target = None;
        store.upsert_cron_job(&updated).unwrap();
        let stored = store.get_cron_job("job-1").unwrap().unwrap();
        assert_eq!(stored.name, "Updated job");
        assert!(!stored.enabled);
        assert!(stored.target.is_none());
        assert_eq!(stored.created_at, created_at);
        assert!(store.delete_cron_job("job-1").unwrap());
        assert!(!store.delete_cron_job("job-1").unwrap());
        assert!(store.get_cron_job("job-1").unwrap().is_none());
    }

    #[test]
    fn cron_runs_are_recorded_listed_and_cascade_deleted() {
        let store = StateStore::open_in_memory().unwrap();
        let job = test_job("runs");
        store.upsert_cron_job(&job).unwrap();
        let first_start = OffsetDateTime::now_utc() - Duration::minutes(5);
        let first = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: first_start,
            finished_at: Some(first_start + Duration::minutes(1)),
            status: "success".to_owned(),
            summary: "First run".to_owned(),
        };
        let first_id = store.record_cron_run(&first).unwrap();
        assert!(first_id > 0);
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().last_status,
            Some("success".to_owned())
        );

        let second_start = OffsetDateTime::now_utc();
        let second = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: second_start,
            finished_at: None,
            status: "running".to_owned(),
            summary: "Second run".to_owned(),
        };
        let second_id = store.record_cron_run(&second).unwrap();
        assert!(second_id > first_id);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 2);
        let newest = store.list_cron_runs(&job.id, 1).unwrap();
        assert_eq!(newest.len(), 1);
        assert_eq!(newest[0].status, "running");
        assert_eq!(newest[0].id, second_id);
        assert!(
            store
                .get_cron_job(&job.id)
                .unwrap()
                .unwrap()
                .last_run_at
                .is_some()
        );

        assert!(store.delete_cron_job(&job.id).unwrap());
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 0);
    }

    #[test]
    fn cron_generation_guards_stale_completions_and_deleted_or_stale_failures() {
        let store = StateStore::open_in_memory().unwrap();
        let now = OffsetDateTime::now_utc();
        let next = now + Duration::hours(1);
        let job = CronJobRecord {
            id: "cron-gen-guard".to_owned(),
            name: "Gen Guard".to_owned(),
            schedule: "0 * * * *".to_owned(),
            prompt: "ping".to_owned(),
            platform: "cli".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(now),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        store.upsert_cron_job(&job).unwrap();

        let claim_gen = store
            .claim_scheduled_cron_job(&job.id, now, next)
            .unwrap()
            .expect("first claim succeeds");
        assert!(
            store
                .scheduled_cron_job_is_current(&job.id, claim_gen)
                .unwrap()
        );
        // Re-upserting with identical `next_run_at` advances generation and invalidates old claim.
        let mut re_upserted = store.get_cron_job(&job.id).unwrap().unwrap();
        re_upserted.next_run_at = Some(next);
        store.upsert_cron_job(&re_upserted).unwrap();
        assert!(
            !store
                .scheduled_cron_job_is_current(&job.id, claim_gen)
                .unwrap()
        );

        // Stale fail_scheduled_cron_job does not insert spurious cron_runs rows.
        let stale_fail = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: "failed".to_owned(),
            summary: "stale invalid schedule".to_owned(),
        };
        assert_eq!(
            store.fail_scheduled_cron_job(&stale_fail, now).unwrap(),
            None
        );
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 0);

        // Deleting an in-flight job returns Ok(None) cleanly instead of NotFound.
        assert!(store.delete_cron_job(&job.id).unwrap());
        let completed_after_delete = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: "success".to_owned(),
            summary: "finished after delete".to_owned(),
        };
        assert_eq!(
            store
                .complete_scheduled_cron_run(&completed_after_delete, claim_gen)
                .unwrap(),
            None
        );
    }

    #[test]
    fn backup_produces_restorable_snapshot() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        let backup = directory.path().join("backups/state-copy.db");
        let store = StateStore::open(&database).unwrap();
        let session = test_session("backup");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("persist across backup"))
            .unwrap();
        store.backup_to(&backup).unwrap();
        assert!(backup.is_file());

        let restored = StateStore::open(&backup).unwrap();
        assert_eq!(
            restored.get_session(&session.id).unwrap().unwrap().title,
            session.title
        );
        assert_eq!(restored.load_messages(&session.id).unwrap().len(), 1);
        assert_eq!(restored.search_sessions("persist", 10).unwrap().len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn backup_file_is_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let store = StateStore::open(&directory.path().join("state.db")).unwrap();
        let backup = directory.path().join("snapshot.db");
        store.backup_to(&backup).unwrap();
        let mode = std::fs::metadata(&backup).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn open_refuses_symlink_database_file() {
        use std::os::unix::fs::symlink;

        let directory = tempdir().unwrap();
        let target = directory.path().join("real.db");
        let link = directory.path().join("link.db");
        symlink(&target, &link).unwrap();
        let Err(error) = StateStore::open(&link) else {
            panic!("symlink database was unexpectedly accepted");
        };
        assert!(matches!(error, hermes_core::HermesError::Security(_)));
        assert!(!target.exists());
    }

    #[test]
    fn concurrent_appends_are_serialized_and_counted_once() {
        const THREADS: usize = 8;
        const PER_THREAD: usize = 10;

        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session("concurrent");
        store.create_session(&session).unwrap();
        let session_id = session.id.clone();
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::new();
        for worker in 0..THREADS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            let session_id = session_id.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                for index in 0..PER_THREAD {
                    let message = Message::user(format!("worker {worker} message {index}"));
                    store.append_message(&session_id, &message).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        let messages = store.load_messages(&session_id).unwrap();
        assert_eq!(messages.len(), THREADS * PER_THREAD);
        assert_eq!(
            store
                .get_session(&session_id)
                .unwrap()
                .unwrap()
                .message_count,
            THREADS * PER_THREAD
        );
        let unique = messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(unique.len(), THREADS * PER_THREAD);
    }

    #[test]
    fn independent_stores_share_wal_database_safely() {
        const THREADS: usize = 2;
        const PER_THREAD: usize = 8;

        let directory = tempdir().unwrap();
        let database = directory.path().join("shared.db");
        let first = Arc::new(StateStore::open(&database).unwrap());
        let session = test_session("shared");
        first.create_session(&session).unwrap();
        let second = Arc::new(StateStore::open(&database).unwrap());
        let session_id = session.id.clone();
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::new();
        for (worker, store) in [Arc::clone(&first), second].into_iter().enumerate() {
            let barrier = Arc::clone(&barrier);
            let session_id = session_id.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                for index in 0..PER_THREAD {
                    let message = Message::user(format!("store {worker} message {index}"));
                    store.append_message(&session_id, &message).unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(
            first.load_messages(&session_id).unwrap().len(),
            THREADS * PER_THREAD
        );
        assert_eq!(
            first
                .get_session(&session_id)
                .unwrap()
                .unwrap()
                .message_count,
            THREADS * PER_THREAD
        );
    }

    #[test]
    fn concurrent_claim_webhook_event_allows_only_one_winner() {
        const THREADS: usize = 8;

        let directory = tempdir().unwrap();
        let database = directory.path().join("concurrent-webhooks.db");
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::new();
        for _ in 0..THREADS {
            let store = StateStore::open(&database).unwrap();
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                store
                    .claim_webhook_event("webhook", "one-event", 100, 600)
                    .unwrap()
            }));
        }
        let outcomes = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| **outcome == WebhookEventClaim::Claimed)
                .count(),
            1
        );
        assert_eq!(
            outcomes
                .iter()
                .filter(|outcome| **outcome == WebhookEventClaim::Duplicate)
                .count(),
            THREADS - 1
        );
    }

    #[test]
    fn webhook_event_claims_are_durable_terminal_and_explicitly_releasable() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("webhooks.db");
        let store = StateStore::open(&database).unwrap();

        assert_eq!(
            store
                .claim_webhook_event("whatsapp", "wamid.1", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert_eq!(
            store
                .claim_webhook_event("whatsapp", "wamid.1", 101, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );
        assert!(
            store
                .finish_webhook_event("whatsapp", "wamid.1", WebhookEventStatus::Completed, 102)
                .unwrap()
        );
        assert_eq!(
            store
                .claim_webhook_event("generic", "shared-id", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert_eq!(
            store
                .claim_webhook_event("generic", "shared-id", 101, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );

        assert_eq!(
            store
                .claim_webhook_event("generic", "retryable", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(store.release_webhook_event("generic", "retryable").unwrap());
        assert!(!store.release_webhook_event("generic", "retryable").unwrap());
        assert_eq!(
            store
                .claim_webhook_event("generic", "retryable", 103, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            store
                .finish_webhook_event("generic", "retryable", WebhookEventStatus::Failed, 104)
                .unwrap()
        );
        assert_eq!(
            store
                .claim_webhook_event("generic", "retryable", 105, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );
        drop(store);

        let reopened = StateStore::open(&database).unwrap();
        assert_eq!(
            reopened
                .claim_webhook_event("whatsapp", "wamid.1", 200, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );
        assert_eq!(
            reopened
                .claim_webhook_event("generic", "retryable", 200, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );
        assert_eq!(
            reopened
                .claim_webhook_event("whatsapp", "wamid.1", 701, 600)
                .unwrap(),
            WebhookEventClaim::Claimed,
            "expired rows are pruned before a bounded retry window"
        );
    }

    #[test]
    fn reclaim_stale_processing_webhook_events() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("stale-webhooks.db");
        let store = StateStore::open(&database).unwrap();
        for (event_id, created_at) in [
            ("stale", 100),
            ("cutoff", 900),
            ("fresh", 901),
            ("terminal", 100),
        ] {
            assert_eq!(
                store
                    .claim_webhook_event("webhook", event_id, created_at, 600)
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
        }
        assert!(
            store
                .finish_webhook_event("webhook", "terminal", WebhookEventStatus::Completed, 101,)
                .unwrap()
        );

        assert_eq!(
            store
                .reclaim_stale_processing_webhook_events(1000, 100)
                .unwrap(),
            1
        );
        assert_eq!(
            store
                .reclaim_stale_processing_webhook_events(1000, 100)
                .unwrap(),
            0
        );
        assert!(
            !store
                .finish_webhook_event("webhook", "stale", WebhookEventStatus::Completed, 1001)
                .unwrap()
        );
        for event_id in ["cutoff", "fresh"] {
            assert!(
                store
                    .finish_webhook_event("webhook", event_id, WebhookEventStatus::Completed, 1001,)
                    .unwrap()
            );
        }
        assert_eq!(
            store
                .claim_webhook_event("webhook", "stale", 699, 600)
                .unwrap(),
            WebhookEventClaim::Duplicate
        );
        drop(store);

        let connection = Connection::open(&database).unwrap();
        let stale: (String, i64, i64) = connection
            .query_row(
                "SELECT status, created_at, updated_at FROM webhook_events
                 WHERE platform = 'webhook' AND event_id = 'stale'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(stale, ("failed".to_owned(), 100, 1000));
        let terminal: (String, i64) = connection
            .query_row(
                "SELECT status, updated_at FROM webhook_events
                 WHERE platform = 'webhook' AND event_id = 'terminal'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(terminal, ("completed".to_owned(), 101));
    }

    #[test]
    fn webhook_event_ids_are_bounded_and_exclude_controls() {
        let store = StateStore::open_in_memory().unwrap();
        for event_id in [
            "",
            "   ",
            "\t",
            "line\nbreak",
            "nul\0byte",
            &"a".repeat(257),
        ] {
            assert!(
                store
                    .claim_webhook_event("webhook", event_id, 100, 600)
                    .is_err(),
                "accepted invalid event id"
            );
        }
        for platform in ["", "   ", "bad\nplat", &"p".repeat(65)] {
            assert!(
                store
                    .claim_webhook_event(platform, "valid-id", 100, 600)
                    .is_err(),
                "accepted invalid platform"
            );
        }
        assert_eq!(
            store
                .claim_webhook_event(&"p".repeat(64), &"é".repeat(128), 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
    }

    #[test]
    fn webhook_event_row_cap_preserves_processing_and_fails_closed_when_full() {
        let store = StateStore::open_in_memory().unwrap();
        // Fill cap = 3 with one active `processing` row and two terminal rows.
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "proc-1", 10, 600, 3)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "done-1", 20, 600, 3)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            store
                .finish_webhook_event("webhook", "done-1", WebhookEventStatus::Completed, 21)
                .unwrap()
        );
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "done-2", 30, 600, 3)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            store
                .finish_webhook_event("webhook", "done-2", WebhookEventStatus::Failed, 31)
                .unwrap()
        );

        // Unexpired terminal rows must NEVER be evicted before TTL; return CapacityExceeded.
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "proc-2", 40, 600, 3)
                .unwrap(),
            WebhookEventClaim::CapacityExceeded
        );
        for retained in ["proc-1", "done-1", "done-2"] {
            assert_eq!(
                store
                    .claim_webhook_event_with_cap("webhook", retained, 40, 600, 3)
                    .unwrap(),
                WebhookEventClaim::Duplicate,
                "unexpired row {retained} must remain intact"
            );
        }

        // Once `done-1` (created_at=20) expires at now=621 (ttl=600), it is pruned and
        // `proc-2` can be claimed while `proc-1` and `done-2` remain intact.
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "proc-2", 621, 600, 3)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        // Once `done-2` (created_at=30) expires at now=631, it is pruned and `proc-3` is claimed.
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "proc-3", 631, 600, 3)
                .unwrap(),
            WebhookEventClaim::Claimed
        );

        // Now all 3 rows are active `processing` (`proc-1`, `proc-2`, `proc-3`).
        // A new claim must fail closed with CapacityExceeded without evicting any row,
        // even far past TTL.
        assert_eq!(
            store
                .claim_webhook_event_with_cap("webhook", "overflow", 10_000, 600, 3)
                .unwrap(),
            WebhookEventClaim::CapacityExceeded
        );
        for active in ["proc-1", "proc-2", "proc-3"] {
            assert_eq!(
                store
                    .claim_webhook_event_with_cap("webhook", active, 10_000, 600, 3)
                    .unwrap(),
                WebhookEventClaim::Duplicate,
                "active processing row {active} must remain intact"
            );
        }
    }

    #[test]
    fn schema_v8_through_v11_upgrade_v7_databases() {
        assert_eq!(SCHEMA_VERSION, 31);
        let directory = tempdir().unwrap();
        let database = directory.path().join("state.db");
        {
            let store = StateStore::open(&database).unwrap();
            store.create_session(&test_session("migration-v7")).unwrap();
        }
        let connection = Connection::open(&database).unwrap();
        let response_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name = 'responses'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(response_tables, 1);
        connection
            .execute_batch(
                "DROP TABLE responses;
                 DROP TABLE detached_results;
                 DROP TABLE steer_evidence;
                 DROP TABLE session_compression_locks;
                 DELETE FROM schema_version WHERE version >= 8;",
            )
            .unwrap();
        drop(connection);

        let store = StateStore::open(&database).unwrap();
        let response = StoredResponse {
            id: "migrated-response".to_owned(),
            session_id: SessionId("migration-v7".to_owned()),
            model: "test-model".to_owned(),
            status: "completed".to_owned(),
            payload_json: "{\"ok\":true}".to_owned(),
            created_at: OffsetDateTime::now_utc(),
        };
        store.save_response(&response).unwrap();
        assert_eq!(
            store.get_response("migrated-response").unwrap(),
            Some(response)
        );
        drop(store);

        let connection = Connection::open(&database).unwrap();
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        let display_kind_columns: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('messages') WHERE name = 'display_kind'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(display_kind_columns, 1);
        let origin_columns: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('sessions')
                 WHERE name IN ('user_id', 'chat_id', 'chat_type')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(origin_columns, 3);
        let detached_results_table: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name = 'detached_results'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(detached_results_table, 1);
        let index_count: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'index' AND name = 'idx_responses_session_created'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(index_count, 1);
        let compression_lock_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master
                 WHERE type = 'table' AND name = 'session_compression_locks'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(compression_lock_tables, 1);
    }

    #[test]
    fn fork_session_copies_transcript_as_a_searchable_root() {
        let store = StateStore::open_in_memory().unwrap();
        let mut source = test_session("fork-source");
        source.usage = TokenUsage {
            input_tokens: 41,
            output_tokens: 9,
            ..TokenUsage::default()
        };
        store.create_session(&source).unwrap();
        let first = Message::user("first branchmarker");
        let second = Message::assistant(
            "second branchmarker",
            Some("reasoning preserved".to_owned()),
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "lookup".to_owned(),
                arguments: serde_json::json!({"key": "value"}),
            }],
        );
        store.append_message(&source.id, &first).unwrap();
        store.append_message(&source.id, &second).unwrap();
        let original_messages = store.load_messages(&source.id).unwrap();

        let forked = store
            .fork_session(&source.id, Some("  Branch title  "))
            .unwrap();
        assert_ne!(forked.id, source.id);
        assert_eq!(forked.title, "Branch title");
        assert_eq!(forked.parent_session_id, None);
        assert_eq!(forked.platform, source.platform);
        assert_eq!(forked.provider, source.provider);
        assert_eq!(forked.model, source.model);
        assert_eq!(forked.cwd, source.cwd);
        assert_eq!(forked.usage, TokenUsage::default());
        assert_eq!(forked.message_count, original_messages.len());
        assert!(
            store
                .list_sessions(10, 0)
                .unwrap()
                .iter()
                .any(|session| session.id == forked.id)
        );
        assert_eq!(store.load_messages(&forked.id).unwrap(), original_messages);
        assert_ne!(
            store
                .search_session(&forked.id, "branchmarker", 10)
                .unwrap()
                .len(),
            0
        );

        let fallback = store.fork_session(&source.id, Some("   ")).unwrap();
        assert_eq!(fallback.title, "Session fork-source (fork)");
        let long_title = "x".repeat(250);
        let bounded = store.fork_session(&source.id, Some(&long_title)).unwrap();
        assert_eq!(bounded.title.chars().count(), 200);
        assert!(matches!(
            store.fork_session(&SessionId("missing".to_owned()), None),
            Err(HermesError::NotFound(_))
        ));
    }

    #[test]
    fn delete_messages_after_updates_count_and_fts_index() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("truncate");
        store.create_session(&session).unwrap();
        for message in [
            Message::user("keptmarker one"),
            Message::assistant("keptmarker two", None, Vec::new()),
            Message::user("removedmarker three"),
        ] {
            store.append_message(&session.id, &message).unwrap();
        }

        assert_eq!(store.delete_messages_after(&session.id, 2).unwrap(), 1);
        let remaining = store.load_messages(&session.id).unwrap();
        assert_eq!(remaining.len(), 2);
        assert!(
            remaining
                .iter()
                .all(|message| message.content != "removedmarker three")
        );
        assert_eq!(
            store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            2
        );
        assert_ne!(
            store
                .search_session(&session.id, "keptmarker", 10)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            store
                .search_session(&session.id, "removedmarker", 10)
                .unwrap()
                .len(),
            0
        );
        assert!(matches!(
            store.delete_messages_after(&session.id, -1),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.delete_messages_after(&session.id, 0).unwrap(), 2);
        let updated_after_clear = store.get_session(&session.id).unwrap().unwrap().updated_at;
        assert_eq!(store.delete_messages_after(&session.id, 0).unwrap(), 0);
        assert_eq!(
            store.get_session(&session.id).unwrap().unwrap().updated_at,
            updated_after_clear
        );
        assert_eq!(store.load_messages(&session.id).unwrap().len(), 0);
        assert_eq!(
            store
                .get_session(&session.id)
                .unwrap()
                .unwrap()
                .message_count,
            0
        );
        assert!(matches!(
            store.delete_messages_after(&SessionId("missing".to_owned()), 0),
            Err(HermesError::NotFound(_))
        ));
    }

    #[test]
    fn stored_responses_roundtrip_validate_and_cascade() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session("responses");
        store.create_session(&session).unwrap();
        let response = StoredResponse {
            id: "response-1".to_owned(),
            session_id: session.id.clone(),
            model: "test-model".to_owned(),
            status: "completed".to_owned(),
            payload_json: "{\"output\":\"hello\"}".to_owned(),
            created_at: OffsetDateTime::now_utc(),
        };
        store.save_response(&response).unwrap();
        assert_eq!(
            store.get_response("response-1").unwrap(),
            Some(response.clone())
        );

        assert!(matches!(
            store.save_response(&response),
            Err(HermesError::Conflict(_))
        ));
        let missing_session = StoredResponse {
            id: "response-missing-session".to_owned(),
            session_id: SessionId("no-such-session".to_owned()),
            ..response.clone()
        };
        assert!(matches!(
            store.save_response(&missing_session),
            Err(HermesError::NotFound(_))
        ));
        let too_long_field = "a".repeat(257);
        for invalid in [
            StoredResponse {
                id: too_long_field.clone(),
                ..response.clone()
            },
            StoredResponse {
                session_id: SessionId(too_long_field.clone()),
                ..response.clone()
            },
            StoredResponse {
                model: too_long_field.clone(),
                ..response.clone()
            },
            StoredResponse {
                status: too_long_field,
                ..response.clone()
            },
            StoredResponse {
                id: "bad\nid".to_owned(),
                ..response.clone()
            },
            StoredResponse {
                model: "bad\0model".to_owned(),
                ..response.clone()
            },
            StoredResponse {
                status: "done\r".to_owned(),
                ..response
            },
        ] {
            assert!(matches!(
                store.save_response(&invalid),
                Err(HermesError::Validation(_))
            ));
        }

        let oversize = StoredResponse {
            id: "response-oversize".to_owned(),
            session_id: session.id.clone(),
            model: "test-model".to_owned(),
            status: "completed".to_owned(),
            payload_json: "x".repeat(2 * 1024 * 1024 + 1),
            created_at: OffsetDateTime::now_utc(),
        };
        assert!(matches!(
            store.save_response(&oversize),
            Err(HermesError::Validation(_))
        ));
        assert!(store.get_response("response-oversize").unwrap().is_none());
        assert!(store.delete_response("response-1").unwrap());
        assert!(!store.delete_response("response-1").unwrap());

        let cascaded = StoredResponse {
            id: "response-cascade".to_owned(),
            session_id: session.id.clone(),
            model: "test-model".to_owned(),
            status: "completed".to_owned(),
            payload_json: "{\"output\":\"cascade\"}".to_owned(),
            created_at: OffsetDateTime::now_utc(),
        };
        store.save_response(&cascaded).unwrap();
        assert!(store.delete_session(&session.id).unwrap());
        assert!(store.get_response("response-cascade").unwrap().is_none());
    }

    #[test]
    fn open_work_partial_indexes_cover_running_delegations_and_unsettled_admissions() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("open-work-indexes.db");
        {
            let store = StateStore::open(&database).unwrap();
            store.create_session(&test_session("indexed")).unwrap();
        }
        let mut connection = Connection::open(&database).unwrap();
        let transaction = connection.transaction().unwrap();
        for index in 0..32_i32 {
            let state = if index < 3 { "running" } else { "completed" };
            transaction
                .execute(
                    "INSERT INTO async_delegations (delegation_id, state, dispatched_at, updated_at, task_json) VALUES (?1, ?2, ?3, ?3, '{}')",
                    rusqlite::params![format!("delegation-{index:02}"), state, f64::from(index)],
                )
                .unwrap();
            let state = if index < 3 { "queued" } else { "settled" };
            transaction
                .execute(
                    "INSERT INTO lost_turn_admissions (session_id, admission_id, text, state, created_at, updated_at) VALUES ('indexed', ?1, 'payload', ?2, ?3, ?3)",
                    rusqlite::params![format!("admission-{index:02}"), state, i64::from(index)],
                )
                .unwrap();
        }
        transaction.commit().unwrap();
        // Representative statistics let SQLite prefer the selective partial
        // indexes for the unsettled list as well as the count.
        connection.execute_batch("ANALYZE;").unwrap();

        let running_plan = explain_query_plan(
            &connection,
            "SELECT delegation_id, parent_session_id, task_json FROM async_delegations WHERE state = 'running' ORDER BY dispatched_at DESC LIMIT 512",
        );
        assert!(
            running_plan
                .iter()
                .any(|step| step.contains("idx_async_delegations_running")),
            "running delegation query did not use the partial index: {running_plan:?}"
        );
        assert!(
            !running_plan
                .iter()
                .any(|step| step.contains("USE TEMP B-TREE FOR ORDER BY")),
            "running delegation query required a temporary sort: {running_plan:?}"
        );

        let count_plan = explain_query_plan(
            &connection,
            "SELECT COUNT(*) FROM lost_turn_admissions WHERE state <> 'settled'",
        );
        assert!(
            count_plan
                .iter()
                .any(|step| step.contains("idx_lost_turn_admissions_unsettled")),
            "unsettled count did not use the partial index: {count_plan:?}"
        );

        let list_plan = explain_query_plan(
            &connection,
            "SELECT session_id, admission_id, text, state, created_at, updated_at FROM lost_turn_admissions WHERE state <> 'settled' ORDER BY created_at ASC, rowid ASC, session_id ASC, admission_id ASC LIMIT 10000",
        );
        assert!(
            list_plan
                .iter()
                .any(|step| step.contains("idx_lost_turn_admissions_unsettled")),
            "unsettled list did not use the partial index: {list_plan:?}"
        );
        assert!(
            !list_plan
                .iter()
                .any(|step| step.contains("USE TEMP B-TREE FOR ORDER BY")),
            "unsettled list required a temporary sort: {list_plan:?}"
        );
    }

    #[test]
    fn v23_to_v24_upgrade_installs_open_work_indexes_without_data_loss() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("v23-open-work.db");
        {
            let store = StateStore::open(&database).unwrap();
            store.create_session(&test_session("open-work")).unwrap();
        }
        {
            let connection = Connection::open(&database).unwrap();
            connection
                .execute_batch(
                    "INSERT INTO async_delegations (delegation_id, state, dispatched_at, updated_at, task_json) VALUES ('dispatch-a', 'running', 10.0, 10.0, '{}'), ('dispatch-b', 'running', 30.0, 30.0, '{}'), ('dispatch-settled', 'completed', 50.0, 50.0, '{}');
                     INSERT INTO lost_turn_admissions (session_id, admission_id, text, state, created_at, updated_at) VALUES ('open-work', 'turn-late', 'late', 'queued', 30, 30), ('open-work', 'turn-tie-first', 'first', 'running', 10, 11), ('open-work', 'turn-tie-second', 'second', 'unknown', 10, 12), ('open-work', 'turn-settled', 'settled', 'settled', 5, 5);
                     DROP INDEX IF EXISTS idx_async_delegations_running;
                     DROP INDEX IF EXISTS idx_lost_turn_admissions_unsettled;
                     DELETE FROM schema_version WHERE version > 23;",
                )
                .unwrap();
            assert_eq!(max_schema_version(&connection), 23);
        }

        assert_eq!(SCHEMA_VERSION, 31);
        let store = StateStore::open(&database).unwrap();
        let inflight = store.list_inflight_delegations().unwrap();
        assert_eq!(
            inflight
                .iter()
                .map(|row| row.delegation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["dispatch-b", "dispatch-a"]
        );
        let unsettled = store.list_unsettled_lost_turn_admissions().unwrap();
        assert_eq!(
            unsettled
                .iter()
                .map(|row| row.admission_id.as_str())
                .collect::<Vec<_>>(),
            vec!["turn-tie-first", "turn-tie-second", "turn-late"]
        );
        drop(store);

        let connection = Connection::open(&database).unwrap();
        assert_eq!(max_schema_version(&connection), SCHEMA_VERSION);
        for index in [
            "idx_async_delegations_running",
            "idx_lost_turn_admissions_unsettled",
        ] {
            let found: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1",
                    rusqlite::params![index],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(found, 1, "missing index {index}");
        }
        assert_eq!(
            query_strings(
                &connection,
                "SELECT delegation_id FROM async_delegations ORDER BY delegation_id"
            )
            .join(","),
            "dispatch-a,dispatch-b,dispatch-settled"
        );
        assert_eq!(
            query_strings(
                &connection,
                "SELECT admission_id FROM lost_turn_admissions ORDER BY admission_id"
            )
            .join(","),
            "turn-late,turn-settled,turn-tie-first,turn-tie-second"
        );
    }
}
