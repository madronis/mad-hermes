//! Idempotent SQLite schema initialization and forward migrations.
//!
//! The schema version is tracked in a dedicated `schema_version` table rather
//! than `PRAGMA user_version`, keeping migration history inspectable and
//! allowing transactional DDL upgrades.
//!
//! Database ownership is recorded in SQLite's `PRAGMA application_id` header
//! field. Initialization fails closed before any DDL or migration when a
//! database belongs to another application (for example an upstream Python
//! `state.db`) instead of migrating it in place.
//!
//! Every database also carries a random `database_id` in
//! `store_instance_meta`, written once by the first opener and never
//! overwritten, so a reader can prove it attached to the same database the
//! writer opened rather than another valid Hermes database.

use hermes_core::{HermesError, HermesResult};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

/// Current on-disk SQLite schema version.
pub const SCHEMA_VERSION: i64 = 31;

/// SQLite `PRAGMA application_id` magic for Rust `hermes-storage` databases.
///
/// The value spells `"HRMS"` (`0x48 0x52 0x4D 0x53`) in ASCII. SQLite stores
/// `application_id` in the database header; checking it before any DDL or
/// migration prevents this binary from rewriting a `state.db` owned by another
/// application (such as the upstream Python `hermes-agent`).
pub const HERMES_RUST_APPLICATION_ID: i32 = 0x4852_4D53;

/// Connection-local busy timeout installed before any journal-mode change.
const BUSY_TIMEOUT_PRAGMA: &str = "PRAGMA busy_timeout = 5000;";

/// Other connection-local pragmas that never write to the database file.
const CONNECTION_PRAGMAS: &str = "PRAGMA foreign_keys = ON;";

/// Pragmas that persist database state or configure the pager after the
/// read-only ownership preflight has accepted the file. The busy timeout above
/// is already active, so the WAL switch waits out a concurrent initializer
/// instead of failing immediately.
const JOURNAL_PRAGMAS: &str = "
PRAGMA journal_mode = WAL;
PRAGMA synchronous = FULL;
";

/// User table names created by the Rust Hermes schema, including FTS5 shadow
/// tables. Legacy databases without `application_id` are accepted only when
/// every user table belongs to this set.
const RUST_USER_TABLES: &[&str] = &[
    "schema_version",
    "sessions",
    "messages",
    "messages_fts",
    "messages_fts_config",
    "messages_fts_content",
    "messages_fts_data",
    "messages_fts_docsize",
    "messages_fts_idx",
    "messages_archive",
    "messages_archive_fts",
    "messages_archive_fts_config",
    "messages_archive_fts_content",
    "messages_archive_fts_data",
    "messages_archive_fts_docsize",
    "messages_archive_fts_idx",
    "session_compressions",
    "session_compression_locks",
    "removed_message_identities",
    "lost_turn_admissions",
    "message_absorbed_identities",
    "session_stops",
    "memories",
    "cron_jobs",
    "cron_runs",
    "cron_unreachable_retries",
    "cron_redelivery_settlements",
    "webhook_events",
    "responses",
    "detached_results",
    "steer_evidence",
    "async_delegations",
    "store_instance_meta",
    "message_uid_rows",
    "state_meta",
];

/// Key of the per-database random identity row in `store_instance_meta`.
const DATABASE_ID_KEY: &str = "database_id";

/// Unversioned, idempotent table for per-database identity, created on every
/// open so fresh and upgraded databases alike carry it.
const STORE_INSTANCE_META_SQL: &str = "
CREATE TABLE IF NOT EXISTS store_instance_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
";

/// Sessions and messages tables: the head of the v1 creation SQL.
const MIGRATION_V1_HEAD: &str = "
CREATE TABLE IF NOT EXISTS sessions (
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

CREATE TABLE IF NOT EXISTS messages (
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
";

/// DDL creating the `messages_fts` FTS5 virtual table. The single source of
/// truth shared by schema initialization and the FTS self-repair in
/// [`crate::store::StateStore::repair_fts_index`], so the rebuilt index can
/// never drift from the migrated one.
pub(crate) const FTS_VIRTUAL_TABLE_SQL: &str = "
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    session_id UNINDEXED,
    content,
    tokenize='porter unicode61'
);
";

/// Remaining v1 tables, following the FTS virtual table.
const MIGRATION_V1_TAIL_TABLES: &str = "
CREATE TABLE IF NOT EXISTS session_compressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    before_count INTEGER NOT NULL,
    after_count INTEGER NOT NULL,
    summary_note TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_stops (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    stopped_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    key TEXT NOT NULL,
    content TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(scope, key)
);

CREATE TABLE IF NOT EXISTS cron_jobs (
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

CREATE TABLE IF NOT EXISTS cron_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES cron_jobs(id) ON DELETE CASCADE,
    started_at TEXT NOT NULL,
    finished_at TEXT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL
);
";

/// Indexes created with the v1 tables.
const MIGRATION_V1_INDEXES: &str = "
CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON sessions(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_parent
    ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_messages_session_seq
    ON messages(session_id, seq, id);
CREATE INDEX IF NOT EXISTS idx_compressions_session
    ON session_compressions(session_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_memories_scope_updated
    ON memories(scope, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_cron_runs_job_started
    ON cron_runs(job_id, started_at DESC, id DESC);
";

/// DDL creating the insert trigger that keeps `messages_fts` in step with
/// `messages`. The single source of truth shared by schema initialization
/// and the FTS self-repair in [`crate::store::StateStore::repair_fts_index`],
/// so the rebuilt triggers can never drift from the migrated ones.
pub(crate) const FTS_TRIGGER_AFTER_INSERT_SQL: &str = "
CREATE TRIGGER IF NOT EXISTS messages_fts_after_insert
AFTER INSERT ON messages
BEGIN
    INSERT INTO messages_fts(rowid, session_id, content)
    VALUES (new.id, new.session_id, new.content);
END;
";

/// DDL creating the delete trigger that keeps `messages_fts` in step with
/// `messages`. The single source of truth shared by schema initialization
/// and the FTS self-repair in [`crate::store::StateStore::repair_fts_index`].
pub(crate) const FTS_TRIGGER_AFTER_DELETE_SQL: &str = "
CREATE TRIGGER IF NOT EXISTS messages_fts_after_delete
AFTER DELETE ON messages
BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
END;
";

/// DDL creating the update trigger that keeps `messages_fts` in step with
/// `messages`. The single source of truth shared by schema initialization
/// and the FTS self-repair in [`crate::store::StateStore::repair_fts_index`].
pub(crate) const FTS_TRIGGER_AFTER_UPDATE_SQL: &str = "
CREATE TRIGGER IF NOT EXISTS messages_fts_after_update
AFTER UPDATE OF session_id, content ON messages
BEGIN
    DELETE FROM messages_fts WHERE rowid = old.id;
    INSERT INTO messages_fts(rowid, session_id, content)
    VALUES (new.id, new.session_id, new.content);
END;
";

/// The three FTS sync triggers as one executable batch, composed from the
/// per-trigger DDL so schema initialization, the FTS self-repair, and the
/// self-repair's trigger-admission check all share one source of truth.
pub(crate) fn fts_triggers_sql() -> String {
    format!(
        "{FTS_TRIGGER_AFTER_INSERT_SQL}{FTS_TRIGGER_AFTER_DELETE_SQL}\
         {FTS_TRIGGER_AFTER_UPDATE_SQL}"
    )
}

/// Names of the three `messages` triggers that keep `messages_fts` current.
/// The self-repair drops and recreates exactly these.
pub(crate) const FTS_TRIGGER_NAMES: [&str; 3] = [
    "messages_fts_after_insert",
    "messages_fts_after_delete",
    "messages_fts_after_update",
];

/// Names of the five FTS5 shadow tables backing `messages_fts`. Owned by the
/// virtual table (a `DROP TABLE messages_fts` removes them with it); listed
/// separately so the self-repair can remove exact-name orphans when the
/// virtual table itself is already gone. Keep in sync with
/// [`RUST_USER_TABLES`], which admits exactly these names.
pub(crate) const FTS5_SHADOW_TABLES: [&str; 5] = [
    "messages_fts_config",
    "messages_fts_content",
    "messages_fts_data",
    "messages_fts_docsize",
    "messages_fts_idx",
];

/// The full v1 creation SQL: tables, the `messages_fts` virtual table between
/// the core and remaining tables, indexes, and the FTS sync triggers,
/// composed from the shared DDL consts so schema initialization and FTS
/// self-repair can never drift apart.
fn migration_v1_sql() -> String {
    format!(
        "{MIGRATION_V1_HEAD}{FTS_VIRTUAL_TABLE_SQL}{MIGRATION_V1_TAIL_TABLES}\
         {MIGRATION_V1_INDEXES}{}",
        fts_triggers_sql()
    )
}

const MIGRATION_V2: &str = "
DROP INDEX IF EXISTS idx_sessions_updated_at;
CREATE INDEX idx_sessions_updated_at
    ON sessions(updated_at DESC, id DESC);
";

const MIGRATION_V3: &str = "
ALTER TABLE cron_jobs ADD COLUMN schedule_generation INTEGER NOT NULL DEFAULT 0;
";

const MIGRATION_V4: &str = "
CREATE TABLE IF NOT EXISTS session_stops (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    stopped_at TEXT NOT NULL
);
";

const MIGRATION_V5: &str = "
CREATE TABLE IF NOT EXISTS webhook_events (
    platform TEXT NOT NULL,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (platform, event_id)
);

CREATE INDEX IF NOT EXISTS idx_webhook_events_created_at
    ON webhook_events(created_at);
";

const MIGRATION_V6: &str = "
CREATE INDEX IF NOT EXISTS idx_webhook_events_status_created_at
    ON webhook_events(status, created_at);
";

const MIGRATION_V7: &str = "
ALTER TABLE cron_jobs ADD COLUMN in_flight_until TEXT NULL;
";

const MIGRATION_V8: &str = "
CREATE TABLE IF NOT EXISTS responses (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_responses_session_created
    ON responses(session_id, created_at DESC);
";

const MIGRATION_V9: &str = "
CREATE TABLE IF NOT EXISTS detached_results (
    result_key TEXT PRIMARY KEY,
    session_id TEXT NULL,
    payload_sha256 TEXT NOT NULL,
    recorded_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detached_results_recorded_at
    ON detached_results(recorded_at);
";

const MIGRATION_V10_COLUMN: &str = "
ALTER TABLE messages ADD COLUMN message_uid TEXT NULL;
";

const MIGRATION_V10_BACKFILL: &str = "
UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE message_uid IS NULL;
CREATE INDEX IF NOT EXISTS idx_messages_session_uid
    ON messages(session_id, message_uid) WHERE message_uid IS NOT NULL;
";

const MIGRATION_V11_COLUMN: &str = "
ALTER TABLE messages ADD COLUMN display_kind TEXT NULL;
";

const MIGRATION_V12_COLUMNS: [(&str, &str); 3] = [
    (
        "user_id",
        "ALTER TABLE sessions ADD COLUMN user_id TEXT NULL;",
    ),
    (
        "chat_id",
        "ALTER TABLE sessions ADD COLUMN chat_id TEXT NULL;",
    ),
    (
        "chat_type",
        "ALTER TABLE sessions ADD COLUMN chat_type TEXT NULL;",
    ),
];

const MIGRATION_V13_WEBHOOK_EVENTS: &str = "
CREATE TABLE IF NOT EXISTS webhook_events (
    platform TEXT NOT NULL,
    event_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    reply_json TEXT NULL,
    delivery_status TEXT NOT NULL DEFAULT 'pending',
    destination TEXT NULL,
    PRIMARY KEY (platform, event_id)
);
";

const MIGRATION_V13_COLUMNS: [(&str, &str); 3] = [
    (
        "reply_json",
        "ALTER TABLE webhook_events ADD COLUMN reply_json TEXT NULL;",
    ),
    (
        "delivery_status",
        "ALTER TABLE webhook_events ADD COLUMN delivery_status TEXT NOT NULL DEFAULT 'pending';",
    ),
    (
        "destination",
        "ALTER TABLE webhook_events ADD COLUMN destination TEXT NULL;",
    ),
];

const MIGRATION_V13_INDEXES: &str = "
CREATE INDEX IF NOT EXISTS idx_webhook_events_created_at
    ON webhook_events(created_at);
CREATE INDEX IF NOT EXISTS idx_webhook_events_status_created_at
    ON webhook_events(status, created_at);
";

const MIGRATION_V13_BACKFILL: &str = "
UPDATE webhook_events SET delivery_status = 'legacy_unknown'
WHERE status = 'completed' AND delivery_status = 'pending';
UPDATE webhook_events SET delivery_status = 'failed'
WHERE status = 'failed' AND delivery_status = 'pending';
";

const MIGRATION_V14_STEER_EVIDENCE: &str = "
CREATE TABLE IF NOT EXISTS steer_evidence (
    admission_id TEXT PRIMARY KEY,
    evidence TEXT NOT NULL CHECK (evidence IN ('consumed', 'needs_confirmation', 'unknown')),
    settled_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_steer_evidence_settled_at
    ON steer_evidence(settled_at);
";

/// Durable compression leases: at most one live in-flight context compression
/// per session. `expires_at` is wall-clock Unix milliseconds and a lease is
/// live only while it lies in the future; an expired row stays until its
/// holder releases it or a successor reclaims it by TTL, and no refresh or
/// commit ever revives it.
const MIGRATION_V15: &str = "
CREATE TABLE IF NOT EXISTS session_compression_locks (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    holder TEXT NOT NULL,
    acquired_at TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
";

const MIGRATION_V16_COLUMN: &str = "
ALTER TABLE messages ADD COLUMN display_metadata TEXT NULL;
";

/// Session tool definitions and execution-owner metadata frozen for resume.
const MIGRATION_V17_COLUMN: &str = "
ALTER TABLE sessions ADD COLUMN tools TEXT NULL;
";

/// Tombstones of transcript identities a takeback removed.
///
/// `/retry` and a rewind delete rows in one transaction; the identities those
/// rows stood for are recorded here so a display read can resolve which live
/// occurrences (a copy carried into a compression child, an equal anonymous
/// lookalike) must stay hidden. `identity` is the row's durable `message_uid`
/// when it carried one and `row:<id>` otherwise; `row_id` keeps the original
/// row's position in the recency ordering, so a newer live copy of the same
/// identity still supersedes the tombstone.
///
/// The ledger stores only compact SHA-256 digests of the removed payload
/// columns plus identity and timestamp metadata, never the deleted plaintext:
/// pairing an equal lookalike compares hashes, and a removed row's content is
/// not retained. Every entry of one takeback shares its `takeback_seq`, so the
/// retention prune orders whole takebacks by recency and never drops part of
/// one.
const MIGRATION_V18: &str = "
CREATE TABLE IF NOT EXISTS removed_message_identities (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    identity TEXT NOT NULL,
    row_id INTEGER NOT NULL,
    message_uid TEXT NULL,
    takeback_seq INTEGER NOT NULL DEFAULT 1,
    role TEXT NULL,
    content_sha256 TEXT NULL,
    tool_call_id TEXT NULL,
    tool_name TEXT NULL,
    tool_calls_sha256 TEXT NULL,
    created_at TEXT NULL,
    removed_at INTEGER NOT NULL,
    PRIMARY KEY (session_id, identity)
);
CREATE INDEX IF NOT EXISTS idx_removed_identities_session_removed_at
    ON removed_message_identities(session_id, removed_at);
";

/// Durable lost-turn admission queue.
///
/// A webhook message that queues behind a session's lost turn is persisted
/// here before its webhook event is acknowledged, so a process restart
/// rehydrates the queue instead of losing the message to webhook dedupe.
/// Terminal admissions are deleted when they settle; `running` marks a
/// claimed admission a drain is executing, which a boot recovery requeues
/// because the executor is gone.
const MIGRATION_V19_LOST_TURNS: &str = "
CREATE TABLE IF NOT EXISTS lost_turn_admissions (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    admission_id TEXT NOT NULL,
    text TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('queued', 'running', 'unknown', 'settled')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (session_id, admission_id)
);
CREATE INDEX IF NOT EXISTS idx_lost_turn_admissions_updated_at
    ON lost_turn_admissions(updated_at);
CREATE INDEX IF NOT EXISTS idx_lost_turn_admissions_unsettled
    ON lost_turn_admissions(created_at ASC)
    WHERE state <> 'settled';
";

/// Durable identity absorption recorded by an in-place compaction.
///
/// When a compaction summary carrier replaces the covered rows it summarized,
/// the carrier's durable identity comes to stand for every covered row's
/// `message_uid`. Display reads attach these `absorbed_uids` to the carrier so
/// an absorbed copy can revive under its new carrier, and a later takeback of
/// the carrier takes every absorbed part back.
const MIGRATION_V19_ABSORBED: &str = "
CREATE TABLE IF NOT EXISTS message_absorbed_identities (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    carrier_uid TEXT NOT NULL,
    absorbed_uid TEXT NOT NULL,
    absorbed_at INTEGER NOT NULL,
    PRIMARY KEY (session_id, carrier_uid, absorbed_uid)
);
CREATE INDEX IF NOT EXISTS idx_absorbed_identities_session
    ON message_absorbed_identities(session_id, carrier_uid);
";

/// Durable async-delegation ledger used by the gateway roster and fan-out
/// history readers. ``task_json`` keeps the dispatch manifest (task indexes,
/// keys, and per-call task lists); ``result_json`` keeps the settled outcomes.
/// The row outlives a process or renderer reload so a fan-out card can still
/// settle its finished children.
const MIGRATION_V20_ASYNC_DELEGATIONS: &str = "
CREATE TABLE IF NOT EXISTS async_delegations (
    delegation_id TEXT PRIMARY KEY,
    origin_session TEXT NOT NULL DEFAULT '',
    origin_ui_session_id TEXT NOT NULL DEFAULT '',
    parent_session_id TEXT,
    state TEXT NOT NULL,
    dispatched_at REAL NOT NULL,
    completed_at REAL,
    updated_at REAL NOT NULL,
    event_json TEXT,
    result_json TEXT,
    delivery_state TEXT NOT NULL DEFAULT 'pending',
    delivery_attempts INTEGER NOT NULL DEFAULT 0,
    delivered_at REAL,
    owner_pid INTEGER,
    owner_started_at INTEGER,
    task_json TEXT,
    delivery_claim TEXT,
    delivery_claimed_at REAL,
    origin_session_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_async_delegations_parent_completed
    ON async_delegations(parent_session_id, completed_at DESC);
CREATE INDEX IF NOT EXISTS idx_async_delegations_origin_completed
    ON async_delegations(origin_ui_session_id, completed_at DESC);
CREATE INDEX IF NOT EXISTS idx_async_delegations_running
    ON async_delegations(dispatched_at DESC) WHERE state = 'running';
";

/// Compaction-retired originals kept for recall and search.
///
/// Rows removed from the live transcript by an in-place compaction are copied
/// here with their original row id, so recall windows and nearest-id lookups
/// can still reach their full text while live reads stay unchanged. The
/// matching FTS5 index keeps archived words searchable without crowding live
/// hits.
const MIGRATION_V21_RECALL_ARCHIVE: &str = "
CREATE TABLE IF NOT EXISTS messages_archive (
    archive_id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_id INTEGER NOT NULL,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    reasoning TEXT NULL,
    tool_calls_json TEXT NULL,
    tool_call_id TEXT NULL,
    tool_name TEXT NULL,
    created_at TEXT NOT NULL,
    message_uid TEXT NULL,
    display_kind TEXT NULL,
    display_metadata TEXT NULL,
    archived_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_archive_session_original
    ON messages_archive(session_id, original_id DESC);
CREATE INDEX IF NOT EXISTS idx_messages_archive_session_uid
    ON messages_archive(session_id, message_uid);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_archive_fts USING fts5(
    session_id UNINDEXED,
    content,
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS messages_archive_fts_after_insert
AFTER INSERT ON messages_archive
BEGIN
    INSERT INTO messages_archive_fts(rowid, session_id, content)
    VALUES (new.archive_id, new.session_id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_archive_fts_after_delete
AFTER DELETE ON messages_archive
BEGIN
    DELETE FROM messages_archive_fts WHERE rowid = old.archive_id;
END;

CREATE TRIGGER IF NOT EXISTS messages_archive_fts_after_update
AFTER UPDATE OF session_id, content ON messages_archive
BEGIN
    DELETE FROM messages_archive_fts WHERE rowid = old.archive_id;
    INSERT INTO messages_archive_fts(rowid, session_id, content)
    VALUES (new.archive_id, new.session_id, new.content);
END;
";

/// Provider usage at a durable transcript position, owned by the agent.
const MIGRATION_V22_USAGE_ANCHOR: &str = "
ALTER TABLE sessions ADD COLUMN usage_anchor TEXT NULL;
";

/// Epoch seconds when the currently running turn started, or NULL while idle.
const MIGRATION_V23_TURN_CLOCK: &str = "
ALTER TABLE sessions ADD COLUMN turn_started_at REAL NULL;
";

/// Monotonic counter that lets a turn clock lease prove it still owns its
/// start value. Every acquire and every clear bumps the counter, so a stale
/// lease cannot match a replacement turn that reuses the same start value
/// after an idle (NULL) transition.
const MIGRATION_V23_TURN_CLOCK_GENERATION: &str = "
ALTER TABLE sessions ADD COLUMN turn_clock_generation INTEGER NOT NULL DEFAULT 0;
";

/// Partial indexes over open work rows in the delegation and lost-turn
/// ledgers.
///
/// Running delegations and unsettled lost-turn admissions stay a small slice
/// of tables that retain every settled row, so each index covers only the rows
/// its open-work lookups can return. Every entry pairs the indexed table with
/// its DDL so the v24 migration can skip a table that a partial migration
/// fixture omits.
const MIGRATION_V24_OPEN_WORK_INDEXES: [(&str, &str); 2] = [
    (
        "async_delegations",
        "CREATE INDEX IF NOT EXISTS idx_async_delegations_running
            ON async_delegations(dispatched_at DESC) WHERE state = 'running';",
    ),
    (
        "lost_turn_admissions",
        "CREATE INDEX IF NOT EXISTS idx_lost_turn_admissions_unsettled
            ON lost_turn_admissions(created_at ASC)
            WHERE state <> 'settled';",
    ),
];

/// Durable lineage kind for a session row: `compression` marks a real
/// compression continuation and any other label marks an explicit fork
/// child, so the continuation verdict never has to guess from the inherited
/// `platform` label alone. A NULL kind leaves legacy and unmarked rows on the
/// platform-label fallback.
const MIGRATION_V25_LINEAGE_KIND: &str = "
ALTER TABLE sessions ADD COLUMN lineage_kind TEXT NULL;
";

/// Provenance of a session's title: `derived`, `llm`, or `user`.
///
/// Legacy rows keep a NULL source. A non-empty legacy title ranks like a
/// user-authored name so automatic titling never overwrites it.
const MIGRATION_V26_TITLE_SOURCE: &str = "
ALTER TABLE sessions ADD COLUMN title_source TEXT NULL;
";

/// Hidden marker for a session row, including the canonical hidden `Bot Chat`
/// whose exact title is its identity.
const MIGRATION_V26_SESSION_HIDDEN: &str = "
ALTER TABLE sessions ADD COLUMN hidden INTEGER NOT NULL DEFAULT 0;
";

/// Durable automatic re-run ladder for a cron job whose model was unreachable.
///
/// At most one row per job records how many re-runs were already scheduled for
/// the occurrence being retried and when the pending re-run fires, so a
/// scheduler that restarts resumes the ladder at the next rung instead of
/// starting over at the first one. The row says nothing about the job itself:
/// the foreign key removes it together with the job, and the scheduler clears
/// it as soon as the ladder resets. `next_retry_at` and
/// `natural_next_run_at` are the RFC 3339 instants of the parked re-run and of
/// the schedule's own next occurrence it precedes; a row that parks a re-run
/// always carries both.
const MIGRATION_V27_CRON_UNREACHABLE_RETRIES: &str = "
CREATE TABLE IF NOT EXISTS cron_unreachable_retries (
    job_id TEXT PRIMARY KEY REFERENCES cron_jobs(id) ON DELETE CASCADE,
    attempt INTEGER NOT NULL CHECK (attempt >= 0),
    next_retry_at TEXT NULL,
    natural_next_run_at TEXT NULL,
    updated_at TEXT NOT NULL
);
";

/// Durable settlements of completely redelivered cron run obligations.
///
/// The queue-assigned obligation identifier is the primary key, so a replay of
/// the same delivery is idempotent. The job and run identifiers are retained so
/// a reused identifier for a different run is visible instead of silently
/// treated as the same obligation. No foreign key is declared: a settlement is
/// evidence that delivery completed and must survive a later job deletion.
const MIGRATION_V28_CRON_REDELIVERY_SETTLEMENTS: &str = "
CREATE TABLE IF NOT EXISTS cron_redelivery_settlements (
    obligation_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    settled_at TEXT NOT NULL
);
";

/// Persisted deadline of a session's compression-failure cooldown.
///
/// The deadline is a wall-clock Unix instant in seconds; a NULL deadline means
/// no cooldown is active. The matching diagnostic lives beside it in
/// [`MIGRATION_V29_COMPRESSION_COOLDOWN_ERROR`].
const MIGRATION_V29_COMPRESSION_COOLDOWN_UNTIL: &str =
    "ALTER TABLE sessions ADD COLUMN compression_failure_cooldown_until REAL NULL;";

/// Latest diagnostic describing why the compression cooldown was recorded.
const MIGRATION_V29_COMPRESSION_COOLDOWN_ERROR: &str =
    "ALTER TABLE sessions ADD COLUMN compression_failure_error TEXT NULL;";

/// Session metadata JSON carrying the full route configuration a turn resolved.
const MIGRATION_V30_SESSION_METADATA: &str = "ALTER TABLE sessions ADD COLUMN metadata TEXT NULL;";

/// Forum topic identity used to isolate Telegram origin routing per thread.
const MIGRATION_V31_SESSION_THREAD_ID: &str =
    "ALTER TABLE sessions ADD COLUMN thread_id TEXT NULL;";

/// Configure connection-local pragmas and apply pending schema migrations.
///
/// The application-id and schema-version checks are repeated inside an
/// immediate transaction so two processes opening the same database
/// concurrently cannot both stamp ownership or apply a migration. Before
/// `journal_mode = WAL` or any DDL runs, a deferred read-only preflight
/// rejects databases owned by another application without mutating them.
#[allow(clippy::too_many_lines)]
pub(crate) fn initialize(conn: &mut Connection) -> HermesResult<()> {
    conn.execute_batch(BUSY_TIMEOUT_PRAGMA)
        .map_err(storage_error)?;
    conn.execute_batch(CONNECTION_PRAGMAS)
        .map_err(storage_error)?;
    let preflight = conn
        .transaction_with_behavior(TransactionBehavior::Deferred)
        .map_err(storage_error)?;
    inspect_database_ownership(&preflight)?;
    drop(preflight);
    // Re-assert the busy timeout immediately before the WAL switch so the
    // ordering cannot regress when connection pragmas change.
    conn.execute_batch(BUSY_TIMEOUT_PRAGMA)
        .map_err(storage_error)?;
    conn.execute_batch(JOURNAL_PRAGMAS).map_err(storage_error)?;

    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(storage_error)?;
    match inspect_database_ownership(&tx)? {
        DatabaseOwnership::Owned => {}
        DatabaseOwnership::Fresh | DatabaseOwnership::LegacyRust => {
            stamp_application_id(&tx)?;
        }
    }
    tx.execute_batch("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY);")
        .map_err(storage_error)?;
    let current: i64 = tx
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_version",
            [],
            |row| row.get(0),
        )
        .map_err(storage_error)?;

    if current > SCHEMA_VERSION {
        return Err(HermesError::Storage(format!(
            "database schema version {current} is newer than supported version {SCHEMA_VERSION}"
        )));
    }

    if let Err(error) = apply_pending_migrations(&tx, current) {
        drop(tx);
        return Err(classify_migration_failure(conn, error));
    }

    ensure_database_id(&tx)?;

    tx.commit()
        .map_err(|error| HermesError::Storage(error.to_string()))
}

/// Re-examine a failed migration against the store's structural integrity.
///
/// The `current` version a migration starts from is read through whatever
/// pages SQLite resolves, so a damaged store (for example a WAL whose page-1
/// frame declares a foreign page size) can report a stale version over a
/// newer schema and fail a forward migration with an ordinary schema error
/// such as `duplicate column name`. Once the migration transaction has rolled
/// back, a failing `integrity_check` reclassifies that error as corruption so
/// the WAL quarantine path can recover the store; on a healthy store the
/// original migration error is returned unchanged.
fn classify_migration_failure(conn: &Connection, error: HermesError) -> HermesError {
    let finding = match conn.query_row("PRAGMA integrity_check(1)", [], |row| {
        row.get::<_, String>(0)
    }) {
        Ok(verdict) if verdict.eq_ignore_ascii_case("ok") => return error,
        Ok(verdict) => format!("integrity_check reported: {verdict}"),
        Err(check_error)
            if matches!(
                check_error.sqlite_error_code(),
                Some(rusqlite::ErrorCode::DatabaseCorrupt | rusqlite::ErrorCode::NotADatabase)
            ) =>
        {
            format!("integrity_check failed: {check_error}")
        }
        Err(_) => return error,
    };
    HermesError::Storage(format!(
        "database disk image is malformed: schema migration failed ({error}) and {finding}"
    ))
}

/// Apply every forward migration above `current` inside the caller's
/// `IMMEDIATE` transaction.
fn apply_pending_migrations(tx: &rusqlite::Transaction<'_>, current: i64) -> HermesResult<()> {
    apply_early_migrations(tx, current)?;
    apply_late_migrations(tx, current)
}

/// Apply the original schema and v2 through v10 migrations.
fn apply_early_migrations(tx: &rusqlite::Transaction<'_>, current: i64) -> HermesResult<()> {
    if current < 1 {
        tx.execute_batch(&migration_v1_sql())
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![1],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 2 {
        tx.execute_batch(MIGRATION_V2)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![2],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 3 {
        tx.execute_batch(MIGRATION_V3)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![3],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 4 {
        tx.execute_batch(MIGRATION_V4)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![4],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 5 {
        tx.execute_batch(MIGRATION_V5)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![5],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 6 {
        tx.execute_batch(MIGRATION_V6)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![6],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 7 {
        tx.execute_batch(MIGRATION_V7)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![7],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 8 {
        tx.execute_batch(MIGRATION_V8)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![8],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 9 {
        tx.execute_batch(MIGRATION_V9)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![9],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 10 {
        // A database stamped below v10 by a fixture can already carry the
        // column (or omit the table); add and backfill only when messages
        // exists and the column is not present yet.
        if messages_table_exists(tx)? {
            if !messages_table_has_uid(tx)? {
                tx.execute_batch(MIGRATION_V10_COLUMN)
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
            tx.execute_batch(MIGRATION_V10_BACKFILL)
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![10],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    Ok(())
}

/// Apply the v11 through v29 additive migrations.
fn apply_late_migrations(tx: &rusqlite::Transaction<'_>, current: i64) -> HermesResult<()> {
    if current < 11 {
        migrate_v11(tx)?;
    }

    if current < 12 {
        migrate_v12(tx)?;
    }

    if current < 13 {
        migrate_v13(tx)?;
    }

    if current < 14 {
        tx.execute_batch(MIGRATION_V14_STEER_EVIDENCE)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        tx.execute(
            "INSERT INTO schema_version(version) VALUES (?1)",
            params![14],
        )
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    }

    if current < 15 {
        migrate_v15(tx)?;
    }

    if current < 16 {
        migrate_v16(tx)?;
    }

    if current < 17 {
        migrate_v17(tx)?;
    }

    if current < 18 {
        migrate_v18(tx)?;
    }

    if current < 19 {
        migrate_v19(tx)?;
    }

    if current < 20 {
        migrate_v20(tx)?;
    }

    if current < 21 {
        migrate_v21(tx)?;
    }

    if current < 22 {
        migrate_v22(tx)?;
    }

    if current < 23 {
        migrate_v23(tx)?;
    }

    if current < 24 {
        migrate_v24(tx)?;
    }

    if current < 25 {
        migrate_v25(tx)?;
    }

    if current < 26 {
        migrate_v26(tx)?;
    }

    if current < 27 {
        migrate_v27(tx)?;
    }

    if current < 28 {
        migrate_v28(tx)?;
    }

    if current < 29 {
        migrate_v29(tx)?;
    }

    if current < 30 {
        migrate_v30(tx)?;
    }

    if current < 31 {
        migrate_v31(tx)?;
    }

    Ok(())
}

/// Apply the recall archive table, FTS index, and triggers.
fn migrate_v21(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(MIGRATION_V21_RECALL_ARCHIVE)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![21],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the agent-owned provider usage anchor without changing session identity.
fn migrate_v22(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "usage_anchor")? {
        tx.execute_batch(MIGRATION_V22_USAGE_ANCHOR)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![22],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the durable turn clock and its lease generation without backfilling
/// existing sessions.
///
/// Each column is added under its own presence check so a database that
/// already carries one of them (an upgraded v22 store, or an already-upgraded
/// v23 store) stays idempotent and the missing column is still added.
fn migrate_v23(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "turn_started_at")? {
        tx.execute_batch(MIGRATION_V23_TURN_CLOCK)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "turn_clock_generation")? {
        tx.execute_batch(MIGRATION_V23_TURN_CLOCK_GENERATION)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![23],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Install the partial open-work indexes without touching settled rows.
///
/// Each index is created only when its table exists, so minimal partial-table
/// migration fixtures that omit either ledger still upgrade cleanly. The
/// migration stamps version 24 whether or not those tables are present.
fn migrate_v24(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    for (table, index_sql) in MIGRATION_V24_OPEN_WORK_INDEXES {
        if sessions_table_named_exists(tx, table)? {
            tx.execute_batch(index_sql)
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![24],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the durable session lineage kind without backfilling existing rows.
///
/// The column is added under its own presence check, so a database that
/// already carries it (an interrupted fixture upgrade) stays idempotent and
/// the missing column is still added. Legacy rows keep a NULL kind and fall
/// back to the platform-label verdict. The migration stamps version 25
/// whether or not the sessions table is present.
fn migrate_v25(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "lineage_kind")? {
        tx.execute_batch(MIGRATION_V25_LINEAGE_KIND)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![25],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the session title provenance and hidden marker columns without
/// backfilling existing rows.
///
/// Each column is added under its own presence check, so a database that
/// already carries one (an interrupted fixture upgrade) stays idempotent and
/// the missing column is still added. Legacy rows keep a NULL source and a
/// zero hidden flag. The migration stamps version 26 whether or not the
/// sessions table is present.
fn migrate_v26(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "title_source")? {
        tx.execute_batch(MIGRATION_V26_TITLE_SOURCE)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "hidden")? {
        tx.execute_batch(MIGRATION_V26_SESSION_HIDDEN)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![26],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the durable automatic re-run ladder of an unreachable cron model.
///
/// The table is created idempotently, so a database whose upgrade was
/// interrupted after the table landed but before the version row was stamped
/// upgrades cleanly. SQLite checks a foreign key when a row is written, not
/// when the table is created, so the migration also succeeds on a partial
/// fixture that carries no `cron_jobs` table yet. The migration stamps version
/// 27 whether or not that table is present.
fn migrate_v27(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(MIGRATION_V27_CRON_UNREACHABLE_RETRIES)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![27],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the durable cron redelivery settlement table.
fn migrate_v28(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(MIGRATION_V28_CRON_REDELIVERY_SETTLEMENTS)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![28],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the durable compression-failure cooldown columns without backfilling.
///
/// Each column is added under its own presence check, so a database that
/// already carries one of them (an interrupted fixture upgrade) stays
/// idempotent and the missing column is still added. Legacy rows keep a NULL
/// deadline and diagnostic, which reads as no cooldown. The migration stamps
/// version 29 whether or not the sessions table is present.
fn migrate_v29(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)?
        && !table_has_column(tx, "sessions", "compression_failure_cooldown_until")?
    {
        tx.execute_batch(MIGRATION_V29_COMPRESSION_COOLDOWN_UNTIL)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "compression_failure_error")?
    {
        tx.execute_batch(MIGRATION_V29_COMPRESSION_COOLDOWN_ERROR)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![29],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the session metadata JSON column without backfilling existing rows.
///
/// The column carries the full route configuration a turn resolved (`_context_route`,
/// `gateway_runtime`, the saved endpoint, and the context length) beside the
/// session row, so an idle chat reads back the window its last turn actually
/// used. Legacy rows keep a NULL column, which reads as no saved route. The
/// migration stamps version 30 whether or not the sessions table is present.
fn migrate_v30(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "metadata")? {
        tx.execute_batch(MIGRATION_V30_SESSION_METADATA)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![30],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Add the nullable forum topic identity used by topic-aware origin routing.
fn migrate_v31(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "thread_id")? {
        tx.execute_batch(MIGRATION_V31_SESSION_THREAD_ID)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![31],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Record a random `database_id` unless the database already carries one.
///
/// `INSERT OR IGNORE` keeps the first opener's value, so independent stores
/// sharing one file agree on it.
fn ensure_database_id(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(STORE_INSTANCE_META_SQL)
        .map_err(storage_error)?;
    tx.execute(
        "INSERT OR IGNORE INTO store_instance_meta (key, value) VALUES (?1, ?2)",
        params![DATABASE_ID_KEY, new_database_id()],
    )
    .map_err(storage_error)?;
    Ok(())
}

/// 64 hex digits from two OS-random v4 UUIDs (244 random bits).
fn new_database_id() -> String {
    let mut id = uuid::Uuid::new_v4().simple().to_string();
    id.push_str(&uuid::Uuid::new_v4().simple().to_string());
    id
}

/// Read the database's `database_id`, or `None` when it has none.
///
/// Fails with SQLite's own error when `store_instance_meta` is missing, so
/// a caller can tell an unidentified database from a transient failure.
pub(crate) fn read_database_id(conn: &Connection) -> rusqlite::Result<Option<String>> {
    conn.query_row(
        "SELECT value FROM store_instance_meta WHERE key = ?1",
        params![DATABASE_ID_KEY],
        |row| row.get(0),
    )
    .optional()
}

fn migrate_v11(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if messages_table_exists(tx)? && !messages_table_has_display_kind(tx)? {
        tx.execute_batch(MIGRATION_V11_COLUMN)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![11],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum DatabaseOwnership {
    /// The header already carries [`HERMES_RUST_APPLICATION_ID`].
    Owned,
    /// No application id and no user tables have been written yet.
    Fresh,
    /// A pre-`application_id` database with a recognized Rust Hermes schema.
    LegacyRust,
}

#[allow(clippy::needless_pass_by_value)]
fn storage_error(error: rusqlite::Error) -> HermesError {
    HermesError::Storage(error.to_string())
}

/// Classify database ownership without writing to the database file.
fn inspect_database_ownership(conn: &Connection) -> HermesResult<DatabaseOwnership> {
    let app_id = database_application_id(conn)?;
    if app_id == HERMES_RUST_APPLICATION_ID {
        return Ok(DatabaseOwnership::Owned);
    }
    if app_id != 0 {
        return Err(application_id_mismatch(app_id));
    }

    let tables = user_table_names(conn)?;
    if tables.is_empty() {
        return Ok(DatabaseOwnership::Fresh);
    }

    // The table read pins the transaction's snapshot. A concurrent first
    // opener may have committed since the initial header read, so classify
    // that same snapshot again before treating its tables as foreign.
    let app_id = database_application_id(conn)?;
    if app_id == HERMES_RUST_APPLICATION_ID {
        return Ok(DatabaseOwnership::Owned);
    }
    if app_id != 0 {
        return Err(application_id_mismatch(app_id));
    }
    if is_legacy_rust_schema(conn, &tables)? {
        return Ok(DatabaseOwnership::LegacyRust);
    }
    Err(HermesError::Storage(
        "database belongs to a different application: PRAGMA application_id is 0 and its \
         existing tables are not a recognized Rust Hermes schema (expected a valid \
         schema_version table and Rust Hermes core tables); it must not be migrated in place - \
         perform a read-only import with `hermes import sessions --from <PATH>` instead"
            .to_owned(),
    ))
}

fn database_application_id(conn: &Connection) -> HermesResult<i32> {
    conn.query_row("PRAGMA application_id", [], |row| row.get(0))
        .map_err(storage_error)
}

fn application_id_mismatch(app_id: i32) -> HermesError {
    HermesError::Storage(format!(
        "database belongs to a different application (application_id mismatch: found \
         0x{app_id:08X}, expected Hermes Rust application_id \
         0x{HERMES_RUST_APPLICATION_ID:08X}); it must not be migrated in place - perform a \
         read-only import with `hermes import sessions --from <PATH>` instead"
    ))
}

fn stamp_application_id(conn: &Connection) -> HermesResult<()> {
    conn.execute_batch(&format!(
        "PRAGMA application_id = 0x{HERMES_RUST_APPLICATION_ID:08X};"
    ))
    .map_err(storage_error)
}

fn user_table_names(conn: &Connection) -> HermesResult<Vec<String>> {
    let mut statement = conn
        .prepare(
            "SELECT name FROM sqlite_master \
             WHERE type = 'table' AND name NOT LIKE 'sqlite_%' \
             ORDER BY name",
        )
        .map_err(storage_error)?;
    let rows = statement
        .query_map([], |row| row.get::<_, String>(0))
        .map_err(storage_error)?;
    let mut names = Vec::new();
    for row in rows {
        names.push(row.map_err(storage_error)?);
    }
    Ok(names)
}

fn is_legacy_rust_schema(conn: &Connection, tables: &[String]) -> HermesResult<bool> {
    if !tables
        .iter()
        .any(|table| table.as_str() == "schema_version")
        || !schema_version_matches_rust_shape(conn)?
    {
        return Ok(false);
    }
    if !tables.iter().any(|table| table.as_str() == "sessions")
        || !table_has_column(conn, "sessions", "id")?
    {
        return Ok(false);
    }
    Ok(tables
        .iter()
        .all(|table| RUST_USER_TABLES.contains(&table.as_str())))
}

fn schema_version_matches_rust_shape(conn: &Connection) -> HermesResult<bool> {
    let mut statement = conn
        .prepare("SELECT name, type, pk FROM pragma_table_info('schema_version')")
        .map_err(storage_error)?;
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })
        .map_err(storage_error)?;
    let mut columns = Vec::new();
    for row in rows {
        columns.push(row.map_err(storage_error)?);
    }
    let Some((name, declared_type, pk)) = columns.first() else {
        return Ok(false);
    };
    Ok(columns.len() == 1
        && name.as_str() == "version"
        && declared_type.eq_ignore_ascii_case("INTEGER")
        && *pk == 1)
}

fn migrate_v12(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    // A database stamped below v12 can contain any subset of these columns;
    // add only the missing ones (or skip everything when sessions is absent).
    if sessions_table_exists(tx)? {
        for (column, migration) in MIGRATION_V12_COLUMNS {
            if !table_has_column(tx, "sessions", column)? {
                tx.execute_batch(migration)
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
        }
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![12],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v13(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if !sessions_table_named_exists(tx, "webhook_events")? {
        tx.execute_batch(MIGRATION_V13_WEBHOOK_EVENTS)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    for (column, migration) in MIGRATION_V13_COLUMNS {
        if !table_has_column(tx, "webhook_events", column)? {
            tx.execute_batch(migration)
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
    }
    tx.execute_batch(MIGRATION_V13_BACKFILL)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute_batch(MIGRATION_V13_INDEXES)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![13],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v15(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(MIGRATION_V15)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![15],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v16(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if messages_table_exists(tx)? && !messages_table_has_display_metadata(tx)? {
        tx.execute_batch(MIGRATION_V16_COLUMN)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![16],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v17(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    // A database stamped below v17 can omit the sessions table entirely, or
    // already carry the column through an interrupted fixture; add it only
    // when it is genuinely missing.
    if sessions_table_exists(tx)? && !table_has_column(tx, "sessions", "tools")? {
        tx.execute_batch(MIGRATION_V17_COLUMN)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
    }
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![17],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v18(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    if lost_identity_ledger_is_legacy(tx)? {
        upgrade_legacy_removed_identity_ledger(tx)?;
    }
    tx.execute_batch(MIGRATION_V18)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![18],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v19(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    // A database already stamped v18 can still carry the legacy plaintext
    // ledger: v18 skips its own upgrade whenever `current >= 18`, so any
    // existing v18 database upgrades here instead of keeping plaintext
    // payload columns alive past the compact rewrite.
    if lost_identity_ledger_is_legacy(tx)? {
        upgrade_legacy_removed_identity_ledger(tx)?;
    }
    tx.execute_batch(MIGRATION_V19_LOST_TURNS)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute_batch(MIGRATION_V19_ABSORBED)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![19],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

fn migrate_v20(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    tx.execute_batch(MIGRATION_V20_ASYNC_DELEGATIONS)
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    tx.execute(
        "INSERT INTO schema_version(version) VALUES (?1)",
        params![20],
    )
    .map_err(|error| HermesError::Storage(error.to_string()))?;
    Ok(())
}

/// Whether the removed-identity ledger exists in its pre-compact shape, with
/// plaintext payload columns instead of SHA-256 digest columns.
fn lost_identity_ledger_is_legacy(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    if !sessions_table_named_exists(tx, "removed_message_identities")? {
        return Ok(false);
    }
    Ok(!table_has_column(
        tx,
        "removed_message_identities",
        "content_sha256",
    )?)
}

/// One pre-compact removed-identity ledger row awaiting its hash upgrade.
struct LegacyRemovedIdentity {
    session_id: String,
    identity: String,
    row_id: i64,
    message_uid: Option<String>,
    role: Option<String>,
    content: Option<String>,
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    tool_calls_json: Option<String>,
    created_at: Option<String>,
    removed_at: i64,
}

/// Upgrade a pre-compact removed-identity ledger in place.
///
/// Every retained plaintext payload column is replaced by its SHA-256 digest
/// inside one transaction: the rows are read, hashed, rewritten into a fresh
/// compact table, and the old table is dropped. Entries that shared a
/// `removed_at` value keep sharing one `takeback_seq`, assigned per session
/// in recency order, so the upgraded ledger retains whole takebacks.
///
/// Only entries whose session still exists are carried over. The compact
/// table enforces `REFERENCES sessions(id) ON DELETE CASCADE`, so a legacy
/// tombstone whose session row was already deleted (removed before the
/// cascade existed) is dropped instead of failing the whole migration on a
/// foreign-key violation.
fn upgrade_legacy_removed_identity_ledger(tx: &rusqlite::Transaction<'_>) -> HermesResult<()> {
    let mut rows: Vec<LegacyRemovedIdentity> = Vec::new();
    {
        let mut statement = tx
            .prepare(
                "SELECT session_id, identity, row_id, message_uid, role, content, \
                        tool_call_id, tool_name, tool_calls_json, created_at, removed_at \
                 FROM removed_message_identities \
                 WHERE EXISTS ( \
                     SELECT 1 FROM sessions s \
                     WHERE s.id = removed_message_identities.session_id \
                 ) \
                 ORDER BY session_id, removed_at, identity",
            )
            .map_err(storage_error)?;
        let queried = statement
            .query_map([], |row| {
                Ok(LegacyRemovedIdentity {
                    session_id: row.get(0)?,
                    identity: row.get(1)?,
                    row_id: row.get(2)?,
                    message_uid: row.get(3)?,
                    role: row.get(4)?,
                    content: row.get(5)?,
                    tool_call_id: row.get(6)?,
                    tool_name: row.get(7)?,
                    tool_calls_json: row.get(8)?,
                    created_at: row.get(9)?,
                    removed_at: row.get(10)?,
                })
            })
            .map_err(storage_error)?;
        for row in queried {
            rows.push(row.map_err(storage_error)?);
        }
    }
    let mut takeback_seq: std::collections::HashMap<(String, i64), i64> =
        std::collections::HashMap::new();
    let mut next_seq_per_session: std::collections::HashMap<String, i64> =
        std::collections::HashMap::new();
    tx.execute_batch(
        "DROP TABLE IF EXISTS removed_message_identities_compact;
         CREATE TABLE removed_message_identities_compact (
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            identity TEXT NOT NULL,
            row_id INTEGER NOT NULL,
            message_uid TEXT NULL,
            takeback_seq INTEGER NOT NULL DEFAULT 1,
            role TEXT NULL,
            content_sha256 TEXT NULL,
            tool_call_id TEXT NULL,
            tool_name TEXT NULL,
            tool_calls_sha256 TEXT NULL,
            created_at TEXT NULL,
            removed_at INTEGER NOT NULL,
            PRIMARY KEY (session_id, identity)
         );",
    )
    .map_err(storage_error)?;
    for row in rows {
        let session_seq = next_seq_per_session
            .entry(row.session_id.clone())
            .or_insert(0);
        *session_seq = (*session_seq)
            .checked_add(1)
            .ok_or_else(|| HermesError::Storage("takeback sequence overflow".to_owned()))?;
        let seq = *takeback_seq
            .entry((row.session_id.clone(), row.removed_at))
            .or_insert(*session_seq);
        let content_sha256 = row.content.as_deref().map(crate::store::sha256_hex_of);
        let tool_calls_sha256 = row
            .tool_calls_json
            .as_deref()
            .map(crate::store::sha256_hex_of);
        tx.execute(
            "INSERT OR REPLACE INTO removed_message_identities_compact (
                session_id, identity, row_id, message_uid, takeback_seq, role,
                content_sha256, tool_call_id, tool_name, tool_calls_sha256, created_at, removed_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                row.session_id,
                row.identity,
                row.row_id,
                row.message_uid,
                seq,
                row.role,
                content_sha256,
                row.tool_call_id,
                row.tool_name,
                tool_calls_sha256,
                row.created_at,
                row.removed_at
            ],
        )
        .map_err(storage_error)?;
    }
    tx.execute_batch(
        "DROP TABLE removed_message_identities;
         ALTER TABLE removed_message_identities_compact
             RENAME TO removed_message_identities;
         CREATE INDEX IF NOT EXISTS idx_removed_identities_session_removed_at
             ON removed_message_identities(session_id, removed_at);",
    )
    .map_err(storage_error)?;
    Ok(())
}

fn messages_table_exists(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    sessions_table_named_exists(tx, "messages")
}

fn sessions_table_exists(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    sessions_table_named_exists(tx, "sessions")
}

fn sessions_table_named_exists(tx: &rusqlite::Transaction<'_>, table: &str) -> HermesResult<bool> {
    tx.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1
         )",
        params![table],
        |row| row.get(0),
    )
    .map_err(|error| HermesError::Storage(error.to_string()))
}

fn messages_table_has_uid(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    let mut statement = tx
        .prepare("PRAGMA table_info(messages)")
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    let columns = statement
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|error| HermesError::Storage(error.to_string()))?;
    for column in columns {
        if column.map_err(|error| HermesError::Storage(error.to_string()))? == "message_uid" {
            return Ok(true);
        }
    }
    Ok(false)
}

fn messages_table_has_display_kind(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    table_has_column(tx, "messages", "display_kind")
}

fn messages_table_has_display_metadata(tx: &rusqlite::Transaction<'_>) -> HermesResult<bool> {
    table_has_column(tx, "messages", "display_metadata")
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> HermesResult<bool> {
    let mut statement = conn
        .prepare("SELECT name FROM pragma_table_info(?1)")
        .map_err(storage_error)?;
    let columns = statement
        .query_map(params![table], |row| row.get::<_, String>(0))
        .map_err(storage_error)?;
    for name in columns {
        if name.map_err(storage_error)? == column {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn read_application_id(connection: &Connection) -> i32 {
        connection
            .query_row("PRAGMA application_id", [], |row| row.get(0))
            .unwrap()
    }

    fn list_user_tables(connection: &Connection) -> Vec<String> {
        let mut statement = connection
            .prepare(
                "SELECT name FROM sqlite_master \
                 WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )
            .unwrap();
        let rows = statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap();
        rows.collect::<rusqlite::Result<Vec<_>>>().unwrap()
    }

    fn assert_database_untouched(database: &std::path::Path, before: &[u8]) {
        assert_eq!(std::fs::read(database).unwrap(), before);
        for suffix in ["-wal", "-shm", "-journal"] {
            let mut sidecar = database.as_os_str().to_owned();
            sidecar.push(suffix);
            let sidecar = std::path::PathBuf::from(sidecar);
            assert!(
                !sidecar.exists(),
                "unexpected SQLite sidecar {}",
                sidecar.display()
            );
        }
    }

    fn assert_v13_webhook_schema(connection: &Connection) {
        let mut statement = connection
            .prepare("SELECT name FROM pragma_table_info('webhook_events') ORDER BY cid")
            .unwrap();
        let columns = statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            columns,
            [
                "platform",
                "event_id",
                "status",
                "created_at",
                "updated_at",
                "reply_json",
                "delivery_status",
                "destination",
            ]
            .map(str::to_owned)
        );
        for index in [
            "idx_webhook_events_created_at",
            "idx_webhook_events_status_created_at",
        ] {
            let count: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = ?1",
                    params![index],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "missing webhook index {index}");
        }
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    fn webhook_delivery_status(connection: &Connection, event_id: &str) -> String {
        connection
            .query_row(
                "SELECT delivery_status FROM webhook_events WHERE event_id = ?1",
                params![event_id],
                |row| row.get(0),
            )
            .unwrap()
    }

    #[test]
    fn fresh_v13_database_has_complete_webhook_event_schema() {
        let mut connection = Connection::open_in_memory().unwrap();
        initialize(&mut connection).unwrap();
        assert_v13_webhook_schema(&connection);
        let rows: i64 = connection
            .query_row("SELECT COUNT(*) FROM webhook_events", [], |row| row.get(0))
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[test]
    fn legacy_removed_identity_ledger_upgrades_to_compact_hashes() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (16);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 INSERT INTO sessions(id) VALUES ('s1');
                 CREATE TABLE removed_message_identities (
                     session_id TEXT NOT NULL,
                     identity TEXT NOT NULL,
                     row_id INTEGER NOT NULL,
                     message_uid TEXT NULL,
                     role TEXT NULL,
                     content TEXT NULL,
                     tool_call_id TEXT NULL,
                     tool_name TEXT NULL,
                     tool_calls_json TEXT NULL,
                     created_at TEXT NULL,
                     removed_at INTEGER NOT NULL,
                     PRIMARY KEY (session_id, identity)
                 );
                 INSERT INTO removed_message_identities (
                     session_id, identity, row_id, message_uid, role, content,
                     tool_call_id, tool_name, tool_calls_json, created_at, removed_at
                 ) VALUES
                     ('s1', 'row:1', 1, NULL, 'user', 'secret plaintext',
                      NULL, NULL, NULL, '2026-01-01T00:00:00Z', 10),
                     ('s1', 'tool:1', 3, NULL, 'tool', NULL,
                      'call-1', 'search', '{\"query\":\"secret\"}',
                      '2026-01-01T00:00:01Z', 20),
                     ('s1', 'uid-a', 2, 'uid-a', 'user', 'uid plaintext',
                      NULL, NULL, NULL, '2026-01-01T00:00:02Z', 30),
                     ('deleted-session', 'row:9', 9, NULL, 'user',
                      'orphan plaintext', NULL, NULL, NULL,
                      '2026-01-01T00:00:03Z', 40);",
            )
            .unwrap();

        initialize(&mut connection).unwrap();

        // A tombstone whose session row is gone is dropped, never copied: the
        // compact table's foreign key would otherwise fail the migration.
        let orphaned: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM removed_message_identities \
                 WHERE session_id = 'deleted-session'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            orphaned, 0,
            "an orphaned legacy tombstone is dropped, never carried into the compact ledger"
        );

        // The upgraded ledger stores SHA-256 digests and identity metadata
        // only: the deleted plaintext payload columns are gone.
        let mut columns_statement = connection
            .prepare("PRAGMA table_info(removed_message_identities)")
            .unwrap();
        let columns = columns_statement
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        drop(columns_statement);
        assert!(
            !columns.contains(&"content".to_owned()),
            "the plaintext payload column is dropped, never retained"
        );
        assert!(
            !columns.contains(&"tool_calls_json".to_owned()),
            "the plaintext tool-call column is dropped, never retained"
        );
        let rows: Vec<(String, Option<String>, Option<String>, i64)> = connection
            .prepare(
                "SELECT identity, content_sha256, tool_calls_sha256, takeback_seq \
                      FROM removed_message_identities ORDER BY identity",
            )
            .unwrap()
            .query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(
            rows.len(),
            3,
            "only the live session's migrated rows survive: {rows:?}"
        );
        assert_eq!(rows[0].0, "row:1");
        assert_eq!(
            rows[0].1,
            Some(crate::store::sha256_hex_of("secret plaintext"))
        );
        assert_eq!(rows[0].2, None, "row:1 carried no tool calls");
        assert_eq!(rows[0].3, 1);
        assert_eq!(rows[1].0, "tool:1");
        assert_eq!(rows[1].1, None, "the tool row carried no content");
        assert_eq!(
            rows[1].2,
            Some(crate::store::sha256_hex_of("{\"query\":\"secret\"}"))
        );
        assert_eq!(rows[1].3, 2);
        assert_eq!(rows[2].0, "uid-a");
        assert_eq!(
            rows[2].1,
            Some(crate::store::sha256_hex_of("uid plaintext"))
        );
        assert_eq!(rows[2].2, None, "uid-a carried no tool calls");
        // Each distinct removed_at second takes the session's next sequence,
        // in recency order.
        assert_eq!(rows[2].3, 3);
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        // Re-initialization is idempotent over the compact shape.
        initialize(&mut connection).unwrap();
        let (count, orphaned): (i64, i64) = connection
            .query_row(
                "SELECT COUNT(*), \
                        (SELECT COUNT(*) FROM removed_message_identities \
                          WHERE session_id = 'deleted-session') \
                 FROM removed_message_identities",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(count, 3);
        assert_eq!(orphaned, 0, "the dropped orphan never reappears");
    }

    #[test]
    fn v12_to_v13_backfills_terminal_delivery_statuses() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (12);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 CREATE TABLE webhook_events (
                     platform TEXT NOT NULL,
                     event_id TEXT NOT NULL,
                     status TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
                     created_at INTEGER NOT NULL,
                     updated_at INTEGER NOT NULL,
                     PRIMARY KEY (platform, event_id)
                 );
                 INSERT INTO webhook_events(
                     platform, event_id, status, created_at, updated_at
                 ) VALUES
                     ('webhook', 'completed-event', 'completed', 10, 11),
                     ('webhook', 'failed-event', 'failed', 12, 13),
                     ('webhook', 'processing-event', 'processing', 14, 15);",
            )
            .unwrap();

        initialize(&mut connection).unwrap();

        assert_v13_webhook_schema(&connection);
        assert_eq!(
            webhook_delivery_status(&connection, "completed-event"),
            "legacy_unknown"
        );
        assert_eq!(
            webhook_delivery_status(&connection, "failed-event"),
            "failed"
        );
        assert_eq!(
            webhook_delivery_status(&connection, "processing-event"),
            "pending"
        );
        initialize(&mut connection).unwrap();
        assert_v13_webhook_schema(&connection);
    }

    #[test]
    fn partial_v12_database_without_webhook_events_gains_full_v13_table() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (12);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);",
            )
            .unwrap();

        initialize(&mut connection).unwrap();

        assert_v13_webhook_schema(&connection);
        let rows: i64 = connection
            .query_row("SELECT COUNT(*) FROM webhook_events", [], |row| row.get(0))
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[test]
    fn partially_added_v13_columns_migrate_independently_and_idempotently() {
        let cases: &[&[&str]] = &[&["reply_json"], &["reply_json", "delivery_status"]];
        for existing in cases {
            let mut connection = Connection::open_in_memory().unwrap();
            let extra_columns = existing.iter().fold(String::new(), |mut acc, column| {
                acc.push_str(", ");
                acc.push_str(column);
                if *column == "delivery_status" {
                    acc.push_str(" TEXT NOT NULL DEFAULT 'pending'");
                } else {
                    acc.push_str(" TEXT NULL");
                }
                acc
            });
            connection
                .execute_batch(&format!(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                     INSERT INTO schema_version(version) VALUES (12);
                     CREATE TABLE sessions (id TEXT PRIMARY KEY);
                     CREATE TABLE webhook_events (
                         platform TEXT NOT NULL,
                         event_id TEXT NOT NULL,
                         status TEXT NOT NULL CHECK (status IN ('processing', 'completed', 'failed')),
                         created_at INTEGER NOT NULL,
                         updated_at INTEGER NOT NULL{extra_columns},
                         PRIMARY KEY (platform, event_id)
                     );
                     INSERT INTO webhook_events(
                         platform, event_id, status, created_at, updated_at
                     ) VALUES ('webhook', 'partial-event', 'completed', 10, 11);"
                ))
                .unwrap();

            initialize(&mut connection).unwrap();
            initialize(&mut connection).unwrap();

            assert_v13_webhook_schema(&connection);
            assert_eq!(
                webhook_delivery_status(&connection, "partial-event"),
                "legacy_unknown",
                "existing columns: {existing:?}"
            );
        }
    }

    #[test]
    fn v12_adds_each_missing_origin_column_independently() {
        let cases: &[&[&str]] = &[&["user_id"], &["chat_id", "chat_type"]];
        for existing in cases {
            let mut connection = Connection::open_in_memory().unwrap();
            let extra_columns = existing.iter().fold(String::new(), |mut acc, column| {
                acc.push_str(", ");
                acc.push_str(column);
                acc.push_str(" TEXT NULL");
                acc
            });
            connection
                .execute_batch(&format!(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                     INSERT INTO schema_version(version) VALUES (11);
                     CREATE TABLE sessions (id TEXT PRIMARY KEY{extra_columns});
                     INSERT INTO sessions(id) VALUES ('kept');"
                ))
                .unwrap();

            initialize(&mut connection).unwrap();
            initialize(&mut connection).unwrap();

            for column in ["user_id", "chat_id", "chat_type"] {
                let count: i64 = connection
                    .query_row(
                        "SELECT COUNT(*) FROM pragma_table_info('sessions') WHERE name = ?1",
                        params![column],
                        |row| row.get(0),
                    )
                    .unwrap();
                assert_eq!(count, 1, "existing columns: {existing:?}");
            }
            let retained: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM sessions WHERE id = 'kept'",
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(retained, 1);
            let version: i64 = connection
                .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(version, SCHEMA_VERSION);
        }
    }

    #[test]
    fn fresh_database_is_stamped_with_hermes_rust_application_id() {
        let mut in_memory = Connection::open_in_memory().unwrap();
        assert_eq!(read_application_id(&in_memory), 0);
        initialize(&mut in_memory).unwrap();
        assert_eq!(read_application_id(&in_memory), HERMES_RUST_APPLICATION_ID);
        let version: i64 = in_memory
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);

        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("fresh.db");
        let mut connection = Connection::open(&database).unwrap();
        initialize(&mut connection).unwrap();
        assert_eq!(read_application_id(&connection), HERMES_RUST_APPLICATION_ID);
        let mode: String = connection
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
    }

    #[test]
    fn unstamped_current_schema_is_accepted_as_legacy_rust() {
        let mut connection = Connection::open_in_memory().unwrap();
        initialize(&mut connection).unwrap();
        connection
            .execute_batch("PRAGMA application_id = 0;")
            .unwrap();

        initialize(&mut connection).unwrap();

        assert_eq!(read_application_id(&connection), HERMES_RUST_APPLICATION_ID);
    }

    #[test]
    fn foreign_application_id_fails_closed_without_modifying_database() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("foreign-app-id.db");
        {
            let connection = Connection::open(&database).unwrap();
            connection
                .execute_batch(
                    "CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL);
                     INSERT INTO sessions(id, title)
                     VALUES ('foreign-session', 'must survive');
                     PRAGMA application_id = 0x51515151;",
                )
                .unwrap();
        }
        let before = std::fs::read(&database).unwrap();

        let mut connection = Connection::open(&database).unwrap();
        let error = initialize(&mut connection).unwrap_err();
        assert!(matches!(
            &error,
            HermesError::Storage(message)
                if message.contains("different application")
                    && message.contains("application_id mismatch")
                    && message.contains("must not be migrated in place")
                    && message.contains("read-only import")
        ));
        drop(connection);

        assert_database_untouched(&database, &before);
        let connection = Connection::open(&database).unwrap();
        assert_eq!(read_application_id(&connection), 0x5151_5151);
        assert_eq!(list_user_tables(&connection), vec!["sessions".to_owned()]);
        let title: String = connection
            .query_row(
                "SELECT title FROM sessions WHERE id = 'foreign-session'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(title, "must survive");
    }

    #[test]
    fn non_empty_foreign_database_without_schema_version_fails_closed_without_mutation() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("upstream-state.db");
        {
            let connection = Connection::open(&database).unwrap();
            connection
                .execute_batch(
                    "CREATE TABLE sessions (
                         id TEXT PRIMARY KEY,
                         source TEXT NOT NULL,
                         model TEXT,
                         started_at REAL NOT NULL
                     );
                     INSERT INTO sessions(id, source, model, started_at)
                     VALUES ('upstream-session', 'cli', 'gpt', 1.0);",
                )
                .unwrap();
        }
        let before = std::fs::read(&database).unwrap();

        let mut connection = Connection::open(&database).unwrap();
        let error = initialize(&mut connection).unwrap_err();
        assert!(matches!(
            &error,
            HermesError::Storage(message)
                if message.contains("different application")
                    && message.contains("application_id")
                    && message.contains("must not be migrated in place")
                    && message.contains("read-only import")
        ));
        drop(connection);

        assert_database_untouched(&database, &before);
        let connection = Connection::open(&database).unwrap();
        assert_eq!(read_application_id(&connection), 0);
        assert_eq!(list_user_tables(&connection), vec!["sessions".to_owned()]);
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn legacy_rust_database_upgrades_and_is_stamped_with_application_id() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("legacy-rust.db");
        {
            let connection = Connection::open(&database).unwrap();
            connection
                .execute_batch(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                     INSERT INTO schema_version(version) VALUES (11);
                     CREATE TABLE sessions (
                         id TEXT PRIMARY KEY,
                         title TEXT NOT NULL,
                         updated_at TEXT NOT NULL
                     );
                     INSERT INTO sessions(id, title, updated_at)
                     VALUES (
                         'legacy-session',
                         'Legacy session',
                         '2026-01-01T00:00:00Z'
                     );",
                )
                .unwrap();
        }

        let mut connection = Connection::open(&database).unwrap();
        assert_eq!(read_application_id(&connection), 0);
        initialize(&mut connection).unwrap();
        assert_eq!(read_application_id(&connection), HERMES_RUST_APPLICATION_ID);
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        for column in ["user_id", "chat_id", "chat_type"] {
            let count: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM pragma_table_info('sessions') WHERE name = ?1",
                    params![column],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "missing migrated column {column}");
        }
        let title: String = connection
            .query_row(
                "SELECT title FROM sessions WHERE id = 'legacy-session'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(title, "Legacy session");

        // Re-running initialization keeps the stamped ownership id.
        initialize(&mut connection).unwrap();
        assert_eq!(read_application_id(&connection), HERMES_RUST_APPLICATION_ID);
    }

    #[test]
    fn unrecognized_legacy_schemas_fail_closed_without_mutation() {
        let cases: [(&str, &str); 3] = [
            (
                "wrong-schema-version-shape.db",
                "CREATE TABLE schema_version (version TEXT PRIMARY KEY);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);",
            ),
            (
                "foreign-table.db",
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (1);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 CREATE TABLE upstream_settings (key TEXT PRIMARY KEY);",
            ),
            (
                "schema-version-only.db",
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (1);",
            ),
        ];
        let directory = tempfile::tempdir().unwrap();
        for (file_name, sql) in cases {
            let database = directory.path().join(file_name);
            {
                let connection = Connection::open(&database).unwrap();
                connection.execute_batch(sql).unwrap();
            }
            let before = std::fs::read(&database).unwrap();
            let mut connection = Connection::open(&database).unwrap();
            let error = initialize(&mut connection).unwrap_err();
            assert!(
                matches!(
                    &error,
                    HermesError::Storage(message)
                        if message.contains("different application")
                            && message.contains("application_id")
                ),
                "{file_name}: {error:?}"
            );
            drop(connection);
            assert_eq!(std::fs::read(&database).unwrap(), before, "{file_name}");
            let connection = Connection::open(&database).unwrap();
            assert_eq!(read_application_id(&connection), 0, "{file_name}");
        }
    }

    #[test]
    fn v15_sessions_gain_a_null_tool_pin_without_losing_rows() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (15);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 INSERT INTO sessions(id) VALUES ('kept');",
            )
            .unwrap();

        initialize(&mut connection).unwrap();

        assert!(table_has_column(&connection, "sessions", "tools").unwrap());
        let stored: Option<String> = connection
            .query_row("SELECT tools FROM sessions WHERE id = 'kept'", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(stored, None);
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn v16_keeps_display_metadata_and_gains_the_session_tool_pin() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (16);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 INSERT INTO sessions(id) VALUES ('kept');
                 CREATE TABLE messages (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     display_metadata TEXT NULL
                 );
                 INSERT INTO messages(display_metadata)
                 VALUES ('{\"submission_id\":\"send-kept\"}');",
            )
            .unwrap();

        initialize(&mut connection).unwrap();

        assert!(table_has_column(&connection, "sessions", "tools").unwrap());
        let stored: Option<String> = connection
            .query_row("SELECT tools FROM sessions WHERE id = 'kept'", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(stored, None);
        let metadata: Option<String> = connection
            .query_row("SELECT display_metadata FROM messages", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(
            metadata.as_deref(),
            Some("{\"submission_id\":\"send-kept\"}")
        );
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
    }

    #[test]
    fn v20_upgrade_preserves_the_v21_archive_and_adds_v22_through_v29() -> HermesResult<()> {
        let mut connection = Connection::open_in_memory().map_err(storage_error)?;
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (20);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 INSERT INTO sessions(id) VALUES ('kept');",
            )
            .map_err(storage_error)?;

        initialize(&mut connection)?;

        assert!(table_has_column(&connection, "sessions", "usage_anchor")?);
        assert!(table_has_column(
            &connection,
            "sessions",
            "turn_started_at"
        )?);
        assert!(table_has_column(
            &connection,
            "sessions",
            "turn_clock_generation"
        )?);
        assert!(table_has_column(&connection, "sessions", "lineage_kind")?);
        assert!(table_has_column(&connection, "sessions", "title_source")?);
        assert!(table_has_column(&connection, "sessions", "hidden")?);
        assert!(table_has_column(
            &connection,
            "sessions",
            "compression_failure_cooldown_until"
        )?);
        assert!(table_has_column(
            &connection,
            "sessions",
            "compression_failure_error"
        )?);
        let stored: Option<String> = connection
            .query_row(
                "SELECT usage_anchor FROM sessions WHERE id = 'kept'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(stored, None);
        let turn_started_at: Option<f64> = connection
            .query_row(
                "SELECT turn_started_at FROM sessions WHERE id = 'kept'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(turn_started_at, None);
        let turn_clock_generation: i64 = connection
            .query_row(
                "SELECT turn_clock_generation FROM sessions WHERE id = 'kept'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(turn_clock_generation, 0);
        let lineage_kind: Option<String> = connection
            .query_row(
                "SELECT lineage_kind FROM sessions WHERE id = 'kept'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(lineage_kind, None);
        let title_source: Option<String> = connection
            .query_row(
                "SELECT title_source FROM sessions WHERE id = 'kept'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(title_source, None);
        let hidden: i64 = connection
            .query_row("SELECT hidden FROM sessions WHERE id = 'kept'", [], |row| {
                row.get(0)
            })
            .map_err(storage_error)?;
        assert_eq!(hidden, 0);
        let archive_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master \
                 WHERE type = 'table' AND name = 'messages_archive'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(archive_tables, 1);
        // A partial fixture without `cron_jobs` still gains the re-run ladder
        // table: SQLite checks a foreign key when a row is written.
        let retry_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master \
                 WHERE type = 'table' AND name = 'cron_unreachable_retries'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(retry_tables, 1);
        let settlement_tables: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master \
                 WHERE type = 'table' AND name = 'cron_redelivery_settlements'",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(settlement_tables, 1);
        let versions: Vec<i64> = connection
            .prepare("SELECT version FROM schema_version ORDER BY version")
            .map_err(storage_error)?
            .query_map([], |row| row.get(0))
            .map_err(storage_error)?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(storage_error)?;
        assert_eq!(versions, [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);

        initialize(&mut connection)?;
        let version_count: i64 = connection
            .query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0))
            .map_err(storage_error)?;
        assert_eq!(version_count, 12);
        Ok(())
    }

    #[test]
    fn v26_upgrade_adds_a_cascading_cron_unreachable_retry_ledger_once() -> HermesResult<()> {
        let mut connection = Connection::open_in_memory().map_err(storage_error)?;
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (26);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 INSERT INTO sessions(id) VALUES ('kept');
                 CREATE TABLE cron_jobs (id TEXT PRIMARY KEY);
                 INSERT INTO cron_jobs(id) VALUES ('kept-job');
                 PRAGMA foreign_keys = ON;
                 CREATE TABLE cron_unreachable_retries (
                     job_id TEXT PRIMARY KEY REFERENCES cron_jobs(id) ON DELETE CASCADE,
                     attempt INTEGER NOT NULL CHECK (attempt >= 0),
                     next_retry_at TEXT NULL,
                     natural_next_run_at TEXT NULL,
                     updated_at TEXT NOT NULL
                 );
                 INSERT INTO cron_unreachable_retries (
                     job_id, attempt, next_retry_at, natural_next_run_at, updated_at
                 ) VALUES ('kept-job', 2, '2026-12-28T12:05:00Z', '2026-12-29T03:00:00Z', '2026-12-28T12:00:00Z');",
            )
            .map_err(storage_error)?;

        // An upgrade interrupted after the table landed keeps its rows.
        initialize(&mut connection)?;
        initialize(&mut connection)?;

        let columns = list_table_columns(&connection, "cron_unreachable_retries");
        assert_eq!(
            columns,
            [
                "job_id",
                "attempt",
                "next_retry_at",
                "natural_next_run_at",
                "updated_at"
            ]
        );
        let keys = foreign_keys_of(&connection, "cron_unreachable_retries");
        assert_eq!(
            keys,
            [(
                "cron_jobs".to_owned(),
                "job_id".to_owned(),
                "id".to_owned(),
                "CASCADE".to_owned()
            )]
        );
        let parked: (i64, Option<String>) = connection
            .query_row(
                "SELECT attempt, next_retry_at FROM cron_unreachable_retries \
                 WHERE job_id = 'kept-job'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .map_err(storage_error)?;
        assert_eq!(parked, (2, Some("2026-12-28T12:05:00Z".to_owned())));
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .map_err(storage_error)?;
        assert_eq!(version, SCHEMA_VERSION);
        let stamped: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM schema_version WHERE version = 27",
                [],
                |row| row.get(0),
            )
            .map_err(storage_error)?;
        assert_eq!(stamped, 1);

        // Deleting the job drops its parked re-run with it.
        connection
            .execute("DELETE FROM cron_jobs WHERE id = 'kept-job'", [])
            .map_err(storage_error)?;
        let rows: i64 = connection
            .query_row("SELECT COUNT(*) FROM cron_unreachable_retries", [], |row| {
                row.get(0)
            })
            .map_err(storage_error)?;
        assert_eq!(rows, 0);
        Ok(())
    }

    fn list_table_columns(connection: &Connection, table: &str) -> Vec<String> {
        let mut statement = connection
            .prepare(&format!(
                "SELECT name FROM pragma_table_info('{table}') ORDER BY cid"
            ))
            .unwrap();
        let columns = statement
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        drop(statement);
        columns
    }

    fn foreign_keys_of(
        connection: &Connection,
        table: &str,
    ) -> Vec<(String, String, String, String)> {
        let mut statement = connection
            .prepare(&format!(
                "SELECT \"table\", \"from\", \"to\", on_delete FROM pragma_foreign_key_list('{table}')"
            ))
            .unwrap();
        let keys = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })
            .unwrap()
            .collect::<rusqlite::Result<Vec<_>>>()
            .unwrap();
        drop(statement);
        keys
    }

    #[test]
    fn failed_migration_on_an_intact_store_keeps_its_error_and_rolls_back() {
        let mut connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch(
                "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (1), (2);
                 CREATE TABLE sessions (id TEXT PRIMARY KEY);
                 CREATE TABLE cron_jobs (
                     id TEXT PRIMARY KEY,
                     schedule_generation INTEGER NOT NULL DEFAULT 0
                 );",
            )
            .unwrap();

        let error = initialize(&mut connection).unwrap_err();

        assert!(
            matches!(
                &error,
                HermesError::Storage(message)
                    if message.contains("duplicate column name: schedule_generation")
                        && !message.contains("malformed")
            ),
            "{error:?}"
        );
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(version, 2);
        assert_eq!(read_application_id(&connection), 0);
    }
}
