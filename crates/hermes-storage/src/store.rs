//! Thread-safe SQLite-backed persistence for sessions, memories, and cron state.
//!
//! [`StateStore`] serializes writes through a single `rusqlite::Connection`
//! behind a mutex. All compound mutations run in SQLite transactions and all
//! reads use parameterized statements.
//!
//! Reads that answer a waiting client use the `*_snapshot` methods: they take
//! SQLite's last committed snapshot through a short-lived query-only
//! connection, so an in-flight token-accounting write cannot stall the reply.
//! Exact readers and write barriers stay on the writer connection, so work a
//! request starts but does not await still observes every committed token.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;

use hermes_core::{
    HermesError, HermesResult, MemoryConfig, Message, Role, STEER_DISPLAY_KIND, SessionId,
    SessionMetadata, TokenUsage, UserRowInput, classify_user_row_provenance, ensure_private_dir,
    is_hidden_display_kind, is_machinery_display_kind,
};
use rusqlite::types::{Type, Value as SqlValue};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Row, Transaction, TransactionBehavior, params,
    params_from_iter,
};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime, UtcOffset};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::coordination::MAX_SESSION_LINEAGE_IDS;
use crate::history_identity::{DisplayDigest, HistoryCopy, resolve_history, uid_lookup_available};
use crate::models::{
    AnchoredView, AnchoredWindow, CANONICAL_BOT_CHAT_TITLE, CompressionRecord, CronJobRecord,
    CronRunRecord, MemoryEntry, MemoryScope, MessageEnds, MessagePage, RowVisibility, SearchHit,
    SearchSort, SenderScope, SessionOrigin, SessionStop, SteerEvidence, StoredMessage,
    StoredResponse, TitleSource, ToolPin, ToolSnapshotPin,
};
use crate::schema;

const SESSION_COLUMNS: &str = "id, title, platform, provider, model, cwd, parent_session_id, \
    input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, \
    message_count, created_at, updated_at, turn_started_at";

const MEMORY_COLUMNS: &str = "id, scope, key, content, tags_json, updated_at";

const CRON_JOB_COLUMNS: &str = "id, name, schedule, prompt, platform, target, enabled, \
    next_run_at, last_run_at, last_status, created_at";

const CRON_RUN_COLUMNS: &str = "id, job_id, started_at, finished_at, status, summary";

const COMPRESSION_COLUMNS: &str =
    "id, session_id, before_count, after_count, summary_note, created_at";

const RESPONSE_COLUMNS: &str = "id, session_id, model, status, payload_json, created_at";

const SQLITE_SIDECARS: [&str; 3] = ["-wal", "-shm", "-journal"];

const MAX_RESPONSE_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
const MAX_RESPONSE_FIELD_BYTES: usize = 256;
const MAX_DETACHED_RESULT_FIELD_BYTES: usize = 256;
const DETACHED_RESULT_SHA256_HEX_LEN: usize = 64;
const MAX_FORK_TITLE_CHARS: usize = 200;

/// Wall-clock budget of one message-uid side-table walk step.
const UID_ROWS_STEP: std::time::Duration = std::time::Duration::from_millis(50);

const WEBHOOK_EVENT_PRUNE_LIMIT: usize = 1_000;
const WEBHOOK_EVENT_MAX_ROWS: i64 = 100_000;
const WEBHOOK_EVENT_MAX_ROWS_PER_PLATFORM: i64 = 25_000;
const MAX_WEBHOOK_PLATFORM_BYTES: usize = 64;
const MAX_WEBHOOK_EVENT_ID_BYTES: usize = 256;
/// Maximum UTF-8 bytes retained for one durable webhook response.
pub const MAX_WEBHOOK_REPLY_BYTES: usize = 256 * 1024;

/// The prefix that marks a local session's logical owner id (`local-<hash>`).
///
/// A bound local session stores its owner id in the row's origin `chat_id`
/// column; compression and reset segments inherit that id, so every row of one
/// local conversation names the same logical owner.
pub const LOCAL_OWNER_PREFIX: &str = "local-";

/// Creation labels whose session rows are local-surface conversations (the
/// upstream legacy-local set plus the canonical `local` label).
///
/// A hosted-room member (`bot_room`) or a cron job runs on a local session
/// whose row keeps that label instead of `local`, so the row's local owner
/// `chat_id` decides owner resolution, never the label alone.
pub const LOCAL_SESSION_SOURCES: &[&str] = &[
    "cli", "tui", "gui", "desktop", "oneshot", "tool", "acp", "local",
];

/// Bound on the parent walk that proves a segment row belongs to the lineage
/// its claimed owner names. A longer (or cyclic) chain is not lineage evidence.
const MAX_SEGMENT_LINEAGE_HOPS: usize = 1_024;

/// Named refusal for a row that copied a local owner id no lineage of its owns.
///
/// A constant message: the refusal never echoes the row id, the claimed owner,
/// or any stored path.
const LOCAL_SEGMENT_REFUSED: &str = "session segment is not available on this storage";
const MAX_LIKE_SNIPPET_CHARS: usize = 240;

/// Default lease duration (seconds) held while a claimed cron job is in flight.
pub const DEFAULT_CRON_LEASE_SECS: u64 = 900;
/// Default time-to-live (seconds) for a durable session compression lease
/// claimed through [`StateStore::try_acquire_compression_lock`].
pub const DEFAULT_COMPRESSION_LOCK_TTL_SECS: u64 = 300;
/// Maximum length in UTF-8 bytes of a compression lock holder name accepted by
/// [`StateStore::try_acquire_compression_lock`].
pub const MAX_COMPRESSION_LOCK_HOLDER_BYTES: usize = 128;
/// Default global maximum number of persisted cron jobs enforced by [`StateStore::upsert_cron_job_bounded`].
pub const DEFAULT_MAX_CRON_JOBS: usize = 1_024;
/// Default per-session (`target`) maximum number of persisted cron jobs.
pub const DEFAULT_MAX_CRON_JOBS_PER_SESSION: usize = 64;
/// Maximum number of `cron_runs` history rows retained per cron job.
pub const MAX_CRON_RUNS_PER_JOB: usize = 200;
/// Maximum UTF-8 byte length of the markdown rendered by [`StateStore::render_memory_block`].
pub const MAX_MEMORY_BLOCK_BYTES: usize = 64 * 1024;
/// Bounded retries for a transient SQLite open/migration race before it is
/// surfaced as a real error. Concurrent [`StateStore::open`] calls commit
/// schema DDL while sibling openers initialize FTS5 virtual tables and
/// triggers; when one commit lands while another opener is inside FTS5's
/// `xConnect` (its nested shadow-table read) and `sqlite3_prepare`'s single
/// `SQLITE_SCHEMA` retry is already spent, SQLite reports `SQLITE_BUSY`,
/// `SQLITE_LOCKED`, or `SQLITE_SCHEMA` under texts like
/// `vtable constructor failed: messages_fts` or `table ... already exists`.
/// The store is healthy and a rerun opens fine, so the race is waited out,
/// never reported as damage.
const OPEN_RACE_RETRY_ATTEMPTS: u64 = 12;
/// Base backoff between open-race retries, multiplied by the attempt number
/// and extended by up to half that delay in jitter so a crowded open
/// converges instead of retrying in lockstep and live-locking.
const OPEN_RACE_BACKOFF_MS: u64 = 25;
/// Maximum cumulative approximate message bytes [`StateStore::load_messages`] and
/// compare-and-swap transcript reloads will materialize in memory.
const MAX_LOAD_MESSAGES_BYTES: usize = 32 * 1024 * 1024;
/// Row ceiling for full-transcript loads, bounding transcripts made of
/// near-empty messages the byte budget alone cannot stop.
const MAX_LOAD_MESSAGES_ROWS: usize = 1_000_000;
/// Conservative row ceiling for list queries so oversized tables cannot exhaust
/// process memory while materializing results.
const MAX_LIST_ROWS: usize = 10_000;
/// Maximum durable lost-turn admissions waiting for terminal settlement.
const MAX_UNSETTLED_LOST_TURN_ADMISSIONS: usize = MAX_LIST_ROWS;
/// Maximum compact removed-identity tombstones retained per session for
/// display reads.
///
/// Every tombstone entry stores only SHA-256 digests and identity metadata,
/// so the ledger holds compact hash entries rather than removed payloads. The
/// ledger is pruned to the newest entries per session after every takeback,
/// ordered by whole takebacks, so the boundary never drops part of a single
/// takeback and a long-lived session cannot grow it without bound.
const MAX_REMOVED_IDENTITIES_PER_SESSION: usize = 4096;
/// Maximum ancestor sessions a display read resolves tombstones through.
///
/// Longer chains fail closed, while a visited set stops cyclic walks.
const MAX_DISPLAY_ANCESTOR_CHAIN: usize = 64;
/// Maximum retained bytes of one durable lost-turn admission payload.
const MAX_LOST_TURN_TEXT_BYTES: usize = 64 * 1024;
/// Maximum durable absorption rows retained per session.
///
/// Each row is a compact uid pair, and terminal sessions delete theirs with
/// the session row; the bound keeps a pathological compaction history from
/// growing one session's ledger without limit.
const MAX_ABSORBED_IDENTITIES_PER_SESSION: usize = 4096;
/// Maximum raw UTF-8 byte length of a persisted `display_metadata` JSON value.
///
/// Display metadata carries compact producer flags, submission ids, a summary
/// carrier's absorbed-uid witness list, and a restatement row's model-text
/// sidecar, which mirrors the restated request text. Every write path
/// serializes the map through [`serialize_display_metadata`], which refuses
/// any exact serialization beyond this bound before the row lands, so no
/// accepted write can fail to read back. A corrupted or hostile blob beyond
/// the bound still fails closed on the read side before the JSON parser sees
/// it, keeping the per-row parse cost inside the message budget instead of
/// scaling with whatever the database holds.
const MAX_DISPLAY_METADATA_BYTES: usize = MAX_LOAD_MESSAGES_BYTES + 1024 * 1024;
/// Maximum distinct absorbed message uids one row may carry into display
/// resolution, matching the durable absorption ledger's per-session bound.
const MAX_ABSORBED_MESSAGE_UIDS_PER_ROW: usize = 4096;
/// Maximum UTF-8 byte length of one absorbed message uid honored in display
/// resolution. Durable uids are UUID strings; the bound only rejects
/// pathological entries.
const MAX_ABSORBED_MESSAGE_UID_BYTES: usize = 128;
/// Metadata key naming the durable identities a repaired assistant reply
/// absorbed into one model-facing message.
const ABSORBED_REPLY_UIDS_METADATA_KEY: &str = "_absorbed_message_uids";
/// Maximum repaired-reply constituents substituted for one carrier row.
///
/// A repaired reply is normally two or three separate assistant messages. The
/// bound keeps a hostile metadata list from driving an unbounded archive scan
/// or substitution.
const MAX_REPAIRED_REPLY_PARTS: usize = 32;
/// Maximum distinct archived candidates retained for one absorbed uid.
const MAX_REPAIRED_REPLY_CANDIDATES_PER_UID: usize = 4;
/// Maximum candidate combinations tried before repaired-reply substitution
/// fails closed without exposing the unfiltered carrier.
const MAX_REPAIRED_REPLY_COMBINATIONS: usize = 64;
/// Bits reserved for a constituent index inside an opaque display cursor.
const DISPLAY_PART_CURSOR_BITS: u32 = 6;
/// Mask selecting the constituent index from an opaque display cursor.
const DISPLAY_PART_CURSOR_MASK: i64 = (1_i64 << DISPLAY_PART_CURSOR_BITS) - 1;
/// Maximum raw rows one search source query materializes before paging.
///
/// Search ranks at the SQL layer and applies its logical-message dedupe and
/// pagination afterwards, so the scan itself must stay bounded even when a
/// caller asks for a small page from a large transcript set.
const MAX_SEARCH_SOURCE_ROWS: usize = 4096;
/// Maximum approximate payload bytes one search source query materializes.
const MAX_SEARCH_SOURCE_BYTES: usize = 16 * 1024 * 1024;
/// Patience for a waiter on the in-process writer connection lock, matching
/// the transcript-row write patience; a refused write ends the turn.
const WRITER_LOCK_PATIENCE: std::time::Duration = std::time::Duration::from_secs(60);
/// Poll interval for the in-process writer connection lock while contended.
const WRITER_LOCK_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);
/// A waiter woken this long after its deadline did not wait: the whole
/// machine stood still (memory exhausted, laptop asleep) and the holder could
/// not finish either.
const WRITER_LOCK_STALL: std::time::Duration = std::time::Duration::from_secs(1);

/// The lowercase SHA-256 hex digest of `text`.
pub(crate) fn sha256_hex_of(text: &str) -> String {
    use std::fmt::Write as _;
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Display kind of a user row retained for display only after a safety
/// refusal.
///
/// Upstream archives such a row out of the model context while keeping it
/// visible in history reads. This port's turn loop writes no refusal rows; they
/// arrive through imported transcripts, so the kind exists as the read-side
/// contract for stored transcripts: a row carrying it
/// stays visible to history reads but must never re-enter a model
/// conversation context. [`StateStore::fork_session`] enforces this by
/// excluding it from the copied transcript, and the agent's provider request
/// on an ordinary resume excludes it through [`is_refused_ask_row`].
pub const REFUSED_ASK_DISPLAY_KIND: &str = "content_refused";

/// Whether `message` is a display-only refused-ask row that model-context
/// replay must exclude while history reads keep it visible.
#[must_use]
pub fn is_refused_ask_row(message: &Message) -> bool {
    message.display_kind.as_deref() == Some(REFUSED_ASK_DISPLAY_KIND)
}

/// Whether a stored row is a real user turn `/retry` may take back.
///
/// Steering corrections, producer bookkeeping, and refused-ask display rows are
/// not user turns a retry can re-send.
fn is_retryable_user_row(role: &str, display_kind: Option<&str>) -> bool {
    role == "user"
        && display_kind != Some(STEER_DISPLAY_KIND)
        && display_kind != Some(REFUSED_ASK_DISPLAY_KIND)
        && !is_machinery_display_kind(display_kind)
}

/// Which rows a transcript fingerprint counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptView {
    /// The live rows a replay read loads.
    Active,
    /// Live plus compaction-archived rows, over the lineage a display page
    /// crosses (overflow resets included).
    Display,
}

/// A fingerprint of what one transcript read loads.
///
/// Any append, rewind, undo, compaction, or size-changing in-place rewrite
/// moves it, so a payload derived from the transcript can be reused while it
/// holds. Row identity alone cannot see an in-place rewrite that keeps the row
/// count and highest row id, so [`Self::content_revision`] sums the stored text
/// and tool-call sizes across the same rows. A same-size rewrite can leave the
/// fingerprint unchanged. A `Display` revision counts the shown rows instead
/// (live plus compaction-archived, over the lineage a display page crosses).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConversationRevision {
    /// The sessions the read crosses: the session and, over a lineage, its
    /// compression ancestors.
    pub lineage_ids: Vec<SessionId>,
    /// Rows the view reads.
    pub row_count: i64,
    /// Highest row identity the view reads.
    pub max_row_id: i64,
    /// Summed SQLite lengths of `content` and `tool_calls_json` across the rows
    /// the view reads. A rewrite preserving those lengths leaves this unchanged.
    pub content_revision: i64,
}

/// Terminal state for a claimed webhook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebhookEventStatus {
    /// The agent turn completed successfully.
    Completed,
    /// Processing started but did not complete; retries remain suppressed.
    Failed,
}

impl WebhookEventStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
}

/// Result of atomically claiming a provider webhook event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebhookEventClaim {
    /// This caller owns the new `processing` row.
    Claimed,
    /// A processing, completed, or failed row already exists.
    Duplicate,
    /// The ledger remains at its row cap after bounded eviction of non-processing rows.
    CapacityExceeded,
}

/// Outcome of atomically recording a detached result and its transcript message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetachedStoreOutcome {
    /// The result key and transcript message were committed in one transaction.
    Recorded {
        /// SQLite row ID of the appended transcript message.
        message_id: i64,
    },
    /// The result key was committed without a transcript row because its output
    /// had already been consumed by the running turn.
    Withdrawn,
    /// The key already exists with the same session and payload digest.
    Duplicate,
    /// The key already exists with a different session or payload digest.
    DigestConflict,
}

/// Row disposition of an in-place compaction
/// ([`StateStore::replace_messages_in_place_compressed`] and its named-coverage
/// form).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InPlaceCompactionOutcome {
    /// Covered rows that no retained message claimed, archived out of the
    /// live transcript as summarized history.
    pub archived_rows: usize,
    /// Covered rows a retained message claimed; each stays live, rewritten in
    /// place to stand for its carried copy.
    pub claimed_rows: usize,
    /// Rows outside the coverage - appended after the watermark, or never
    /// named - kept as the live concurrent tail of the final transcript.
    pub concurrent_tail_rows: usize,
    /// Summary and unclaimed retained messages inserted as fresh rows.
    pub inserted_rows: usize,
}

/// Disposition of one [`StateStore::append_message_once`] write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppendOnceOutcome {
    /// SQLite row ID holding the message: the row just inserted, or the row
    /// the session already held under the message's durable uid.
    pub row_id: i64,
    /// Whether a new row was written. `false` means the session already held
    /// a row under the message's durable uid and that row was rewritten in
    /// place with the live body instead.
    pub inserted: bool,
}

/// One removed transcript row snapshotted by a retry takeback.
///
/// The snapshot holds every stored column of the row, so a failed re-run can
/// restore the exact prior exchange. It never persists anywhere: it lives only
/// inside the takeback the caller holds while the replacement turn runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemovedMessageRow {
    /// Transcript sequence of the removed row.
    pub seq: i64,
    /// Stored role discriminator.
    pub role: String,
    /// Stored text payload.
    pub content: String,
    /// Stored reasoning trace, when the row carried one.
    pub reasoning: Option<String>,
    /// Stored serialized tool calls, when the row issued any.
    pub tool_calls_json: Option<String>,
    /// Matching tool-call id, when the row is a tool result.
    pub tool_call_id: Option<String>,
    /// Tool name, when the row is a tool result.
    pub tool_name: Option<String>,
    /// Row creation timestamp in RFC 3339 form.
    pub created_at: String,
    /// Durable per-occurrence identity, when the row carried one.
    pub message_uid: Option<String>,
    /// Persisted display kind, when the row carried one.
    pub display_kind: Option<String>,
    /// Persisted display metadata JSON, when the row carried one.
    pub display_metadata: Option<String>,
}

/// One archived row removed alongside a live message removal.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ArchivedMessageRow {
    archive_id: i64,
    original_id: i64,
    session_id: String,
    seq: i64,
    role: String,
    content: String,
    reasoning: Option<String>,
    tool_calls_json: Option<String>,
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    created_at: String,
    message_uid: Option<String>,
    display_kind: Option<String>,
    display_metadata: Option<String>,
    archived_at: String,
}

/// Outcome of taking back the last user turn for `/retry`.
///
/// The replaced exchange is removed from the live transcript, so an archived or
/// parent copy of the question never becomes visible again. The prompt text is
/// returned for the caller to run as a fresh turn, and the removed rows are
/// snapshotted so a failed re-run can restore the exact prior exchange.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RetryTakeback {
    /// Prompt text of the removed user turn.
    pub prompt: String,
    /// Durable identity of the removed prompt, when it carried one.
    pub prompt_uid: Option<String>,
    /// Number of transcript rows removed by the takeback.
    pub removed_rows: usize,
    /// Sequence the transcript was cut after; `0` means nothing preceded it.
    pub keep_through_seq: i64,
    /// Monotonic per-session sequence stamped on this takeback's tombstones.
    pub takeback_seq: i64,
    /// Exact stored rows the takeback removed, in transcript order.
    pub snapshot: Vec<RemovedMessageRow>,
    /// Archived copies deleted by the takeback, restored with the snapshot.
    archived_snapshot: Vec<ArchivedMessageRow>,
}

/// State of a durable lost-turn admission row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LostTurnAdmissionState {
    /// Waiting behind an earlier admission.
    Queued,
    /// Claimed by a drain that is executing it.
    Running,
    /// The executor exited without settling the turn.
    Unknown,
    /// Resolved terminally; the row is deleted.
    Settled,
}

impl LostTurnAdmissionState {
    /// Canonical persisted state string.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Unknown => "unknown",
            Self::Settled => "settled",
        }
    }

    /// Parse a persisted state string, failing closed on anything unknown.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        match raw {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "unknown" => Ok(Self::Unknown),
            "settled" => Ok(Self::Settled),
            other => Err(HermesError::Storage(format!(
                "unknown lost-turn admission state: {other}"
            ))),
        }
    }
}

/// Raw persisted fields of one lost-turn webhook admission awaiting recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredLostTurnAdmissionRow {
    /// Session identifier stored in SQLite.
    pub session_id: String,
    /// Admission identifier stored in SQLite.
    pub admission_id: String,
    /// Payload text stored in SQLite.
    pub text: String,
    /// Persisted lifecycle label, which may be corrupt.
    pub state: String,
    /// Creation time in Unix milliseconds.
    pub created_at: i64,
    /// Last state transition time in Unix milliseconds.
    pub updated_at: i64,
}

impl StoredLostTurnAdmissionRow {
    /// Decode this row independently, returning `None` for a corrupt lifecycle label.
    ///
    /// Recovery uses this per-row boundary so one bad admission cannot poison
    /// every other admission returned by the same SQLite query.
    #[must_use]
    pub fn into_recovery_record(self) -> Option<LostTurnAdmissionRecord> {
        let state = LostTurnAdmissionState::parse(&self.state).ok()?;
        Some(LostTurnAdmissionRecord {
            session_id: SessionId(self.session_id),
            admission_id: self.admission_id,
            text: self.text,
            state,
            created_at: self.created_at,
            updated_at: self.updated_at,
        })
    }
}

/// One durable lost-turn admission row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LostTurnAdmissionRecord {
    /// Session whose lost-turn queue holds the admission.
    pub session_id: SessionId,
    /// Admission identifier, unique within the session.
    pub admission_id: String,
    /// Text the admission will run.
    pub text: String,
    /// Current persisted lifecycle state.
    pub state: LostTurnAdmissionState,
    /// Creation time in Unix milliseconds.
    pub created_at: i64,
    /// Last state transition time in Unix milliseconds.
    pub updated_at: i64,
}

/// One durable row of a cron job's automatic re-run ladder.
///
/// A row exists only while a re-run of a job whose model was unreachable is
/// parked ahead of the schedule's own next occurrence. Deleting the job
/// removes its row with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronUnreachableRetryRecord {
    /// Job whose ladder state the row holds.
    pub job_id: String,
    /// Re-runs already scheduled for the occurrence being retried, starting at 1.
    pub attempt: i64,
    /// Instant the pending re-run fires.
    pub next_retry_at: Option<OffsetDateTime>,
    /// Schedule's own next occurrence the re-run precedes.
    pub natural_next_run_at: Option<OffsetDateTime>,
    /// When the row was last written, in UTC.
    pub updated_at: OffsetDateTime,
}

/// Internal conversion error attached to `rusqlite` column failures.
#[derive(Debug, thiserror::Error)]
enum StorageErr {
    /// A role or scope discriminator contained an unsupported value.
    #[error("invalid {kind} value `{value}`")]
    InvalidEnum {
        /// Kind of discriminator being parsed.
        kind: &'static str,
        /// Unsupported database value.
        value: String,
    },
    /// A JSON column could not be decoded.
    #[error("invalid JSON at column {column}: {source}")]
    Json {
        /// Zero-based column index.
        column: usize,
        /// Underlying JSON parse failure.
        #[source]
        source: serde_json::Error,
    },
    /// A timestamp column could not be decoded.
    #[error("invalid timestamp at column {column}: {source}")]
    Timestamp {
        /// Zero-based column index.
        column: usize,
        /// Underlying RFC 3339 parse failure.
        #[source]
        source: time::error::Parse,
    },
    /// A non-negative integer column was negative or too large for its target.
    #[error("integer at column {column} is outside the supported range: {value}")]
    IntegerRange {
        /// Zero-based column index.
        column: usize,
        /// Rejected database value.
        value: String,
    },
    /// A write value cannot be represented by SQLite's signed 64-bit integers.
    #[error("integer exceeds the SQLite INTEGER range")]
    IntegerOverflow,
    /// A persisted text value exceeded the maximum supported byte length.
    #[error("text exceeds the maximum supported length of {limit} bytes")]
    Oversized {
        /// Maximum supported byte length.
        limit: usize,
    },
}

/// Conversion extension for `rusqlite` results.
trait StorageResultExt<T> {
    /// Convert a `rusqlite` result into the workspace error taxonomy.
    fn storage(self) -> HermesResult<T>;
}

impl<T> StorageResultExt<T> for rusqlite::Result<T> {
    fn storage(self) -> HermesResult<T> {
        self.map_err(|error| HermesError::Storage(error.to_string()))
    }
}

/// The exact turn clock one admitted turn owns.
///
/// A lease is an in-process capability, not a wire field, so it deliberately
/// does not implement serialization. Its start value and generation are
/// immutable after the store issues it. The generation is the row's
/// `turn_clock_generation` counter at issue time: every acquire and every
/// clear bumps that counter, so a stale lease can never match a replacement
/// turn that reuses the same start value after an idle (NULL) transition.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnClockLease {
    session_id: SessionId,
    started_at: f64,
    generation: i64,
}

impl TurnClockLease {
    /// The session whose turn clock this lease owns.
    #[must_use]
    pub fn session_id(&self) -> &SessionId {
        &self.session_id
    }

    /// The exact epoch-seconds start value the store accepted.
    #[must_use]
    pub const fn started_at(&self) -> f64 {
        self.started_at
    }
}

/// Validate a caller-provided turn clock start.
fn validate_turn_started_at(value: f64) -> HermesResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(HermesError::Validation(
            "turn_started_at must be a finite non-negative epoch".to_owned(),
        ));
    }
    Ok(())
}

/// Compare two finite lease starts exactly; a lease is a capability value.
#[allow(clippy::float_cmp)]
fn same_lease_start(left: f64, right: f64) -> bool {
    left == right
}

/// A thread-safe SQLite state store shared by the agent runtime and scheduler.
///
/// Writes and exact readers serialize on one writer connection; the
/// `*_snapshot` readers use a short-lived committed-snapshot connection so a
/// file-backed client reply never waits for an in-flight token-accounting
/// write.
pub struct StateStore {
    connection: Mutex<Connection>,
    /// Hardened database file that short-lived committed-snapshot readers
    /// may attach to.
    ///
    /// In-memory stores have no second connection and fall back to the writer.
    snapshot_target: Option<SnapshotTarget>,
    memory_enabled: AtomicBool,
    memory_max_entries: AtomicUsize,
}

/// Identity of the database file the writer opened and hardened.
///
/// On Unix this is the `(dev, ino)` pair read from the hardened descriptor,
/// so a snapshot reader can prove its path still names that exact file.
/// Other platforms expose no stable file identity through `std` and rely on
/// the symlink and regular-file checks alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DatabaseFileIdentity {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

impl DatabaseFileIdentity {
    #[cfg(unix)]
    fn of(metadata: &fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;

        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        }
    }

    #[cfg(not(unix))]
    fn of(metadata: &fs::Metadata) -> Self {
        let _ = metadata;
        Self {}
    }
}

/// Database file a committed-snapshot reader may open, pinned to the
/// identity the writer verified when the store was opened.
struct SnapshotTarget {
    /// Canonical path resolved when the writer opened the store.
    path: PathBuf,
    /// Identity of the file behind the writer connection.
    identity: DatabaseFileIdentity,
    /// Random `database_id` the writer read from its own database.
    database_id: String,
}

impl SnapshotTarget {
    /// Re-run the store's database hardening against `path` without
    /// modifying anything, and require it to still name the writer's file.
    fn verify(&self) -> HermesResult<()> {
        verify_snapshot_database_file(&self.path, self.identity)
    }

    /// Harden a freshly opened read-only `connection` and prove it reads the
    /// writer's own database.
    ///
    /// SQLite opens by pathname, so the path checks around the open cannot
    /// rule out a database swapped in and back out between them. The opened
    /// handle must therefore carry the Hermes `application_id` and the
    /// writer's `database_id`; any other database fails closed with
    /// [`HermesError::Security`].
    fn bind_snapshot_connection(&self, connection: Connection) -> HermesResult<Option<Connection>> {
        self.bind_snapshot_connection_with_timeout(connection, std::time::Duration::ZERO, true)
    }

    fn bind_snapshot_connection_with_timeout(
        &self,
        connection: Connection,
        busy_timeout: std::time::Duration,
        allow_writer_fallback: bool,
    ) -> HermesResult<Option<Connection>> {
        connection
            .execute_batch("PRAGMA query_only = ON;")
            .storage()?;
        self.verify()?;
        connection.busy_timeout(busy_timeout).storage()?;
        let application_id: i32 =
            match connection.query_row("PRAGMA application_id", [], |row| row.get(0)) {
                Ok(application_id) => application_id,
                Err(error) => {
                    return self.read_only_attach_failure_with(&error, allow_writer_fallback);
                }
            };
        if application_id != schema::HERMES_RUST_APPLICATION_ID {
            return Err(HermesError::Security(
                "snapshot reader refused a database owned by another application".to_owned(),
            ));
        }
        let database_id = match schema::read_database_id(&connection) {
            Ok(database_id) => database_id,
            // `SQLITE_ERROR` here means the database has no identity table.
            Err(error)
                if error.sqlite_extended_error_code() == Some(rusqlite::ffi::SQLITE_ERROR) =>
            {
                None
            }
            Err(error) => {
                return self.read_only_attach_failure_with(&error, allow_writer_fallback);
            }
        };
        if database_id.as_deref() != Some(self.database_id.as_str()) {
            return Err(HermesError::Security(format!(
                "snapshot reader refused a database that is not the writer's own: {}",
                self.path.display()
            )));
        }
        Ok(Some(connection))
    }

    /// Resolve a strictly read-only open or first read that SQLite refused.
    ///
    /// The path is re-verified first, so a replaced or symlinked database
    /// still fails closed with [`HermesError::Security`]. Only when the file
    /// is the writer's own, SQLite could not attach the WAL index read-only,
    /// and the caller permits the writer fallback does the read use the
    /// hardened writer.
    fn read_only_attach_failure(
        &self,
        error: &rusqlite::Error,
    ) -> HermesResult<Option<Connection>> {
        self.read_only_attach_failure_with(error, true)
    }

    fn read_only_attach_failure_with(
        &self,
        error: &rusqlite::Error,
        allow_writer_fallback: bool,
    ) -> HermesResult<Option<Connection>> {
        self.verify()?;
        if is_read_only_wal_index_error(error) {
            if allow_writer_fallback {
                debug!(
                    path = %self.path.display(),
                    error = %error,
                    "snapshot reader cannot attach the WAL index read-only; using the writer"
                );
                return Ok(None);
            }
            return Err(HermesError::Storage(format!(
                "watcher snapshot reader cannot attach the WAL index read-only: {error}"
            )));
        }
        Err(HermesError::Storage(error.to_string()))
    }
}

impl std::fmt::Debug for StateStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("StateStore").finish_non_exhaustive()
    }
}

impl StateStore {
    /// Open or create a SQLite state store at `path`.
    ///
    /// Missing parent directories are created with owner-only (`0700`) permissions
    /// via [`ensure_private_dir`]. Before SQLite opens the database, existing
    /// `-wal`/`-shm`/`-journal` sidecars must be regular files rather than symbolic
    /// links, owned by the current user where the platform exposes that identity, and
    /// are tightened to `0600` on Unix through file descriptors opened with
    /// `O_NOFOLLOW | O_NONBLOCK`. Database files receive the same owner-only treatment.
    /// For a brand-new database only, missing WAL/SHM files are pre-created with mode
    /// `0600` so SQLite cannot expose them through an ambient umask. Existing databases
    /// never gain a synthetic WAL before corruption checks; every sidecar SQLite does
    /// create is verified and tightened immediately after successful initialization,
    /// and an open that fails after SQLite has already created sidecars still tightens
    /// them before returning its own error, so a failed open never leaves a
    /// world-readable `-wal`/`-shm` behind.
    ///
    /// On Unix the `(dev, ino)` identity read from the hardened database
    /// descriptor is pinned: the path must name the same file before and after
    /// SQLite opens it, and the `*_snapshot` readers refuse with
    /// [`HermesError::Security`] any other file later found at the path. The
    /// database's random `database_id` is pinned too, so a snapshot reader
    /// also refuses any other Hermes database it ends up attached to. A
    /// database path that cannot be canonicalized after the open fails with
    /// [`HermesError::Security`] rather than opening without those pins.
    ///
    /// Transient SQLite races raised while concurrent openers initialize the
    /// same database (lock contention, schema changes committed mid-statement,
    /// and FTS5 virtual-table constructor races) are retried bounded inside
    /// `open_connection_with_schema_race_retry`; older schema stores are
    /// migrated by the same idempotent initialization on every attempt.
    pub fn open(path: &Path) -> HermesResult<Self> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            ensure_private_dir(parent)?;
        }

        let database_is_new = match fs::symlink_metadata(path) {
            Ok(_) => false,
            Err(error) if error.kind() == ErrorKind::NotFound => true,
            Err(error) => return Err(error.into()),
        };
        harden_sqlite_sidecars(path)?;
        let database_result = prepare_private_database_file(path);
        let sidecar_result = harden_sqlite_sidecars(path);
        let prepared_identity = database_result?;
        sidecar_result?;
        if database_is_new {
            prepare_private_wal_sidecars(path)?;
        }

        let open_result = open_connection_with_schema_race_retry(path);
        // Harden whatever sidecars the attempt left behind even when it
        // failed: a schema or migration error raised after SQLite created a
        // `-wal`/`-shm` through the ambient umask must not leak a
        // world-readable file, and a hardening failure must not mask the
        // original open error.
        let harden_result = harden_sqlite_sidecars(path);
        let (connection, identity) = match open_result {
            Ok(connection) => {
                harden_result?;
                // SQLite touched the main file itself during initialization;
                // revalidate its ownership, link count, and mode.
                let identity = prepare_private_database_file(path)?;
                if identity != prepared_identity {
                    return Err(HermesError::Security(format!(
                        "state database was replaced while it was opened: {}",
                        path.display()
                    )));
                }
                (connection, identity)
            }
            Err(open_error) => {
                if let Err(harden_error) = harden_result {
                    warn!(
                        path = %path.display(),
                        error = %harden_error,
                        "failed to tighten database sidecars after a failed open"
                    );
                }
                return Err(open_error);
            }
        };
        debug!(path = %path.display(), "opened Hermes state store");
        // Resolve once so a short-lived snapshot reader keeps observing the
        // same database even if the process changes its working directory.
        let canonical = fs::canonicalize(path).map_err(|error| {
            HermesError::Security(format!(
                "cannot resolve the opened state database path {}: {error}",
                path.display()
            ))
        })?;
        let database_id = schema::read_database_id(&connection)
            .storage()?
            .ok_or_else(|| {
                HermesError::Storage(format!(
                    "state database has no database_id after initialization: {}",
                    path.display()
                ))
            })?;
        let snapshot_target = SnapshotTarget {
            path: canonical,
            identity,
            database_id,
        };
        snapshot_target.verify()?;
        Ok(Self {
            connection: Mutex::new(connection),
            snapshot_target: Some(snapshot_target),
            memory_enabled: AtomicBool::new(true),
            memory_max_entries: AtomicUsize::new(MemoryConfig::default().max_entries),
        })
    }

    /// Open a state store, running `quick_check()` and retrying once after
    /// quarantining the WAL sidecar when SQLite reports corruption.
    ///
    /// A corruption error from [`StateStore::open`] or from `quick_check()`, or a
    /// `quick_check()` result of `false`, triggers one `quarantine_and_reopen()`
    /// attempt - unless the only damage a full integrity check reports is in
    /// the store's own `messages_fts` search index, the finding list was not
    /// truncated by the integrity check's finding budget, and the rebuilt
    /// index passes a full post-repair integrity check with an `ok` verdict;
    /// only then is the index considered rebuilt in place from the intact
    /// messages ([`StateStore::repair_fts_index`]) and no sidecar quarantined.
    /// Mixed corruption, an unverifiable finding list, or any damage left
    /// after the rebuild falls back to the WAL quarantine path. Transient lock
    /// contention (`SQLITE_BUSY`/`SQLITE_LOCKED`) is returned unchanged and
    /// never quarantines anything: another connection holding a lock is not
    /// evidence of damage. Symlink, permission, and generic I/O errors are
    /// returned unchanged without quarantining anything. A regular WAL
    /// sidecar whose header declares a page size different from the database
    /// header is treated as SQLite WAL corruption before SQLite opens the
    /// store, because SQLite can otherwise read a stale schema version through
    /// such a WAL while reporting the database structurally healthy. Returns
    /// `(store, Some(quarantined_path))` when the WAL was quarantined, or
    /// `(store, None)` when the opened store was already healthy or its search
    /// index was just rebuilt.
    pub fn open_with_wal_quarantine(path: &Path) -> HermesResult<(Self, Option<PathBuf>)> {
        if wal_sidecar_has_foreign_page_size(path) {
            return Self::quarantine_and_reopen(path);
        }
        match Self::open(path) {
            Ok(store) => Self::verify_open_store(store, path),
            Err(err) => {
                if is_sqlite_corruption_error(&err) {
                    Self::quarantine_and_reopen(path)
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Apply the integrity and quarantine policy to a freshly opened store.
    ///
    /// Returns the store healthy or repaired in place, or replaces it through
    /// the WAL quarantine path when non-FTS corruption remains. Busy and
    /// locked errors are returned to the caller without dropping the store.
    fn verify_open_store(store: Self, path: &Path) -> HermesResult<(Self, Option<PathBuf>)> {
        match store.quick_check() {
            Ok(true) => Ok((store, None)),
            Ok(false) => match store.search_index_is_the_only_damage() {
                Ok(true) => Ok((store, None)),
                Ok(false) => {
                    drop(store);
                    Self::quarantine_and_reopen(path)
                }
                Err(error) => Err(error),
            },
            Err(err) => {
                if is_sqlite_corruption_error(&err) {
                    drop(store);
                    Self::quarantine_and_reopen(path)
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Quarantine the WAL sidecar for `path`, reopen the store once, and verify it.
    ///
    /// Returns an error when no WAL sidecar exists, when reopening fails, or when
    /// `quick_check()` on the reopened store fails or returns `false`; the missing-
    /// sidecar and failed-check cases use [`HermesError::Storage`]. On success
    /// returns the reopened store and the quarantined WAL path.
    fn quarantine_and_reopen(path: &Path) -> HermesResult<(Self, Option<PathBuf>)> {
        let Some(quarantined_path) = Self::quarantine_wal_sidecar(path)? else {
            return Err(HermesError::Storage(
                "SQLite corruption recovery requires a WAL sidecar".to_owned(),
            ));
        };
        let reopened = Self::open(path)?;
        if !reopened.quick_check()? {
            return Err(HermesError::Storage(
                "SQLite quick_check still failed after WAL quarantine".to_owned(),
            ));
        }
        Ok((reopened, Some(quarantined_path)))
    }

    /// Open an ephemeral in-memory state store, primarily for tests and tools.
    pub fn open_in_memory() -> HermesResult<Self> {
        let mut connection = Connection::open_in_memory().storage()?;
        schema::initialize(&mut connection)?;
        debug!("opened in-memory Hermes state store");
        Ok(Self {
            connection: Mutex::new(connection),
            snapshot_target: None,
            memory_enabled: AtomicBool::new(true),
            memory_max_entries: AtomicUsize::new(MemoryConfig::default().max_entries),
        })
    }

    /// Apply the memory tool policy inherited from the agent configuration.
    pub fn set_memory_policy(&self, enabled: bool, max_entries: usize) {
        self.memory_enabled.store(enabled, Ordering::Release);
        self.memory_max_entries
            .store(max_entries, Ordering::Release);
    }

    /// Return whether memory tool operations are enabled.
    #[must_use]
    pub fn memory_enabled(&self) -> bool {
        self.memory_enabled.load(Ordering::Acquire)
    }

    /// Return the maximum number of memory entries accepted by the tool.
    #[must_use]
    pub fn memory_max_entries(&self) -> usize {
        self.memory_max_entries.load(Ordering::Acquire)
    }

    /// Verify that SQLite can execute a read query on the live connection.
    pub fn check_ready(&self) -> HermesResult<()> {
        let connection = self.lock()?;
        connection
            .query_row("SELECT 1", [], |row| row.get::<_, i64>(0))
            .storage()?;
        Ok(())
    }

    /// Run SQLite's `PRAGMA quick_check(1)` integrity check on the live connection.
    ///
    /// Returns `Ok(true)` only when the single result row equals `"ok"`
    /// (case-insensitively), and `Ok(false)` for any other check result.
    pub fn quick_check(&self) -> HermesResult<bool> {
        let connection = self.lock()?;
        let result: String = connection
            .query_row("PRAGMA quick_check(1)", [], |row| row.get(0))
            .storage()?;
        Ok(result.eq_ignore_ascii_case("ok"))
    }

    /// Fill the message-uid side table one budgeted step, newest rowids first.
    ///
    /// A store that already had history cannot build `idx_messages_session_uid`
    /// in one `CREATE INDEX`: SQLite holds the write lock while the build reads
    /// every message body, so no process could start a session or save a
    /// message for the length of that history. The side table is filled the
    /// way the upstream `message_rare_rows` is: triggers keep it current for
    /// every writer and this walk covers existing history in short steps, so
    /// each step is a short write. A store that has the index or a complete
    /// table is a no-op, and a store converted from JSONL whose earlier walk
    /// by `id` skipped rows is walked again, finished or not.
    ///
    /// Call this from a maintenance tick; it never blocks on the write lock
    /// longer than one chunk.
    pub fn backfill_uid_rows(&self) -> HermesResult<()> {
        let connection = self.lock()?;
        crate::history_identity::backfill_uid_rows(&connection, UID_ROWS_STEP)
    }

    /// Rebuild this store's `messages_fts` search index from the `messages`
    /// table.
    ///
    /// Port of upstream's FTS self-repair, scoped strictly to this store and
    /// its own search-index objects: the `messages_fts` FTS5 virtual table,
    /// the five `messages_fts_*` shadow tables SQLite drops together with
    /// it, and the three `messages_fts_*` sync triggers. `messages` rows are
    /// only ever read - never written, dropped, or lost - a same-named object
    /// that is not this schema's FTS5 virtual table is refused instead of
    /// replaced, and no other table, trigger, or database is touched.
    ///
    /// The rebuild is bounded: one `IMMEDIATE` transaction drops and recreates
    /// the index, refills it from every stored message, verifies the result
    /// with FTS5's own `integrity-check` command plus row-count parity, and
    /// commits - or rolls back, leaving the store exactly as it was.
    pub fn repair_fts_index(&self) -> HermesResult<()> {
        let mut connection = self.lock()?;
        repair_fts_index_conn(&mut connection)
    }

    /// Rebuild the search index only when it is damaged, returning whether a
    /// rebuild ran.
    ///
    /// The `IMMEDIATE` transaction first verifies that `messages_fts` is still
    /// this store's own FTS5 virtual table, that its three sync triggers are
    /// intact, and that FTS5's `integrity-check` command accepts the index. A
    /// sibling connection may have repaired the index while this caller waited
    /// for the write lock, so a clean check commits without dropping and
    /// refilling the index again. Missing index objects, missing or foreign
    /// triggers, or a failed integrity check run the full
    /// [`repair_fts_index_in_tx`] rebuild in the same transaction.
    fn repair_fts_index_if_damaged(&self) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        if fts_index_objects_are_intact(&transaction)? {
            match transaction.execute(
                "INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')",
                [],
            ) {
                Ok(_) => {
                    transaction.commit().storage()?;
                    return Ok(false);
                }
                Err(error) if sqlite_error_is_busy_or_locked(&error) => {
                    return Err(HermesError::Storage(error.to_string()));
                }
                Err(error) => {
                    debug!(
                        error = %error,
                        "search index integrity check failed; rebuilding messages_fts"
                    );
                }
            }
        }
        repair_fts_index_in_tx(&transaction)?;
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Rebuild the search index when it is the store's only damage, returning
    /// whether the store is now provably healthy.
    ///
    /// Runs a full `PRAGMA integrity_check` and rebuilds `messages_fts` only
    /// when every reported finding names this store's own search index and
    /// the finding list was not truncated at [`INTEGRITY_FINDING_CAP`] - the
    /// messages themselves are sound, so quarantining the WAL sidecar cannot
    /// help and must not discard a healthy store's sidecars. A check that
    /// reports the single `ok` verdict is already healthy: a sibling
    /// connection may have repaired the index between the caller's
    /// `quick_check()` and this full check, so nothing is rebuilt or
    /// quarantined. The pre-check, repair, and post-check run under one
    /// connection lock. After a successful rebuild the repaired database must
    /// pass a full single-finding `PRAGMA integrity_check(1)` with an `ok`
    /// verdict before this returns `true`: if any corruption remains, the
    /// store falls back to the caller's WAL quarantine path instead of being
    /// declared healthy. Any other finding, a truncated check, or a
    /// non-busy repair refusal returns `false` so the caller keeps its
    /// existing recovery path. A busy or locked failure of the rebuild's
    /// `BEGIN IMMEDIATE`, statements, or `COMMIT` is propagated as an error,
    /// classified by SQLite result code, so a transient sibling lock can
    /// never trigger a WAL quarantine.
    fn search_index_is_the_only_damage(&self) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let findings = match collect_integrity_findings_raw(&connection) {
            Ok(findings) => findings,
            Err(error) if sqlite_error_is_busy_or_locked(&error) => {
                return Err(HermesError::Storage(error.to_string()));
            }
            Err(_) => return Ok(false),
        };
        // A sibling connection repaired the index after the caller's
        // `quick_check()`: SQLite reports the single healthy verdict row, so
        // the store is already healthy and must not be rebuilt or quarantined.
        if findings.len() == 1 && findings[0].eq_ignore_ascii_case("ok") {
            return Ok(true);
        }
        // A list that hit the cap is truncated: SQLite stopped checking
        // once its finding budget was spent, so "only the search index is
        // damaged" is not proven and the WAL quarantine path must decide.
        if findings.is_empty()
            || findings.len() >= INTEGRITY_FINDING_CAP
            || !findings.iter().all(|finding| is_fts_index_finding(finding))
        {
            return Ok(false);
        }
        match repair_fts_index_conn_raw(&mut connection) {
            Ok(()) => {}
            Err(FtsRepairError::Busy(error)) => return Err(error),
            Err(FtsRepairError::Other(_)) => return Ok(false),
        }
        // Post-repair verification: only a database whose full integrity
        // check comes back "ok" may skip the WAL quarantine. Any remaining
        // corruption - including damage a truncated pre-repair list never
        // reported - sends the store down the quarantine path.
        match connection.query_row("PRAGMA integrity_check(1)", [], |row| {
            row.get::<_, String>(0)
        }) {
            Ok(verdict) => Ok(verdict.eq_ignore_ascii_case("ok")),
            Err(error) if sqlite_error_is_busy_or_locked(&error) => {
                Err(HermesError::Storage(error.to_string()))
            }
            Err(_) => Ok(false),
        }
    }

    /// Atomically claim a webhook event, pruning a bounded number of expired
    /// terminal (`completed` or `failed`) rows.
    ///
    /// Existing `processing`, `completed`, and `failed` rows are all treated as
    /// duplicates while retained. Expired `completed` and `failed` rows older
    /// than `ttl_secs` are pruned in bounded batches (up to
    /// `WEBHOOK_EVENT_PRUNE_LIMIT` per call). Unexpired rows and active
    /// `processing` rows are never evicted; if the table remains at the global
    /// cap or the platform remains at its per-platform quota after pruning
    /// expired rows, returns [`WebhookEventClaim::CapacityExceeded`] without
    /// inserting a new row or dropping any existing entry.
    pub fn claim_webhook_event(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
    ) -> HermesResult<WebhookEventClaim> {
        self.claim_webhook_event_with_caps(
            platform,
            event_id,
            now_secs,
            ttl_secs,
            WEBHOOK_EVENT_MAX_ROWS,
            WEBHOOK_EVENT_MAX_ROWS_PER_PLATFORM,
        )
    }

    #[cfg(test)]
    pub(crate) fn claim_webhook_event_with_cap(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
        max_rows: i64,
    ) -> HermesResult<WebhookEventClaim> {
        self.claim_webhook_event_with_caps(
            platform, event_id, now_secs, ttl_secs, max_rows, max_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn claim_webhook_event_with_caps(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
        ttl_secs: i64,
        max_rows: i64,
        max_rows_per_platform: i64,
    ) -> HermesResult<WebhookEventClaim> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let prune_limit = usize_to_i64(WEBHOOK_EVENT_PRUNE_LIMIT)?;
        let cutoff = now_secs.saturating_sub(ttl_secs.max(0));
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        transaction
            .execute(
                "DELETE FROM webhook_events WHERE rowid IN (
                     SELECT rowid FROM webhook_events
                     WHERE status IN ('completed', 'failed') AND created_at < ?1
                     ORDER BY created_at ASC, rowid ASC
                     LIMIT ?2
                 )",
                params![cutoff, prune_limit],
            )
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(
                     SELECT 1 FROM webhook_events WHERE platform = ?1 AND event_id = ?2
                 )",
                params![platform, event_id],
                |row| row.get(0),
            )
            .storage()?;
        if exists {
            transaction.commit().storage()?;
            return Ok(WebhookEventClaim::Duplicate);
        }
        let count: i64 = transaction
            .query_row("SELECT COUNT(*) FROM webhook_events", [], |row| row.get(0))
            .storage()?;
        if count >= max_rows {
            transaction.commit().storage()?;
            return Ok(WebhookEventClaim::CapacityExceeded);
        }
        let effective_platform_cap = max_rows_per_platform.min(max_rows);
        let mut platform_count: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM webhook_events WHERE platform = ?1",
                params![platform],
                |row| row.get(0),
            )
            .storage()?;
        if platform_count >= effective_platform_cap {
            let pruned_platform = transaction
                .execute(
                    "DELETE FROM webhook_events WHERE rowid IN (
                         SELECT rowid FROM webhook_events
                         WHERE platform = ?1
                           AND status IN ('completed', 'failed')
                           AND created_at < ?2
                         ORDER BY created_at ASC, rowid ASC
                         LIMIT ?3
                     )",
                    params![platform, cutoff, prune_limit],
                )
                .storage()?;
            if pruned_platform > 0 {
                platform_count = transaction
                    .query_row(
                        "SELECT COUNT(*) FROM webhook_events WHERE platform = ?1",
                        params![platform],
                        |row| row.get(0),
                    )
                    .storage()?;
            }
            if platform_count >= effective_platform_cap {
                transaction.commit().storage()?;
                return Ok(WebhookEventClaim::CapacityExceeded);
            }
        }
        let inserted = transaction
            .execute(
                "INSERT OR IGNORE INTO webhook_events (
                     platform, event_id, status, created_at, updated_at
                 ) VALUES (?1, ?2, 'processing', ?3, ?3)",
                params![platform, event_id, now_secs],
            )
            .storage()?;
        transaction.commit().storage()?;
        if inserted == 0 {
            Ok(WebhookEventClaim::Duplicate)
        } else {
            Ok(WebhookEventClaim::Claimed)
        }
    }

    /// Record the terminal state of a currently processing webhook event.
    ///
    /// Returns `false` when the claim no longer exists or is no longer processing.
    pub fn finish_webhook_event(
        &self,
        platform: &str,
        event_id: &str,
        status: WebhookEventStatus,
        now_secs: i64,
    ) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET status = ?3, updated_at = ?4
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![platform, event_id, status.as_str(), now_secs],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Record a terminal webhook state together with its principal-bound durable
    /// reply and independent reply-delivery status. Callers must redact and bound
    /// the complete JSON value before invoking this method.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_webhook_event_with_reply(
        &self,
        platform: &str,
        event_id: &str,
        status: WebhookEventStatus,
        finished_at: i64,
        reply_json: Option<&str>,
        delivery_status: &str,
        destination: &SessionId,
    ) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        validate_webhook_delivery_status(delivery_status)?;
        if reply_json.is_some_and(|reply| reply.len() > MAX_WEBHOOK_REPLY_BYTES) {
            return Err(HermesError::Validation(format!(
                "webhook reply JSON must not exceed {MAX_WEBHOOK_REPLY_BYTES} bytes"
            )));
        }
        if let Some(reply_json) = reply_json {
            serde_json::from_str::<serde_json::Value>(reply_json).map_err(|_| {
                HermesError::Validation("webhook reply must be valid JSON".to_owned())
            })?;
        }
        validate_detached_result_field("destination", destination.as_str())?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events
                 SET status = ?3, updated_at = ?4, reply_json = ?5, delivery_status = ?6,
                     destination = ?7
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![
                    platform,
                    event_id,
                    status.as_str(),
                    finished_at,
                    reply_json,
                    delivery_status,
                    destination.as_str()
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Load the terminal state, delivery status, optional durable reply, and
    /// original destination for one webhook event. Processing rows return
    /// `None` because their turn has not produced a durable response yet.
    /// The stored reply is only fetched from SQLite when its persisted byte
    /// length is within [`MAX_WEBHOOK_REPLY_BYTES`], so a tampered oversized
    /// row fails closed without ever being materialized into a Rust `String`.
    #[allow(clippy::type_complexity)]
    pub fn load_webhook_event_reply(
        &self,
        platform: &str,
        event_id: &str,
    ) -> HermesResult<Option<(WebhookEventStatus, String, Option<String>, Option<String>)>> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let byte_limit = i64::try_from(MAX_WEBHOOK_REPLY_BYTES).unwrap_or(i64::MAX);
        let connection = self.lock()?;
        let stored = connection
            .query_row(
                "SELECT status, delivery_status,
                        CASE WHEN length(CAST(reply_json AS BLOB)) > ?3
                             THEN NULL ELSE reply_json END,
                        length(CAST(reply_json AS BLOB)), destination
                 FROM webhook_events
                 WHERE platform = ?1 AND event_id = ?2
                   AND status IN ('completed', 'failed')",
                params![platform, event_id, byte_limit],
                |row| {
                    let status = match row.get::<_, String>(0)?.as_str() {
                        "completed" => WebhookEventStatus::Completed,
                        "failed" => WebhookEventStatus::Failed,
                        other => {
                            return Err(rusqlite::Error::FromSqlConversionFailure(
                                0,
                                Type::Text,
                                format!("unsupported webhook status: {other}").into(),
                            ));
                        }
                    };
                    Ok((
                        status,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<i64>>(3)?,
                        row.get::<_, Option<String>>(4)?,
                    ))
                },
            )
            .optional()
            .storage()?;
        if let Some((_, delivery_status, reply_json, reply_bytes, destination)) = &stored {
            validate_webhook_delivery_status(delivery_status).map_err(|_| {
                HermesError::Storage("stored webhook delivery status is invalid".to_owned())
            })?;
            if reply_bytes.is_some_and(|bytes| bytes > byte_limit) {
                return Err(HermesError::Storage(
                    "stored webhook reply exceeds the durable byte limit".to_owned(),
                ));
            }
            if let Some(reply_json) = reply_json {
                if reply_json.len() > MAX_WEBHOOK_REPLY_BYTES {
                    return Err(HermesError::Storage(
                        "stored webhook reply exceeds the durable byte limit".to_owned(),
                    ));
                }
                serde_json::from_str::<serde_json::Value>(reply_json).map_err(|_| {
                    HermesError::Storage("stored webhook reply is not valid JSON".to_owned())
                })?;
            }
            if let Some(destination) = destination {
                validate_detached_result_field("destination", destination).map_err(|_| {
                    HermesError::Storage("stored webhook destination is invalid".to_owned())
                })?;
            }
        }
        Ok(
            stored.map(|(status, delivery_status, reply_json, _, destination)| {
                (status, delivery_status, reply_json, destination)
            }),
        )
    }

    /// Update the durable reply-delivery status and freshness timestamp for a
    /// terminal webhook event. Processing rows are not eligible for delivery updates.
    pub fn mark_webhook_delivery_status(
        &self,
        platform: &str,
        event_id: &str,
        delivery_status: &str,
    ) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        validate_webhook_delivery_status(delivery_status)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET delivery_status = ?3, updated_at = ?4
                 WHERE platform = ?1 AND event_id = ?2
                   AND status IN ('completed', 'failed')",
                params![
                    platform,
                    event_id,
                    delivery_status,
                    OffsetDateTime::now_utc().unix_timestamp()
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Refresh a live processing claim's lease timestamp.
    ///
    /// Returns `false` when the claim no longer exists or is no longer processing.
    pub fn renew_webhook_event_lease(
        &self,
        platform: &str,
        event_id: &str,
        now_secs: i64,
    ) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET updated_at = ?3
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![platform, event_id, now_secs],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Mark processing webhook claims as failed when their lease was not renewed.
    ///
    /// At most `WEBHOOK_EVENT_PRUNE_LIMIT` rows are reclaimed per call. Terminal
    /// failure rows continue to suppress unsafe replay and remain eligible for
    /// normal TTL pruning and capacity eviction.
    pub fn reclaim_stale_processing_webhook_events(
        &self,
        now_secs: i64,
        stale_after_secs: i64,
    ) -> HermesResult<usize> {
        let cutoff = now_secs.saturating_sub(stale_after_secs.max(0));
        let prune_limit = usize_to_i64(WEBHOOK_EVENT_PRUNE_LIMIT)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE webhook_events SET status = 'failed', updated_at = ?2
                 WHERE rowid IN (
                     SELECT rowid FROM webhook_events
                     WHERE status = 'processing' AND updated_at < ?1
                     ORDER BY updated_at ASC, rowid ASC
                     LIMIT ?3
                 )",
                params![cutoff, now_secs, prune_limit],
            )
            .storage()?;
        Ok(changed)
    }

    /// Release an unstarted processing claim so an admission retry can proceed.
    ///
    /// Completed and failed events are deliberately left untouched.
    pub fn release_webhook_event(&self, platform: &str, event_id: &str) -> HermesResult<bool> {
        validate_webhook_platform(platform)?;
        validate_webhook_event_id(event_id)?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM webhook_events
                 WHERE platform = ?1 AND event_id = ?2 AND status = 'processing'",
                params![platform, event_id],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Return the connection's active `PRAGMA synchronous` integer mode (`2` = `FULL`).
    #[cfg(test)]
    pub(crate) fn synchronous_mode(&self) -> HermesResult<i64> {
        let connection = self.lock()?;
        connection
            .query_row("PRAGMA synchronous", [], |row| row.get::<_, i64>(0))
            .storage()
    }

    /// Run `operation` while this store's writer connection is locked.
    ///
    /// Tests use this to model a slow token-accounting write: client-facing
    /// snapshot readers must answer without the lock while exact readers wait
    /// for it. Use a file-backed store: an in-memory store has no second
    /// connection, so its snapshot readers would block on this same writer.
    ///
    /// # Errors
    ///
    /// Returns an error if the database connection lock is poisoned.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn with_writer_locked_for_test<T>(
        &self,
        operation: impl FnOnce(&Connection) -> T,
    ) -> HermesResult<T> {
        let connection = self.lock()?;
        Ok(operation(&connection))
    }

    /// Deliberately poison the connection lock to test readiness failure responses.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn poison_lock_for_test(&self) {
        let _guard = match self.connection.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        panic!("poisoning StateStore lock for readiness testing");
    }

    /// Run `body` while holding the store's connection lock, for tests that
    /// must observe another task preempt cleanly while the synchronous SQLite
    /// path is contended.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn with_connection_lock_for_test<T>(&self, body: impl FnOnce() -> T) -> T {
        let _guard = self
            .connection
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        body()
    }

    /// Inspect a webhook replay-ledger row's status without mutating it.
    ///
    /// # Errors
    ///
    /// Returns an error if the database lock is poisoned or the query fails.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn webhook_event_status_for_test(
        &self,
        platform: &str,
        event_id: &str,
    ) -> HermesResult<Option<String>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT status FROM webhook_events WHERE platform = ?1 AND event_id = ?2",
                params![platform, event_id],
                |row| row.get(0),
            )
            .optional()
            .storage()
    }

    /// Inspect a webhook replay-ledger row's creation and lease timestamps.
    ///
    /// # Errors
    ///
    /// Returns an error if the database lock is poisoned or the query fails.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn webhook_event_lease_timestamps_for_test(
        &self,
        platform: &str,
        event_id: &str,
    ) -> HermesResult<Option<(i64, i64)>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT created_at, updated_at FROM webhook_events
                 WHERE platform = ?1 AND event_id = ?2",
                params![platform, event_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .storage()
    }

    /// Count webhook replay-ledger rows with a given status.
    ///
    /// # Errors
    ///
    /// Returns an error if the database lock is poisoned or the query fails.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn count_webhook_events_by_status_for_test(&self, status: &str) -> HermesResult<i64> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM webhook_events WHERE status = ?1",
                params![status],
                |row| row.get(0),
            )
            .storage()
    }

    /// Persist a new session record.
    pub fn create_session(&self, meta: &SessionMetadata) -> HermesResult<()> {
        let connection = self.lock()?;
        insert_session_row(&connection, meta, false)?;
        Ok(())
    }

    /// Persist a new session record durably marked with `lineage_kind`.
    ///
    /// The kind is trimmed and lowercased before it is stored, and a kind
    /// that is empty after trimming is [`HermesError::Validation`]. The row
    /// and its lineage kind commit together in ONE atomic `INSERT`, so there
    /// is no window where the session exists without its durable kind and no
    /// follow-up write can fail and leave an orphan or unmarked row.
    /// Returns the stored session metadata.
    pub fn create_session_with_lineage_kind(
        &self,
        session: &SessionMetadata,
        lineage_kind: &str,
    ) -> HermesResult<SessionMetadata> {
        let lineage_kind = lineage_kind.trim().to_lowercase();
        if lineage_kind.is_empty() {
            return Err(HermesError::Validation(
                "session lineage kind must not be empty".to_owned(),
            ));
        }
        let connection = self.lock()?;
        insert_session_row_with_lineage_kind(&connection, session, false, Some(&lineage_kind))?;
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = connection
            .query_row(&query, params![session.id.as_str()], session_from_row)
            .storage()?;
        Ok(stored)
    }

    /// Atomically fetch an existing session or insert `meta` inside an `IMMEDIATE` transaction.
    ///
    /// When `meta` is newly inserted and `initial_message` is `Some`, that message is appended
    /// inside the same transaction so concurrent callers never race with `UNIQUE` constraint
    /// errors or duplicate seed messages. Returns the stored session metadata and whether a new
    /// row was created.
    pub fn ensure_session_atomic(
        &self,
        meta: &SessionMetadata,
        initial_message: Option<&Message>,
    ) -> HermesResult<(SessionMetadata, bool)> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let created = insert_session_row(&transaction, meta, true)?;
        if created && let Some(message) = initial_message {
            insert_message_in_tx(&transaction, &meta.id, message)?;
        }
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = transaction
            .query_row(&query, params![meta.id.as_str()], session_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok((stored, created))
    }

    /// Copy a session's transcript into a new root session.
    ///
    /// The source must exist. The fork preserves the source's platform,
    /// provider, model, working directory, message timestamps, and message
    /// sequence numbers, while resetting token accounting. The new session is
    /// always a root (`parent_session_id = None`) so it appears in user session
    /// pickers. An empty or whitespace-only title override falls back to
    /// `"<source title> (fork)"`; either form is sanitized and capped at 200
    /// Unicode scalar values. The stored source transcript is validated inside
    /// the copying transaction - the row cap, the 32 MiB approximate byte
    /// budget, and duplicate durable message IDs all fail closed before the
    /// forked session row is created. Display-only refused-ask rows
    /// ([`REFUSED_ASK_DISPLAY_KIND`]) are validated but not copied, so the
    /// forked transcript stays a model context.
    pub fn fork_session(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        self.fork_session_inner(source_id, title, None)
    }

    /// Copy a session using a supplied completed-history snapshot instead of its live transcript.
    ///
    /// The caller owns selecting the completed boundary before a turn starts. Snapshot insertion
    /// and new-session creation are atomic, so subsequent source-turn appends or compression cannot
    /// leak into the branch. Duplicate durable message IDs and invalid or oversized snapshots are
    /// rejected before the new session row is created. Display-only refused-ask rows
    /// ([`REFUSED_ASK_DISPLAY_KIND`]) in the snapshot are dropped, so the forked
    /// transcript stays a model context.
    pub fn fork_session_from_history(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
        history: &[Message],
    ) -> HermesResult<SessionMetadata> {
        if history.is_empty() {
            return Err(HermesError::Conflict(
                "cannot fork session before any turn has completed".to_owned(),
            ));
        }
        // The snapshot comes from a history read, which keeps display-only
        // refused-ask rows visible; the fork's transcript is a model context,
        // so those rows are dropped exactly as the stored-row copy does.
        if history.iter().any(is_refused_ask_row) {
            let model_history: Vec<Message> = history
                .iter()
                .filter(|message| !is_refused_ask_row(message))
                .cloned()
                .collect();
            if model_history.is_empty() {
                return Err(HermesError::Conflict(
                    "cannot fork session before any turn has completed".to_owned(),
                ));
            }
            return self.fork_session_inner(source_id, title, Some(&model_history));
        }
        self.fork_session_inner(source_id, title, Some(history))
    }

    fn fork_session_inner(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
        history: Option<&[Message]>,
    ) -> HermesResult<SessionMetadata> {
        if let Some(history) = history {
            validate_messages_for_storage(history)?;
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let source = transaction
            .query_row(&query, params![source_id.as_str()], session_from_row)
            .optional()
            .storage()?
            .ok_or_else(|| HermesError::NotFound(format!("session {source_id}")))?;
        // The fork's transcript is a model context, so display-only refused
        // asks are never replayed into it, and rows the source's display
        // projection hides through removal tombstones are filtered out too:
        // a fork must never resurrect a message that was taken back anywhere
        // in the source's lineage.
        let tombstoned: BTreeSet<String> = if history.is_some() {
            tombstoned_identities_on(&transaction, source_id)?
        } else {
            BTreeSet::new()
        };
        let message_count = if let Some(history) = history {
            history
                .iter()
                .filter(|message| {
                    message
                        .uid
                        .as_deref()
                        .is_none_or(|uid| !tombstoned.contains(uid))
                })
                .count()
        } else {
            validate_fork_source_rows(&transaction, source_id)?
        };
        let hidden_rows: BTreeSet<i64> = if history.is_none() {
            hidden_removed_row_ids(&transaction, source_id)?
        } else {
            BTreeSet::new()
        };
        let message_count = if history.is_none() {
            message_count.saturating_sub(hidden_rows.len())
        } else {
            message_count
        };
        let title = fork_title(&source.title, title);
        let now = OffsetDateTime::now_utc();
        let forked = SessionMetadata {
            id: SessionId::generate(),
            title,
            platform: source.platform,
            provider: source.provider,
            model: source.model,
            cwd: source.cwd,
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: if history.is_some() { 0 } else { message_count },
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        };
        insert_session_row(&transaction, &forked, false)?;
        // The fork keeps the source's platform origin (sender, chat, chat kind)
        // so sender-scoped recall still attributes it to the same sender.
        transaction
            .execute(
                "UPDATE sessions SET (user_id, chat_id, chat_type) = \
                 (SELECT user_id, chat_id, chat_type FROM sessions WHERE id = ?2) WHERE id = ?1",
                params![forked.id.as_str(), source_id.as_str()],
            )
            .storage()?;
        if let Some(history) = history {
            for message in history {
                let uid = message.uid.as_deref();
                if uid.is_some_and(|uid| tombstoned.contains(uid)) {
                    continue;
                }
                let _ = insert_message_in_tx(&transaction, &forked.id, message)?;
            }
        } else {
            // The copied transcript is a model context, so a display-only
            // refused ask is not replayed into the fork, mirroring upstream's
            // archived-row isolation on resume. History reads of the source
            // keep the row visible. Rows hidden through removal tombstones
            // are filtered the same way, so a taken-back message never
            // resurrects in the fork.
            fork_copy_source_rows(&transaction, source_id, &forked.id, &hidden_rows)?;
        }
        // `messages_fts_after_insert` indexes the copied rows atomically.
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = transaction
            .query_row(&query, params![forked.id.as_str()], session_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok(stored)
    }

    /// Replace or clear one session's validated tool pin.
    ///
    /// Returns `false` when the session does not exist. `None` clears the pin.
    pub fn set_session_tool_pin(
        &self,
        session_id: &SessionId,
        pin: Option<&ToolPin>,
    ) -> HermesResult<bool> {
        let encoded = pin.map(ToolPin::to_json).transpose()?;
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET tools = ?2 WHERE id = ?1",
                params![session_id.as_str(), encoded],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Load and validate one session's tool pin on the exact writer connection.
    pub fn get_session_tool_pin(&self, session_id: &SessionId) -> HermesResult<Option<ToolPin>> {
        let connection = self.lock()?;
        get_session_tool_pin_on(&connection, session_id)
    }

    /// Persist or clear the output schema an unfinished child session still owes.
    ///
    /// The schema is stored inside the session's frozen tool pin metadata, so
    /// it survives process restarts without changing the database schema. A
    /// missing session returns `false`; a legacy name-only pin without a
    /// snapshot is rejected because it cannot carry the contract safely.
    ///
    /// # Errors
    ///
    /// Returns a validation error for a legacy pin without snapshot metadata,
    /// and a storage error when the transaction fails.
    pub fn set_session_owed_output_schema(
        &self,
        session_id: &SessionId,
        schema: Option<&serde_json::Value>,
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let stored: Option<Option<String>> = transaction
            .query_row(
                "SELECT tools FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()
            .storage()?;
        let Some(stored) = stored else {
            return Ok(false);
        };
        let mut pin = match stored.as_deref() {
            Some(encoded) => ToolPin::from_json(encoded)?,
            None => ToolPin::Snapshot(ToolSnapshotPin {
                version: String::new(),
                tools: Vec::new(),
                delegation_backend: None,
                memory_provider_tool_names: None,
                owed_output_schema: None,
            }),
        };
        match &mut pin {
            ToolPin::Snapshot(snapshot) => {
                snapshot.owed_output_schema = schema.cloned();
            }
            ToolPin::Legacy(_) => {
                return Err(HermesError::Validation(
                    "session tool pin has no snapshot for delegated output schema".to_owned(),
                ));
            }
        }
        let encoded = pin.to_json()?;
        transaction
            .execute(
                "UPDATE sessions SET tools = ?2 WHERE id = ?1",
                params![session_id.as_str(), encoded],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Read the output schema an unfinished child session still owes, if any.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the read fails or the persisted pin is
    /// malformed.
    pub fn get_session_owed_output_schema(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<serde_json::Value>> {
        let Some(pin) = self.get_session_tool_pin(session_id)? else {
            return Ok(None);
        };
        Ok(match pin {
            ToolPin::Snapshot(snapshot) => snapshot.owed_output_schema,
            ToolPin::Legacy(_) => None,
        })
    }

    /// Look up a session by ID on the exact writer connection.
    ///
    /// Work a request starts but does not await uses this reader: it serializes
    /// with the writer, so it observes every committed token-accounting update.
    pub fn get_session(&self, id: &SessionId) -> HermesResult<Option<SessionMetadata>> {
        let connection = self.lock()?;
        get_session_on(&connection, id)
    }

    /// Look up a session for a reply to a waiting client.
    ///
    /// Takes SQLite's last committed snapshot without waiting for the writer,
    /// so an in-flight token-accounting update cannot stall the reply.
    pub fn get_session_snapshot(&self, id: &SessionId) -> HermesResult<Option<SessionMetadata>> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.get_session(id);
        };
        get_session_on(&connection, id)
    }

    /// Build the root-session recency query.
    ///
    /// Unary `+` suppresses `idx_sessions_parent` so SQLite scans
    /// `idx_sessions_updated_at` in `(updated_at DESC, id DESC)` order instead
    /// of materializing a temporary sort B-tree across every root row.
    pub(crate) fn list_sessions_query() -> String {
        format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE +parent_session_id IS NULL \
             ORDER BY updated_at DESC, id DESC LIMIT ?1 OFFSET ?2"
        )
    }

    /// List root sessions in most-recently-updated order for user-facing discovery.
    ///
    /// Delegated workers retain their own durable lineage and remain available through
    /// [`StateStore::get_session`] and [`StateStore::list_child_sessions`], but their
    /// activity never occupies a picker row or displaces a root conversation.
    ///
    /// This is the exact writer-connection reader used by write barriers and
    /// request-started work; client replies use [`StateStore::list_sessions_snapshot`].
    pub fn list_sessions(&self, limit: usize, offset: usize) -> HermesResult<Vec<SessionMetadata>> {
        let limit = bounded_list_limit(limit);
        let offset = usize_to_i64(offset)?;
        let connection = self.lock()?;
        list_sessions_on(&connection, limit, offset)
    }

    /// List root sessions for a reply to a waiting client.
    ///
    /// Reads the last committed snapshot on a query-only connection, so a
    /// writer that is still accounting tokens cannot stall the listed rows.
    pub fn list_sessions_snapshot(
        &self,
        limit: usize,
        offset: usize,
    ) -> HermesResult<Vec<SessionMetadata>> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.list_sessions(limit, offset);
        };
        let limit = bounded_list_limit(limit);
        let offset = usize_to_i64(offset)?;
        list_sessions_on(&connection, limit, offset)
    }

    /// List root sessions through a watcher-bounded read-only connection.
    ///
    /// The watcher shares one thread across every profile, so this connection
    /// uses a real SQLite busy timeout of `busy_timeout` (never the writer's
    /// multi-second default) and never falls back to the writer lock. On a
    /// WAL store the reader observes the last committed snapshot without
    /// waiting for a writer; on a rollback-journal store the same timeout
    /// bounds any SHARED-lock wait. A busy or unavailable snapshot returns an
    /// error the watcher classifies.
    pub fn list_sessions_watch_snapshot(
        &self,
        limit: usize,
        offset: usize,
        busy_timeout: std::time::Duration,
    ) -> HermesResult<Vec<SessionMetadata>> {
        let connection = self.watch_snapshot_connection(busy_timeout)?;
        let limit = bounded_list_limit(limit);
        let offset = usize_to_i64(offset)?;
        list_sessions_on(&connection, limit, offset)
    }

    /// List root sessions in most-recently-updated order, keeping only sessions
    /// `scope` admits (judged on their stored platform, sender, and chat origin
    /// columns).
    ///
    /// `None` keeps every root session; a blank scope `user_id` lists nothing
    /// (fail closed rather than widening to the whole history).
    pub fn list_sessions_scoped(
        &self,
        limit: usize,
        offset: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SessionMetadata>> {
        let limit = bounded_list_limit(limit);
        let offset = usize_to_i64(offset)?;
        let (scope_sql, scope_params) = sender_scope_predicate(scope, "sessions", 3);
        let connection = self.lock()?;
        let query = format!(
            "SELECT {SESSION_COLUMNS} FROM sessions \
             WHERE +parent_session_id IS NULL AND {scope_sql} \
             ORDER BY updated_at DESC, id DESC LIMIT ?1 OFFSET ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let mut bound: Vec<&dyn rusqlite::ToSql> = vec![&limit, &offset];
        bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
        let rows = statement
            .query_map(bound.as_slice(), session_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Record the platform origin (sender, chat, chat kind) stored for one
    /// session row, so sender-scoped recall can attribute it.
    ///
    /// Values are trimmed before comparison; a fresh row stores a blank value
    /// as unattributed (`NULL`). Once an origin column conflicts or a legacy
    /// unattributed row already has non-seed messages, that column becomes the
    /// sticky `''` sentinel and is never overwritten by a later turn. This
    /// keeps a third sender from reclaiming a transcript after a two-sender
    /// conflict. The seed system prompt alone remains claimable so a freshly
    /// created gateway session can record its first turn. Returns `false` when
    /// the session row does not exist.
    pub fn set_session_origin(&self, id: &SessionId, origin: &SessionOrigin) -> HermesResult<bool> {
        let user_id = normalized_origin_value(origin.user_id.as_deref());
        let chat_id = normalized_origin_value(origin.chat_id.as_deref());
        let chat_type = normalized_origin_value(origin.chat_type.as_deref());
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions
                 SET user_id = CASE
                     WHEN user_id = '' THEN ''
                     WHEN NULLIF(TRIM(user_id), '') IS NOT NULL
                      AND NULLIF(TRIM(user_id), '') IS NOT NULLIF(TRIM(?2), '')
                     THEN ''
                     WHEN NULLIF(TRIM(user_id), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?2
                 END,
                 chat_id = CASE
                     WHEN chat_id = '' THEN ''
                     WHEN NULLIF(TRIM(chat_id), '') IS NOT NULL
                      AND NULLIF(TRIM(chat_id), '') IS NOT NULLIF(TRIM(?3), '')
                     THEN ''
                     WHEN NULLIF(TRIM(chat_id), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?3
                 END,
                 chat_type = CASE
                     WHEN chat_type = '' THEN ''
                     WHEN NULLIF(TRIM(chat_type), '') IS NOT NULL
                      AND NULLIF(TRIM(chat_type), '') IS NOT NULLIF(TRIM(?4), '')
                     THEN ''
                     WHEN NULLIF(TRIM(chat_type), '') IS NULL
                      AND EXISTS (
                          SELECT 1 FROM messages
                          WHERE session_id = sessions.id AND role <> 'system'
                      )
                     THEN ''
                     ELSE ?4
                 END
                 WHERE id = ?1",
                params![id.as_str(), user_id, chat_id, chat_type],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(changed > 0)
    }

    /// Return the platform origin (sender, chat, chat kind) stored for one
    /// session row, or `None` when the session does not exist.
    pub fn get_session_origin(&self, id: &SessionId) -> HermesResult<Option<SessionOrigin>> {
        let connection = self.lock()?;
        get_session_origin_on(&connection, id)
    }

    /// Count every persisted session, including delegated child sessions.
    pub fn count_sessions(&self) -> HermesResult<usize> {
        let connection = self.lock()?;
        let count: i64 = connection
            .query_row("SELECT COUNT(*) FROM sessions", [], |row| row.get(0))
            .storage()?;
        count_to_usize(count)
    }

    /// List up to 10,000 direct child sessions for a parent session.
    ///
    /// Exact writer-connection reader for internal work; client roster replies
    /// use [`StateStore::list_child_sessions_snapshot`].
    pub fn list_child_sessions(&self, parent: &SessionId) -> HermesResult<Vec<SessionMetadata>> {
        let connection = self.lock()?;
        list_child_sessions_on(&connection, parent)
    }

    /// List direct child sessions for a subagent roster answering a client.
    ///
    /// Reads the last committed snapshot without waiting for in-flight token
    /// accounting, so one roster reply cannot queue behind the writer.
    pub fn list_child_sessions_snapshot(
        &self,
        parent: &SessionId,
    ) -> HermesResult<Vec<SessionMetadata>> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.list_child_sessions(parent);
        };
        list_child_sessions_on(&connection, parent)
    }

    /// The logical owner of a local session segment, or the requested id
    /// unchanged.
    ///
    /// A session list or history picker can hand a client the physical id of a
    /// compression or reset segment; the creation receipt lives on the logical
    /// owner (the row's `local-` origin `chat_id`), so a read by the segment id
    /// resolves the owner first - the mapping `session.resume` applies -
    /// instead of restoring the segment. Reads only: an unbound legacy row
    /// that is not a `local-` session stays unchanged and is never adopted.
    /// A row outside the owner's lineage that copied its `chat_id` is refused
    /// by name (a [`HermesError::NotFound`] refusal, never a storage fault).
    pub fn local_segment_owner(&self, session_id: &SessionId) -> HermesResult<SessionId> {
        let connection = self.lock()?;
        local_segment_owner_on(&connection, session_id)
    }

    /// Resolve a local session segment's logical owner from a committed
    /// snapshot.
    ///
    /// A client-facing resume can use this read without waiting for in-flight
    /// token accounting on the writer connection. In-memory stores fall back to
    /// [`StateStore::local_segment_owner`].
    pub fn local_segment_owner_snapshot(&self, session_id: &SessionId) -> HermesResult<SessionId> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.local_segment_owner(session_id);
        };
        local_segment_owner_on(&connection, session_id)
    }

    /// Commit a first-write-wins stop marker for one existing parent session.
    ///
    /// The insert, read, and turn clock clear share one immediate transaction.
    /// The clear also bumps the turn clock generation, so a lease issued
    /// before the stop can never match a replacement turn that reuses the
    /// same start value. Repeated stops keep the original reason and
    /// timestamp, and this method never changes the session's transcript
    /// revision (`updated_at`).
    pub fn stop_session(&self, id: &SessionId, reason: &str) -> HermesResult<SessionStop> {
        let reason = reason.trim();
        if reason.is_empty() {
            return Err(HermesError::Validation(
                "session stop reason must not be empty".to_owned(),
            ));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {id}")));
        }
        transaction
            .execute(
                "INSERT INTO session_stops (session_id, reason, stopped_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(session_id) DO NOTHING",
                params![id.as_str(), reason, encode_time(OffsetDateTime::now_utc())],
            )
            .storage()?;
        transaction
            .execute(
                "UPDATE sessions
                 SET turn_started_at = NULL,
                     turn_clock_generation = turn_clock_generation + 1
                 WHERE id = ?1",
                params![id.as_str()],
            )
            .storage()?;
        let stop = transaction
            .query_row(
                "SELECT session_id, reason, stopped_at FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
                session_stop_from_row,
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(stop)
    }

    /// Read the durable stop marker for a session, if one is present.
    pub fn session_stop(&self, id: &SessionId) -> HermesResult<Option<SessionStop>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT session_id, reason, stopped_at FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
                session_stop_from_row,
            )
            .optional()
            .storage()
    }

    /// Clear a stop only when an explicit new turn is admitted.
    ///
    /// Returns whether a marker was removed. Existing delegation cancellation
    /// tokens are independent of this admission reset and remain cancelled.
    /// This never restores a turn clock cleared by the stop; a new turn
    /// acquires a fresh lease instead.
    pub fn clear_session_stop(&self, id: &SessionId) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM session_stops WHERE session_id = ?1",
                params![id.as_str()],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Atomically assign a session's durable turn clock and return its lease.
    ///
    /// The requested start must be a finite non-negative epoch. The stored
    /// clock and generation are read inside the same `IMMEDIATE` transaction;
    /// an invalid persisted value fails closed as storage corruption. When the
    /// requested value is not newer than the stored clock, the store advances
    /// the clock by one microsecond so every admitted turn receives a distinct
    /// lease. Every acquire also bumps the row's turn clock generation, so a
    /// stale lease can never match a replacement turn that reuses the same
    /// start value after an idle (NULL) transition.
    pub fn set_turn_started_at(
        &self,
        session_id: &SessionId,
        requested_started_at: f64,
    ) -> HermesResult<TurnClockLease> {
        validate_turn_started_at(requested_started_at)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let current: Option<(Option<f64>, i64)> = transaction
            .query_row(
                "SELECT turn_started_at, turn_clock_generation FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| Ok((column_epoch_seconds(row, 0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        let Some((current, generation)) = current else {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        };
        let effective = match current {
            Some(current) if requested_started_at <= current => {
                let bump = current + 0.000_001;
                if !bump.is_finite() || bump <= current {
                    return Err(HermesError::Storage(
                        "turn clock increment did not advance the session start".to_owned(),
                    ));
                }
                bump
            }
            _ => requested_started_at,
        };
        let next_generation = generation
            .checked_add(1)
            .ok_or_else(|| HermesError::Storage("turn clock generation overflowed".to_owned()))?;
        let updated_at = encode_time(OffsetDateTime::now_utc());
        let changed = transaction
            .execute(
                "UPDATE sessions
                 SET turn_started_at = ?2, turn_clock_generation = ?3, updated_at = ?4
                 WHERE id = ?1",
                params![session_id.as_str(), effective, next_generation, updated_at],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(TurnClockLease {
            session_id: session_id.clone(),
            started_at: effective,
            generation: next_generation,
        })
    }

    /// Return the lease for a session whose stored clock equals `started_at`.
    ///
    /// This idempotent path performs no write. A missing row, an idle row, or
    /// a different clock returns [`HermesError::Conflict`]; an invalid
    /// persisted clock fails closed as storage corruption. The returned lease
    /// carries the row's current turn clock generation.
    pub fn adopt_turn_started_at(
        &self,
        session_id: &SessionId,
        started_at: f64,
    ) -> HermesResult<TurnClockLease> {
        let connection = self.lock()?;
        let current: Option<(Option<f64>, i64)> = connection
            .query_row(
                "SELECT turn_started_at, turn_clock_generation FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| Ok((column_epoch_seconds(row, 0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        match current {
            Some((Some(current), generation)) if same_lease_start(current, started_at) => {
                Ok(TurnClockLease {
                    session_id: session_id.clone(),
                    started_at: current,
                    generation,
                })
            }
            _ => Err(HermesError::Conflict(format!(
                "session {session_id} does not own that turn clock start"
            ))),
        }
    }

    /// Refresh recency while `lease` still owns the session's turn clock.
    ///
    /// Returns `true` only when one row changed. The compare-and-swap matches
    /// both the stored start and the lease's generation, so a stale lease is a
    /// no-op that returns `false` rather than an error, even when a replacement
    /// turn reuses the same start value.
    pub fn heartbeat_turn_clock(&self, lease: &TurnClockLease) -> HermesResult<bool> {
        let connection = self.lock()?;
        let updated_at = encode_time(OffsetDateTime::now_utc());
        let changed = connection
            .execute(
                "UPDATE sessions
                 SET updated_at = ?3
                 WHERE id = ?1
                   AND turn_started_at = ?2
                   AND turn_clock_generation = ?4",
                params![
                    lease.session_id().as_str(),
                    lease.started_at(),
                    updated_at,
                    lease.generation
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Clear a session's turn clock only while `lease` still owns it.
    ///
    /// The compare-and-swap matches both the stored start and the lease's
    /// generation and returns `true` only when one row changed; the clear also
    /// bumps the generation, so even a replayed clear cannot collide with a
    /// replacement turn. A stale lease cannot clear a replacement turn's clock
    /// and returns `false`, even when that replacement reuses the same start
    /// value after an idle (NULL) transition.
    pub fn clear_turn_started_at(&self, lease: &TurnClockLease) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions
                 SET turn_started_at = NULL,
                     turn_clock_generation = turn_clock_generation + 1
                 WHERE id = ?1
                   AND turn_started_at = ?2
                   AND turn_clock_generation = ?3",
                params![
                    lease.session_id().as_str(),
                    lease.started_at(),
                    lease.generation
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Read a session's stored turn clock without applying the active window.
    pub fn session_turn_started_at(&self, session_id: &SessionId) -> HermesResult<Option<f64>> {
        let connection = self.lock()?;
        let current: Option<Option<f64>> = connection
            .query_row(
                "SELECT turn_started_at FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |row| column_epoch_seconds(row, 0),
            )
            .optional()
            .storage()?;
        Ok(current.flatten())
    }

    /// Create a compression-continuation child that carries the parent's turn clock.
    ///
    /// Compaction now always runs in place and no longer publishes continuation
    /// sessions. This remains `pub` for legacy fixtures, mixed-version migration
    /// tests, and API compatibility.
    ///
    /// The parent must currently own `lease` (start value and generation) and
    /// be ending for `compression`. One `IMMEDIATE` transaction verifies the
    /// parent clock, records the parent's `compression` stop marker when
    /// absent, rejects a parent already stopped for another reason, clears the
    /// parent clock while bumping its generation, and inserts `child` with the
    /// parent's start value at a fresh lease generation of 1. The inserted
    /// child carries the `compression` lineage kind in its own single `INSERT`
    /// inside the same transaction, so a sibling that merely inherits the
    /// parent's platform label can never be mistaken for it. Returns the
    /// stored child metadata. A missing parent returns
    /// [`HermesError::NotFound`]; a stale lease or conflicting stop reason
    /// returns [`HermesError::Conflict`] and inserts nothing.
    pub fn create_compression_continuation(
        &self,
        parent_id: &SessionId,
        lease: &TurnClockLease,
        child: &SessionMetadata,
    ) -> HermesResult<SessionMetadata> {
        if lease.session_id() != parent_id {
            return Err(HermesError::Conflict(
                "turn clock lease does not belong to the parent session".to_owned(),
            ));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let current: Option<(Option<f64>, i64)> = transaction
            .query_row(
                "SELECT turn_started_at, turn_clock_generation FROM sessions WHERE id = ?1",
                params![parent_id.as_str()],
                |row| Ok((column_epoch_seconds(row, 0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        let Some((current, parent_generation)) = current else {
            return Err(HermesError::NotFound(format!("session {parent_id}")));
        };
        let Some(current) = current else {
            return Err(HermesError::Conflict(format!(
                "session {parent_id} has no active turn clock to continue"
            )));
        };
        if !same_lease_start(current, lease.started_at()) || parent_generation != lease.generation {
            return Err(HermesError::Conflict(format!(
                "session {parent_id} turn clock changed before the continuation"
            )));
        }
        let existing_reason: Option<String> = transaction
            .query_row(
                "SELECT reason FROM session_stops WHERE session_id = ?1",
                params![parent_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        match existing_reason.as_deref() {
            Some("compression") => {}
            Some(_) => {
                return Err(HermesError::Conflict(format!(
                    "session {parent_id} ended for a different reason"
                )));
            }
            None => {
                transaction
                    .execute(
                        "INSERT INTO session_stops (session_id, reason, stopped_at)
                         VALUES (?1, ?2, ?3)
                         ON CONFLICT(session_id) DO NOTHING",
                        params![
                            parent_id.as_str(),
                            "compression",
                            encode_time(OffsetDateTime::now_utc())
                        ],
                    )
                    .storage()?;
            }
        }
        let cleared = transaction
            .execute(
                "UPDATE sessions
                 SET turn_started_at = NULL,
                     turn_clock_generation = turn_clock_generation + 1
                 WHERE id = ?1
                   AND turn_started_at = ?2
                   AND turn_clock_generation = ?3",
                params![parent_id.as_str(), current, lease.generation],
            )
            .storage()?;
        if cleared == 0 {
            return Err(HermesError::Conflict(format!(
                "session {parent_id} turn clock changed before the continuation"
            )));
        }
        let mut continuation = child.clone();
        continuation.parent_session_id = Some(parent_id.clone());
        continuation.turn_started_at = Some(current);
        // The continuation child is the one lineage the verdict must trust:
        // the single INSERT carries the `compression` kind with the row
        // itself, so no unmarked window exists and a sibling that merely
        // inherits the parent's platform label can never be mistaken for it
        // once the parent's compression stop commits.
        insert_session_row_with_lineage_kind(
            &transaction,
            &continuation,
            false,
            Some("compression"),
        )?;
        // The child opens its own lease generation at 1: the inherited start
        // value is the parent's past, and the child's ownership epochs begin
        // fresh on its own row.
        transaction
            .execute(
                "UPDATE sessions
                 SET turn_clock_generation = 1
                 WHERE id = ?1",
                params![continuation.id.as_str()],
            )
            .storage()?;
        let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
        let stored = transaction
            .query_row(&query, params![continuation.id.as_str()], session_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok(stored)
    }

    /// Persist one session's durable lineage kind.
    ///
    /// The kind is trimmed and lowercased before it is stored, and a kind
    /// that is empty after trimming is [`HermesError::Validation`].
    /// `compression` marks a real compression continuation and any other kind
    /// marks an explicit fork child, so the continuation verdict can never be
    /// fooled by a child that merely inherits its parent's platform label.
    /// Returns whether the session row existed and was updated.
    pub fn set_session_lineage_kind(
        &self,
        id: &SessionId,
        lineage_kind: &str,
    ) -> HermesResult<bool> {
        let lineage_kind = lineage_kind.trim().to_lowercase();
        if lineage_kind.is_empty() {
            return Err(HermesError::Validation(
                "session lineage kind must not be empty".to_owned(),
            ));
        }
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET lineage_kind = ?1 WHERE id = ?2",
                params![lineage_kind, id.as_str()],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Return whether `id` has a durable `compression` stop marker.
    ///
    /// Stop reasons are trimmed before comparison. A missing or open session
    /// returns `false`.
    pub fn is_session_stopped_by_compression(&self, id: &SessionId) -> HermesResult<bool> {
        let connection = self.lock()?;
        is_session_stopped_by_compression_on(&connection, id)
    }

    /// Return whether `id` directly continues a session ended by compression.
    ///
    /// The child's stored `parent_session_id` names the segment the session
    /// continued. The answer is `true` only when the child's durable lineage
    /// kind is `compression` (or, for a legacy row without one, the child is
    /// not an explicit fork/branch/reset/delegate/tool child by platform
    /// label: `EXPLICIT_FORK_CHILD_PLATFORM_SQL`), the link is non-empty and
    /// not the session's own id (a self-parent cycle fails closed), the link
    /// names an existing parent row, and that parent's durable stop reason
    /// trims to `compression`. A root session, an empty or missing parent
    /// link, a missing parent row, a delegate/branch/reset sibling under a
    /// compression-stopped parent, or a parent stopped for any other reason
    /// (a fork, reset, or delegation stop) all answer `false`.
    pub fn is_compression_continuation_child(&self, session_id: &SessionId) -> HermesResult<bool> {
        let connection = self.lock()?;
        is_compression_continuation_child_on(&connection, session_id)
    }

    /// Snapshot reader for [`StateStore::is_compression_continuation_child`].
    ///
    /// Takes SQLite's last committed snapshot without waiting for the writer,
    /// mirroring [`StateStore::get_session_snapshot`]; in-memory stores have no
    /// second connection and fall back to the writer.
    pub fn is_compression_continuation_child_snapshot(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<bool> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.is_compression_continuation_child(session_id);
        };
        is_compression_continuation_child_on(&connection, session_id)
    }

    /// Read one session together with its compression-continuation status on
    /// the exact writer connection.
    ///
    /// The session row and the parent/stop continuation reads share one
    /// deferred read transaction, so both halves always describe the same
    /// commit. Returns `None` only when the session row does not exist.
    pub fn get_session_with_continuation(
        &self,
        id: &SessionId,
    ) -> HermesResult<Option<(SessionMetadata, bool)>> {
        let mut connection = self.lock()?;
        session_with_continuation_on(&mut connection, id)
    }

    /// Snapshot reader for [`StateStore::get_session_with_continuation`].
    ///
    /// Opens one snapshot connection and reads the session row and the
    /// parent/stop continuation verdict inside one deferred read transaction
    /// on that connection, so a writer cannot commit between the two reads
    /// and hand back a session from one commit with a verdict from another.
    /// In-memory stores have no second connection and fall back to the writer.
    pub fn get_session_with_continuation_snapshot(
        &self,
        id: &SessionId,
    ) -> HermesResult<Option<(SessionMetadata, bool)>> {
        let Some(mut connection) = self.snapshot_connection()? else {
            return self.get_session_with_continuation(id);
        };
        session_with_continuation_on(&mut connection, id)
    }

    /// Return the terminal non-worker continuation of a compression-stopped session.
    ///
    /// One deferred read transaction gives every hop the same snapshot. Each hop
    /// prefers a compression-stopped child, then an open child, then any other
    /// stopped child, breaking ties by recency and row identity. Cycles and walks
    /// that reach [`MAX_SESSION_LINEAGE_IDS`] fail closed with a storage error.
    pub fn compression_continuation_tip(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<SessionId>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .storage()?;
        let mut seen = BTreeSet::from([session_id.as_str().to_owned()]);
        let mut current = session_id.as_str().to_owned();
        let mut continued = false;
        while seen.len() < MAX_SESSION_LINEAGE_IDS {
            let child: Option<String> = transaction
                .query_row(
                    "SELECT child.id
                     FROM sessions parent
                     JOIN session_stops parent_stop
                       ON parent_stop.session_id = parent.id
                      AND TRIM(parent_stop.reason, ' ' || char(9) || char(10) || char(13)) = 'compression'
                     JOIN sessions child
                       ON child.parent_session_id = parent.id
                     LEFT JOIN session_stops child_stop
                       ON child_stop.session_id = child.id
                     WHERE parent.id = ?1
                       AND LOWER(TRIM(child.platform, ' ' || char(9) || char(10) || char(13)))
                           NOT IN ('tool', 'subagent', 'kanban', 'oneshot')
                     ORDER BY
                       CASE
                         WHEN TRIM(COALESCE(child_stop.reason, ''), ' ' || char(9) || char(10) || char(13)) = 'compression' THEN 0
                         WHEN child_stop.session_id IS NULL THEN 1
                         ELSE 2
                       END ASC,
                       child.updated_at DESC,
                       child.created_at DESC,
                       child.rowid DESC
                     LIMIT 1",
                    params![current],
                    |row| row.get(0),
                )
                .optional()
                .storage()?;
            let Some(child) = child else {
                return Ok(continued.then_some(SessionId(current)));
            };
            let child = child.trim();
            if child.is_empty() {
                return Ok(continued.then_some(SessionId(current)));
            }
            if !seen.insert(child.to_owned()) {
                return Err(HermesError::Storage(
                    "compression continuation lineage contains a cycle".to_owned(),
                ));
            }
            continued = true;
            current.clear();
            current.push_str(child);
        }
        Err(HermesError::Storage(
            "compression continuation lineage exceeds the stored lineage limit".to_owned(),
        ))
    }

    /// A cheap fingerprint of what a live or display read of `session_id`
    /// loads.
    ///
    /// Appends, rewinds, undos, compactions, and size-changing in-place
    /// rewrites move it, so a payload derived from the transcript can be reused
    /// while it holds. Same-size in-place rewrites can leave it unchanged.
    /// With `include_lineage`, the fingerprint covers the session's
    /// compression ancestors; a `Display` view also counts the
    /// compaction-archived rows such a page still shows, which is what the
    /// Library extracts its items from.
    ///
    /// # Errors
    ///
    /// Returns storage errors while reading the lineage or counting rows.
    pub fn conversation_revision(
        &self,
        session_id: &SessionId,
        view: TranscriptView,
        include_lineage: bool,
    ) -> HermesResult<ConversationRevision> {
        let connection = self.lock()?;
        conversation_revision_on(&connection, session_id, view, include_lineage)
    }

    /// How each session's newest settled turn reads, shaped as a preview, in
    /// one read.
    ///
    /// The finished reply (never a row that calls tools, which a last-replies
    /// read does show), or, when a failed or safety-refused turn is newer, the
    /// notice the transcript shows for it (never its error detail). Until the
    /// session's own segment has either, its nearest compression ancestor's
    /// stands. Ids with neither are absent.
    ///
    /// # Errors
    ///
    /// Returns storage errors while reading the rows.
    pub fn latest_outcomes(
        &self,
        session_ids: &[SessionId],
    ) -> HermesResult<HashMap<SessionId, String>> {
        let connection = self.lock()?;
        latest_outcomes_on(&connection, session_ids)
    }

    /// Reopen a compression-stopped session only when no continuation owns it.
    ///
    /// The stop check, non-worker child check, expired-lease reclamation, and
    /// stop removal share one immediate transaction. Returns `true` only after
    /// removing the compression stop. Any non-worker child, including an empty
    /// one, or a live compression lease leaves the session closed and returns
    /// `false`.
    pub fn reopen_orphaned_compression_session(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        if !is_session_stopped_by_compression_on(&transaction, session_id)? {
            return Ok(false);
        }
        let has_continuation: bool = transaction
            .query_row(
                "SELECT EXISTS(
                     SELECT 1
                     FROM sessions
                     WHERE parent_session_id = ?1
                       AND LOWER(TRIM(platform, ' ' || char(9) || char(10) || char(13)))
                           NOT IN ('tool', 'subagent', 'kanban', 'oneshot')
                 )",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if has_continuation {
            return Ok(false);
        }

        let now_ms = wall_unix_millis(OffsetDateTime::now_utc())?;
        let lease: Option<(String, i64)> = transaction
            .query_row(
                "SELECT holder, expires_at FROM session_compression_locks WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        if let Some((holder, expires_at)) = lease {
            if expires_at > now_ms {
                return Ok(false);
            }
            let reclaimed = transaction
                .execute(
                    "DELETE FROM session_compression_locks
                     WHERE session_id = ?1 AND holder = ?2 AND expires_at = ?3",
                    params![session_id.as_str(), holder, expires_at],
                )
                .storage()?;
            if reclaimed != 1 {
                return Ok(false);
            }
        }

        let deleted = transaction
            .execute(
                "DELETE FROM session_stops
                 WHERE session_id = ?1
                   AND TRIM(reason, ' ' || char(9) || char(10) || char(13)) = 'compression'",
                params![session_id.as_str()],
            )
            .storage()?;
        if deleted != 1 {
            return Ok(false);
        }
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Rename a session on the user's behalf, returning `false` when no matching session exists.
    ///
    /// The write records `user` provenance so automatic titling can never
    /// replace a name the user typed. A hidden canonical `Bot Chat` refuses the
    /// rename because its exact name is its identity.
    pub fn rename_session(&self, id: &SessionId, title: &str) -> HermesResult<bool> {
        self.set_user_title(id, title)
    }

    /// Mark or clear a session's hidden flag.
    ///
    /// Hidden canonical `Bot Chat` rows keep their exact title against every
    /// automatic or user write; visible rows merely named `Bot Chat` remain
    /// ordinary renameable sessions.
    pub fn set_session_hidden(&self, id: &SessionId, hidden: bool) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET hidden = ?2 WHERE id = ?1",
                params![id.as_str(), i64::from(hidden)],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Return a session's hidden flag, or `Ok(None)` when no row exists.
    pub fn session_hidden(&self, id: &SessionId) -> HermesResult<Option<bool>> {
        let connection = self.lock()?;
        let hidden: Option<i64> = connection
            .query_row(
                "SELECT hidden FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        Ok(hidden.map(|value| value != 0))
    }

    /// Return a session's stored title, or `Ok(None)` when no row exists.
    ///
    /// An empty string is the stored "untitled" state; a storage read failure
    /// is returned as an error rather than collapsed into `None`.
    pub fn get_title(&self, id: &SessionId) -> HermesResult<Option<String>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT title FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .storage()
    }

    /// Return a session's stored title provenance, or `Ok(None)` when the
    /// session is missing, untitled, or carries a legacy NULL source.
    pub fn get_title_source(&self, id: &SessionId) -> HermesResult<Option<TitleSource>> {
        let connection = self.lock()?;
        let row: Option<(String, Option<String>)> = connection
            .query_row(
                "SELECT title, title_source FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        let Some((title, source)) = row else {
            return Ok(None);
        };
        if title.trim().is_empty() {
            return Ok(None);
        }
        Ok(source.as_deref().and_then(TitleSource::parse))
    }

    /// Return the next unique title in a lineage (`Name` -> `Name #2`).
    ///
    /// Any existing ` #N` suffix is stripped first, then the highest number
    /// already held by a matching session is incremented. The unnumbered
    /// original counts as `#1`.
    pub fn next_title_in_lineage(&self, base_title: &str) -> HermesResult<String> {
        let connection = self.lock()?;
        next_title_in_lineage_on(&connection, base_title)
    }

    /// Write an automatic session title under `derived < llm < user` provenance.
    ///
    /// A non-empty `derived` title lands over an untitled row or another
    /// `derived` title. An `llm` title lands over an untitled row or a
    /// `derived` title, and never over an existing `llm` or user title. A
    /// non-empty legacy title ranks like a user title so it is never replaced.
    /// A unique-title collision resolves to the lineage's next `#N` suffix.
    /// Returns the stored title when the write landed, or `None` when a
    /// higher-authority title held the row or no session matched.
    pub fn set_auto_title(
        &self,
        id: &SessionId,
        title: &str,
        source: TitleSource,
    ) -> HermesResult<Option<String>> {
        if source == TitleSource::User {
            return Err(HermesError::Validation(
                "invalid automatic title source: user".to_owned(),
            ));
        }
        let Some(cleaned) = sanitize_session_title(title) else {
            return Ok(None);
        };
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let stored = set_title_in_transaction(&transaction, id, &cleaned, source)?;
        transaction.commit().storage()?;
        Ok(stored)
    }

    /// Write a user-authored title through the same compare-and-swap path.
    ///
    /// An empty or whitespace-only value clears the title to the untitled
    /// state and removes its provenance. A non-empty value always wins over
    /// automatic titles and records `user` provenance.
    pub fn set_user_title(&self, id: &SessionId, title: &str) -> HermesResult<bool> {
        let cleaned = sanitize_session_title(title);
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let Some(cleaned) = cleaned else {
            let current: Option<(String, Option<String>, i64)> = transaction
                .query_row(
                    "SELECT title, title_source, hidden FROM sessions WHERE id = ?1",
                    params![id.as_str()],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()
                .storage()?;
            let Some((current_title, current_source, hidden)) = current else {
                return Ok(false);
            };
            let _ = reject_hidden_canonical_bot_chat_rename(
                &current_title,
                hidden != 0,
                "",
                TitleSource::User,
            )?;
            let updated_at = encode_time(OffsetDateTime::now_utc());
            let changed = transaction
                .execute(
                    "UPDATE sessions SET title = '', title_source = NULL, updated_at = ?1 \
                     WHERE id = ?2 AND title IS ?3 AND title_source IS ?4",
                    params![
                        updated_at,
                        id.as_str(),
                        current_title.as_str(),
                        current_source.as_deref()
                    ],
                )
                .storage()?;
            transaction.commit().storage()?;
            return Ok(changed == 1);
        };
        let stored = set_title_in_transaction(&transaction, id, &cleaned, TitleSource::User)?;
        transaction.commit().storage()?;
        Ok(stored.is_some())
    }

    /// Add a token-usage delta to an existing session's counters.
    ///
    /// Returns `false` without inserting a row when the session is missing or
    /// was deleted concurrently.
    pub fn add_existing_session_usage(
        &self,
        id: &SessionId,
        delta: TokenUsage,
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let current: Option<TokenUsage> = transaction
            .query_row(
                "SELECT input_tokens, output_tokens, cache_read_tokens, \
                 cache_write_tokens, reasoning_tokens FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| {
                    Ok(TokenUsage {
                        input_tokens: column_u64(row, 0)?,
                        output_tokens: column_u64(row, 1)?,
                        cache_read_tokens: column_u64(row, 2)?,
                        cache_write_tokens: column_u64(row, 3)?,
                        reasoning_tokens: column_u64(row, 4)?,
                    })
                },
            )
            .optional()
            .storage()?;
        let Some(mut cumulative) = current else {
            return Ok(false);
        };
        cumulative.add_assign(delta);
        transaction
            .execute(
                "UPDATE sessions SET input_tokens = ?2, output_tokens = ?3, \
                 cache_read_tokens = ?4, cache_write_tokens = ?5, reasoning_tokens = ?6 \
                 WHERE id = ?1",
                params![
                    id.as_str(),
                    u64_to_i64(cumulative.input_tokens)?,
                    u64_to_i64(cumulative.output_tokens)?,
                    u64_to_i64(cumulative.cache_read_tokens)?,
                    u64_to_i64(cumulative.cache_write_tokens)?,
                    u64_to_i64(cumulative.reasoning_tokens)?,
                ],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Add a token-usage delta and refresh the stored message count atomically.
    ///
    /// The token columns increment in SQL rather than being overwritten from a
    /// caller's snapshot, so concurrent title-call usage written during the
    /// turn is preserved. Returns `false` without inserting a row when the
    /// session is missing or was deleted concurrently.
    pub fn add_session_usage(
        &self,
        id: &SessionId,
        delta: TokenUsage,
        message_count: usize,
    ) -> HermesResult<bool> {
        let input_tokens = u64_to_i64(delta.input_tokens)?;
        let output_tokens = u64_to_i64(delta.output_tokens)?;
        let cache_read_tokens = u64_to_i64(delta.cache_read_tokens)?;
        let cache_write_tokens = u64_to_i64(delta.cache_write_tokens)?;
        let reasoning_tokens = u64_to_i64(delta.reasoning_tokens)?;
        let message_count = usize_to_i64(message_count)?;
        let updated_at = encode_time(OffsetDateTime::now_utc());
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET input_tokens = input_tokens + ?2, \
                 output_tokens = output_tokens + ?3, \
                 cache_read_tokens = cache_read_tokens + ?4, \
                 cache_write_tokens = cache_write_tokens + ?5, \
                 reasoning_tokens = reasoning_tokens + ?6, \
                 message_count = ?7, updated_at = ?8 WHERE id = ?1",
                params![
                    id.as_str(),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    message_count,
                    updated_at,
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Name a voice-only chat at `derived` authority without replacing a name
    /// it already has.
    ///
    /// A chat that already carries any non-empty name keeps it. An untitled
    /// chat takes `title` (or the lineage's next `#N` when that name is held)
    /// and returns `true`; refused or missing rows return `false`.
    pub fn set_voice_chat_title(&self, id: &SessionId, title: &str) -> HermesResult<bool> {
        let Some(cleaned) = sanitize_session_title(title) else {
            return Ok(false);
        };
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let current: Option<(String, Option<String>)> = transaction
            .query_row(
                "SELECT title, title_source FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        let Some((current_title, _)) = current else {
            return Ok(false);
        };
        if !current_title.trim().is_empty() {
            return Ok(false);
        }
        let stored = set_title_in_transaction(&transaction, id, &cleaned, TitleSource::Derived)?;
        transaction.commit().storage()?;
        Ok(stored.is_some())
    }

    /// Replace a session's cumulative token usage and message count, creating
    /// a missing row from a fallback placeholder.
    ///
    /// The fallback seed uses `"unknown"` as the platform and empty provider,
    /// model, and working-directory metadata. Callers that already hold session
    /// metadata should use [`StateStore::update_session_usage_with_seed`] for
    /// first-writer atomic creation, or
    /// [`StateStore::update_existing_session_usage`] when an update must not
    /// resurrect a deleted row.
    pub fn update_session_usage(
        &self,
        id: &SessionId,
        usage: TokenUsage,
        message_count: usize,
    ) -> HermesResult<()> {
        let now = OffsetDateTime::now_utc();
        let placeholder = SessionMetadata {
            id: id.clone(),
            title: format!("Session {id}"),
            platform: "unknown".to_owned(),
            provider: String::new(),
            model: String::new(),
            cwd: String::new(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        };
        self.update_session_usage_with_seed(&placeholder, usage, message_count)
    }

    /// Replace cumulative usage, atomically creating a missing session from
    /// its real metadata seed when the first writer has not created it yet.
    ///
    /// The seed supplies the title, platform, provider, model, working
    /// directory, parent, and creation time. Creation and the counter update
    /// share one `IMMEDIATE` transaction, so a failed counter write rolls back
    /// the new row and a successful call commits once.
    pub fn update_session_usage_with_seed(
        &self,
        seed: &SessionMetadata,
        usage: TokenUsage,
        message_count: usize,
    ) -> HermesResult<()> {
        let input_tokens = u64_to_i64(usage.input_tokens)?;
        let output_tokens = u64_to_i64(usage.output_tokens)?;
        let cache_read_tokens = u64_to_i64(usage.cache_read_tokens)?;
        let cache_write_tokens = u64_to_i64(usage.cache_write_tokens)?;
        let reasoning_tokens = u64_to_i64(usage.reasoning_tokens)?;
        let message_count = usize_to_i64(message_count)?;
        let updated_at = encode_time(OffsetDateTime::now_utc());
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        insert_session_row(&transaction, seed, true)?;
        transaction
            .execute(
                "UPDATE sessions SET input_tokens = ?2, output_tokens = ?3, \
                 cache_read_tokens = ?4, cache_write_tokens = ?5, reasoning_tokens = ?6, \
                 message_count = ?7, updated_at = ?8 WHERE id = ?1",
                params![
                    seed.id.as_str(),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    message_count,
                    updated_at,
                ],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(())
    }

    /// Replace cumulative usage only for an existing session.
    ///
    /// Returns `false` without inserting a row when the session is missing or
    /// was deleted concurrently.
    pub fn update_existing_session_usage(
        &self,
        id: &SessionId,
        usage: TokenUsage,
        message_count: usize,
    ) -> HermesResult<bool> {
        let input_tokens = u64_to_i64(usage.input_tokens)?;
        let output_tokens = u64_to_i64(usage.output_tokens)?;
        let cache_read_tokens = u64_to_i64(usage.cache_read_tokens)?;
        let cache_write_tokens = u64_to_i64(usage.cache_write_tokens)?;
        let reasoning_tokens = u64_to_i64(usage.reasoning_tokens)?;
        let message_count = usize_to_i64(message_count)?;
        let updated_at = encode_time(OffsetDateTime::now_utc());
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "UPDATE sessions SET input_tokens = ?2, output_tokens = ?3, \
                 cache_read_tokens = ?4, cache_write_tokens = ?5, reasoning_tokens = ?6, \
                 message_count = ?7, updated_at = ?8 WHERE id = ?1",
                params![
                    id.as_str(),
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    message_count,
                    updated_at,
                ],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Read and decode the provider-usage anchor stored for a session.
    ///
    /// Missing sessions and null anchors both read as `None`. Malformed stored
    /// JSON is a storage error so the agent can explicitly fail closed to an
    /// unanchored reading instead of trusting partial state.
    pub fn session_usage_anchor(&self, id: &SessionId) -> HermesResult<Option<serde_json::Value>> {
        let connection = self.lock()?;
        let stored = connection
            .query_row(
                "SELECT usage_anchor FROM sessions WHERE id = ?1",
                params![id.as_str()],
                |row| row.get::<_, Option<String>>(0),
            )
            .optional()
            .storage()?
            .flatten();
        stored
            .map(|raw| {
                serde_json::from_str(&raw).map_err(|_| {
                    HermesError::Storage("session usage anchor contains malformed JSON".to_owned())
                })
            })
            .transpose()
    }

    /// Persist or clear a session's provider-usage anchor in one statement.
    ///
    /// A route is supplied only beside a fresh provider reading. Repricing and
    /// clearing pass no route, preserving the provider and model that produced
    /// the stored reading even after a runtime fallback.
    pub fn persist_usage_anchor(
        &self,
        id: &SessionId,
        anchor: Option<&serde_json::Value>,
        route: Option<(&str, &str)>,
    ) -> HermesResult<()> {
        let encoded = anchor
            .map(serde_json::to_string)
            .transpose()
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        let connection = self.lock()?;
        let changed = match route {
            Some((provider, model)) => connection.execute(
                "UPDATE sessions SET usage_anchor = ?2, provider = ?3, model = ?4 \
                 WHERE id = ?1",
                params![id.as_str(), encoded, provider, model],
            ),
            None => connection.execute(
                "UPDATE sessions SET usage_anchor = ?2 WHERE id = ?1",
                params![id.as_str(), encoded],
            ),
        }
        .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {id}")));
        }
        Ok(())
    }

    /// Delete a session and all cascaded messages, FTS rows, and compressions.
    ///
    /// Session-scoped detached-result dedupe rows are removed in the same
    /// immediate transaction so replaying a deleted session's key cannot return
    /// a duplicate against an orphaned row. Webhook dedupe rows remain, but
    /// their cached replies are cleared so deletion is also a privacy boundary.
    pub fn delete_session(&self, id: &SessionId) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        transaction
            .execute(
                "DELETE FROM detached_results WHERE session_id = ?1",
                params![id.as_str()],
            )
            .storage()?;
        transaction
            .execute(
                "UPDATE webhook_events SET reply_json = NULL WHERE destination = ?1",
                params![id.as_str()],
            )
            .storage()?;
        let changed = transaction
            .execute("DELETE FROM sessions WHERE id = ?1", params![id.as_str()])
            .storage()?;
        transaction.commit().storage()?;
        Ok(changed > 0)
    }

    /// Delete every message whose one-based sequence number exceeds
    /// `keep_through_seq`.
    ///
    /// Transcripts are one-based (`seq = 1` is the first message), so a value
    /// of `0` clears the transcript and any negative value is rejected with
    /// [`HermesError::Validation`]. The session's FTS rows, `message_count`,
    /// and `updated_at` are synchronized in the same immediate transaction.
    /// Returns the number of deleted message rows.
    pub fn delete_messages_after(
        &self,
        session_id: &SessionId,
        keep_through_seq: i64,
    ) -> HermesResult<usize> {
        if keep_through_seq < 0 {
            return Err(HermesError::Validation(
                "keep_through_seq must be non-negative; use 0 to clear the transcript".to_owned(),
            ));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        // Record the identities the rewind is about to remove, so display
        // reads can keep resolving which live lookalikes stay hidden, and
        // delete matching archived copies so a pruned tombstone cannot revive
        // them later.
        let removed_seq = keep_through_seq.saturating_add(1);
        let removed_rows = snapshot_removed_rows_with_ids(&transaction, session_id, removed_seq)?;
        let removed_at = wall_unix_millis(OffsetDateTime::now_utc())?;
        let takeback_seq = next_removed_identity_takeback_seq(&transaction, session_id)?;
        write_removed_identity_rows(
            &transaction,
            session_id,
            &removed_rows,
            removed_at,
            takeback_seq,
        )?;
        delete_matching_archived_copies(&transaction, session_id, &removed_rows, None)?;
        let deleted = transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND seq > ?2",
                params![session_id.as_str(), keep_through_seq],
            )
            .storage()?;
        if deleted == 0 {
            return Ok(0);
        }
        // `messages_fts_after_delete` removes deleted rows from `messages_fts` atomically.
        let remaining: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![
                    session_id.as_str(),
                    remaining,
                    encode_time(OffsetDateTime::now_utc()),
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(deleted)
    }

    /// Return `(row_id, role, message_uid)` for one session's transcript,
    /// oldest first, bounded by the full-transcript row and byte budgets.
    ///
    /// The direct-submit truncation path uses row ids as exact cut anchors
    /// without loading message bodies.
    pub fn transcript_row_headers(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Vec<(i64, String, String)>> {
        let connection = self.lock()?;
        let cap = usize_to_i64(MAX_LOAD_MESSAGES_ROWS.saturating_add(1))?;
        let mut statement = connection
            .prepare(
                "SELECT id, role, COALESCE(message_uid, '') FROM messages \
                 WHERE session_id = ?1 ORDER BY seq ASC, id ASC LIMIT ?2",
            )
            .storage()?;
        let rows = statement
            .query_map(params![session_id.as_str(), cap], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .storage()?;
        let mut headers = Vec::new();
        for row in rows {
            if headers.len() >= MAX_LOAD_MESSAGES_ROWS {
                return Err(HermesError::Storage(
                    "transcript header scan exceeds the maximum transcript row budget".to_owned(),
                ));
            }
            headers.push(row.storage()?);
        }
        Ok(headers)
    }

    /// Delete the named transcript row and everything after it in transcript
    /// order, returning the number of removed rows.
    ///
    /// Used by a confirmed direct `prompt.submit` history cut (edit or
    /// regenerate), which removes the named anchor and later rows exactly as a
    /// rewind does while keeping the transcript sequence bookkeeping intact.
    pub fn delete_messages_from_row_id(
        &self,
        session_id: &SessionId,
        row_id: i64,
    ) -> HermesResult<usize> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        let target_seq: Option<i64> = transaction
            .query_row(
                "SELECT seq FROM messages WHERE session_id = ?1 AND id = ?2",
                params![session_id.as_str(), row_id],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        let Some(target_seq) = target_seq else {
            return Ok(0);
        };
        let removed_rows = snapshot_removed_rows_with_ids(&transaction, session_id, target_seq)?;
        let removed_at = wall_unix_millis(OffsetDateTime::now_utc())?;
        let takeback_seq = next_removed_identity_takeback_seq(&transaction, session_id)?;
        write_removed_identity_rows(
            &transaction,
            session_id,
            &removed_rows,
            removed_at,
            takeback_seq,
        )?;
        delete_matching_archived_copies(&transaction, session_id, &removed_rows, None)?;
        let deleted = transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND seq >= ?2",
                params![session_id.as_str(), target_seq],
            )
            .storage()?;
        if deleted == 0 {
            return Ok(0);
        }
        let remaining: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![
                    session_id.as_str(),
                    remaining,
                    encode_time(OffsetDateTime::now_utc()),
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(deleted)
    }

    /// Delete the single transcript row carrying `message_uid`, returning
    /// whether a row was removed.
    ///
    /// The session's FTS rows, `message_count`, and `updated_at` are
    /// synchronized in the same immediate transaction, so the stored transcript
    /// stays identical to the live one when an interrupted turn takes back the
    /// row a not-yet-dispatched steering drain became. The row is expected to be
    /// a display-only user row; removing an assistant row that issued tool calls
    /// leaves their results to the next turn's pairing repair.
    pub fn delete_message_by_uid(
        &self,
        session_id: &SessionId,
        message_uid: &str,
    ) -> HermesResult<bool> {
        if message_uid.is_empty() {
            return Err(HermesError::Validation(
                "message_uid must not be empty".to_owned(),
            ));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let live_rows = snapshot_removed_rows_by_uid(&transaction, session_id, message_uid)?;
        let archived_deleted = delete_matching_archived_copies(
            &transaction,
            session_id,
            &live_rows,
            Some(message_uid),
        )?;
        if live_rows.is_empty() && archived_deleted.is_empty() {
            return Ok(false);
        }
        let tombstone_rows: Vec<(i64, RemovedMessageRow)> = if live_rows.is_empty() {
            archived_deleted
                .iter()
                .map(archived_row_as_removed)
                .collect()
        } else {
            live_rows
        };
        let removed_at = wall_unix_millis(OffsetDateTime::now_utc())?;
        let takeback_seq = next_removed_identity_takeback_seq(&transaction, session_id)?;
        write_removed_identity_rows(
            &transaction,
            session_id,
            &tombstone_rows,
            removed_at,
            takeback_seq,
        )?;
        let deleted = transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND message_uid = ?2",
                params![session_id.as_str(), message_uid],
            )
            .storage()?;
        if deleted > 0 {
            // `messages_fts_after_delete` removes the deleted row from `messages_fts` atomically.
            let remaining: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                    params![session_id.as_str()],
                    |row| row.get(0),
                )
                .storage()?;
            let changed = transaction
                .execute(
                    "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                    params![
                        session_id.as_str(),
                        remaining,
                        encode_time(OffsetDateTime::now_utc()),
                    ],
                )
                .storage()?;
            if changed == 0 {
                return Err(HermesError::NotFound(format!("session {session_id}")));
            }
        }
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Take back the last real user turn and the exchange that followed it.
    ///
    /// The newest user row that is not machinery, a steering correction, or a
    /// refused-ask display row is the retry target. Every row at or after that
    /// row's sequence is removed in one immediate transaction, so the prompt
    /// and its answer disappear together. The prompt text and durable identity
    /// are returned for the caller to re-send as a fresh turn.
    ///
    /// The target is selected by a bounded reverse scan that never materializes
    /// the transcript: the scan reads only each row's sequence, role, identity,
    /// and display kind, stops at the first retryable row, and reads that row's
    /// payload alone. The scan is bounded by the same row and byte budgets as a
    /// full-transcript load, so a transcript whose newest retryable row lies
    /// beyond them fails with [`HermesError::Storage`] instead of walking the
    /// whole table.
    ///
    /// A compaction that replaced the prompt leaves only its summary and
    /// retained tail in the live transcript, so this takeback never brings an
    /// archived or parent copy of the replaced question back. Two equal prompts
    /// on the same clock tick keep their own identities and timestamps; only
    /// the newest one is taken back. The identities of the removed rows are
    /// recorded in the session's removed-identity ledger so display reads can
    /// resolve which live lookalikes must stay hidden.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] for an unknown session,
    /// [`HermesError::Storage`] when the reverse scan or the target payload
    /// exceeds the load budgets, and storage errors for a failed read or write.
    pub fn retry_last_user_turn(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Option<RetryTakeback>> {
        self.retry_last_user_turn_bounded(session_id, MAX_LOAD_MESSAGES_ROWS)
    }

    /// The bounded form of [`StateStore::retry_last_user_turn`], selectable for
    /// bounds-enforcement coverage.
    fn retry_last_user_turn_bounded(
        &self,
        session_id: &SessionId,
        row_cap: usize,
    ) -> HermesResult<Option<RetryTakeback>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        // Newest-first scan over identity columns only: the trailing
        // machinery, steering, and answer rows are examined without their
        // payloads ever being read.
        let scan_cap = usize_to_i64(row_cap)?;
        let mut scanned = 0_usize;
        let mut target: Option<(i64, i64)> = None;
        {
            let mut statement = transaction
                .prepare(
                    "SELECT seq, id, role, display_kind FROM messages \
                     WHERE session_id = ?1 ORDER BY seq DESC, id DESC LIMIT ?2",
                )
                .storage()?;
            let mut rows = statement
                .query(params![session_id.as_str(), scan_cap])
                .storage()?;
            while let Some(row) = rows.next().storage()? {
                scanned = scanned.saturating_add(1);
                let seq: i64 = row.get(0).storage()?;
                let id: i64 = row.get(1).storage()?;
                let role: String = row.get(2).storage()?;
                let display_kind: Option<String> = row.get(3).storage()?;
                if is_retryable_user_row(&role, display_kind.as_deref()) {
                    target = Some((seq, id));
                    break;
                }
            }
        }
        let Some((target_seq, target_id)) = target else {
            if scanned >= row_cap {
                return Err(HermesError::Storage(
                    "retry target scan exceeds the maximum transcript row budget".to_owned(),
                ));
            }
            return Ok(None);
        };
        let prompt: String = transaction
            .query_row(
                "SELECT content FROM messages WHERE id = ?1",
                params![target_id],
                |row| row.get(0),
            )
            .storage()?;
        if prompt.len() > MAX_LOAD_MESSAGES_BYTES {
            return Err(HermesError::Storage(
                "retry target payload exceeds the maximum in-memory load budget".to_owned(),
            ));
        }
        let prompt_uid: Option<String> = transaction
            .query_row(
                "SELECT message_uid FROM messages WHERE id = ?1",
                params![target_id],
                |row| row.get(0),
            )
            .storage()?;
        let keep_through_seq: i64 = transaction
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) FROM messages WHERE session_id = ?1 AND seq < ?2",
                params![session_id.as_str(), target_seq],
                |row| row.get(0),
            )
            .storage()?;
        let removed_at = wall_unix_millis(OffsetDateTime::now_utc())?;
        let takeback_seq = next_removed_identity_takeback_seq(&transaction, session_id)?;
        let snapshot_rows = snapshot_removed_rows_with_ids(&transaction, session_id, target_seq)?;
        let snapshot: Vec<RemovedMessageRow> =
            snapshot_rows.iter().map(|(_, row)| row.clone()).collect();
        write_removed_identity_rows(
            &transaction,
            session_id,
            &snapshot_rows,
            removed_at,
            takeback_seq,
        )?;
        let archived_snapshot =
            delete_matching_archived_copies(&transaction, session_id, &snapshot_rows, None)?;
        let removed_rows = transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND seq >= ?2",
                params![session_id.as_str(), target_seq],
            )
            .storage()?;
        let remaining: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![
                    session_id.as_str(),
                    remaining,
                    encode_time(OffsetDateTime::now_utc()),
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(Some(RetryTakeback {
            prompt,
            prompt_uid,
            removed_rows,
            keep_through_seq,
            takeback_seq,
            snapshot,
            archived_snapshot,
        }))
    }

    /// Restore the exact exchange a failed retry took back.
    ///
    /// A replacement turn that errors, is cancelled, or never runs must never
    /// destroy the prior exchange, so the takeback snapshots the removed rows
    /// and this restore undoes it inside one `IMMEDIATE` transaction: any rows
    /// the replacement turn appended below the cut are removed, the exact
    /// snapshotted rows return at their original transcript positions, and
    /// this takeback's tombstones roll back so the restored exchange is
    /// visible again. The retry's action guards serialize the exchange, so no
    /// other takeback can interleave.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] for an unknown session and storage
    /// errors for a failed read or write. A snapshot or archived row whose
    /// raw display metadata grew past the reader's byte bound while the
    /// caller held the takeback is refused with a storage error before any
    /// row lands.
    pub fn restore_retry_takeback(
        &self,
        session_id: &SessionId,
        takeback: &RetryTakeback,
    ) -> HermesResult<()> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        ensure_not_compression_closed(&transaction, session_id)?;
        // The takeback is held by the caller between take and restore, so a
        // snapshot row's raw display metadata may have been mutated after the
        // takeback. Every live and archived row is measured against the
        // reader's byte bound before any INSERT lands, failing closed.
        for row in &takeback.snapshot {
            validate_raw_display_metadata_len(row.display_metadata.as_deref())?;
        }
        for row in &takeback.archived_snapshot {
            validate_raw_display_metadata_len(row.display_metadata.as_deref())?;
        }
        // Rows the replacement turn appended live strictly after the cut; they
        // belong to the failed re-run and are removed before the snapshot
        // returns.
        transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1 AND seq > ?2",
                params![session_id.as_str(), takeback.keep_through_seq],
            )
            .storage()?;
        for row in &takeback.snapshot {
            transaction
                .execute(
                    "INSERT INTO messages (
                        session_id, seq, role, content, reasoning, tool_calls_json,
                        tool_call_id, tool_name, created_at, message_uid, display_kind,
                        display_metadata
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                    params![
                        session_id.as_str(),
                        row.seq,
                        row.role,
                        row.content,
                        row.reasoning,
                        row.tool_calls_json,
                        row.tool_call_id,
                        row.tool_name,
                        row.created_at,
                        row.message_uid,
                        row.display_kind,
                        row.display_metadata,
                    ],
                )
                .storage()?;
        }
        for row in &takeback.archived_snapshot {
            transaction
                .execute(
                    "INSERT INTO messages_archive (
                        original_id, session_id, seq, role, content, reasoning,
                        tool_calls_json, tool_call_id, tool_name, created_at, message_uid,
                        display_kind, display_metadata, archived_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                    params![
                        row.original_id,
                        row.session_id,
                        row.seq,
                        row.role,
                        row.content,
                        row.reasoning,
                        row.tool_calls_json,
                        row.tool_call_id,
                        row.tool_name,
                        row.created_at,
                        row.message_uid,
                        row.display_kind,
                        row.display_metadata,
                        row.archived_at,
                    ],
                )
                .storage()?;
        }
        // Roll this takeback's tombstones back, so the restored exchange's
        // identities are visible to display reads again.
        transaction
            .execute(
                "DELETE FROM removed_message_identities \
                 WHERE session_id = ?1 AND takeback_seq = ?2",
                params![session_id.as_str(), takeback.takeback_seq],
            )
            .storage()?;
        let remaining: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![
                    session_id.as_str(),
                    remaining,
                    encode_time(OffsetDateTime::now_utc()),
                ],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(())
    }

    /// Persist a response payload.
    ///
    /// Empty identifiers or status fields are rejected, as is a payload larger
    /// than 2 MiB. The referenced session must exist.
    pub fn save_response(&self, response: &StoredResponse) -> HermesResult<()> {
        validate_response_field("id", &response.id)?;
        validate_response_field("session_id", response.session_id.as_str())?;
        validate_response_field("model", &response.model)?;
        validate_response_field("status", &response.status)?;
        if response.payload_json.len() > MAX_RESPONSE_PAYLOAD_BYTES {
            return Err(HermesError::Validation(format!(
                "response payload must not exceed {MAX_RESPONSE_PAYLOAD_BYTES} bytes"
            )));
        }
        let connection = self.lock()?;
        connection
            .execute(
                "INSERT INTO responses (
                    id, session_id, model, status, payload_json, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    response.id,
                    response.session_id.as_str(),
                    response.model,
                    response.status,
                    response.payload_json,
                    encode_time(response.created_at),
                ],
            )
            .map_err(|error| {
                map_response_insert_error(&error, &response.id, &response.session_id)
            })?;
        Ok(())
    }

    /// Look up a stored response by ID.
    pub fn get_response(&self, id: &str) -> HermesResult<Option<StoredResponse>> {
        let connection = self.lock()?;
        let query = format!("SELECT {RESPONSE_COLUMNS} FROM responses WHERE id = ?1");
        connection
            .query_row(&query, params![id], response_from_row)
            .optional()
            .storage()
    }

    /// Delete a stored response, returning whether a row was removed.
    pub fn delete_response(&self, id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute("DELETE FROM responses WHERE id = ?1", params![id])
            .storage()?;
        Ok(changed > 0)
    }

    /// Record a detached result once, returning `true` when a new row was inserted.
    ///
    /// Validates all identifiers before touching SQLite: `result_key` and optional
    /// `session_id` must be non-empty, at most 256 bytes, and free of control
    /// characters and NUL; `payload_sha256` must be exactly 64 lowercase ASCII hex
    /// digits. Existing valid keys are ignored, so repeated calls return `false` even
    /// when the supplied session or digest differs. A malformed persisted session or
    /// digest fails closed with [`HermesError::Storage`].
    pub fn record_detached_result_once(
        &self,
        result_key: &str,
        session_id: Option<&str>,
        payload_sha256: &str,
        recorded_at: i64,
    ) -> HermesResult<bool> {
        validate_detached_result_field("result_key", result_key)?;
        if let Some(session_id) = session_id {
            validate_detached_result_field("session_id", session_id)?;
        }
        validate_detached_payload_sha256(payload_sha256)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let changes = transaction
            .execute(
                "INSERT OR IGNORE INTO detached_results(result_key, session_id, payload_sha256, recorded_at) VALUES (?1, ?2, ?3, ?4)",
                params![result_key, session_id, payload_sha256, recorded_at],
            )
            .storage()?;
        if changes == 0 {
            let (stored_session, stored_digest) = transaction
                .query_row(
                    "SELECT session_id, payload_sha256 FROM detached_results WHERE result_key = ?1",
                    params![result_key],
                    |row| Ok((row.get::<_, Option<String>>(0)?, row.get::<_, String>(1)?)),
                )
                .storage()?;
            validate_stored_detached_result(stored_session.as_deref(), &stored_digest)?;
        }
        transaction.commit().storage()?;
        Ok(changes == 1)
    }

    /// Atomically record a detached result and append its transcript message.
    ///
    /// The dedupe row and the message are written in one immediate SQLite
    /// transaction. The target session is verified before the dedupe table is
    /// touched, so replaying a key after its session was deleted returns
    /// [`HermesError::NotFound`] rather than a stale duplicate. Replaying an
    /// existing key returns [`DetachedStoreOutcome::Duplicate`] only when the
    /// stored session and payload digest both match; any other collision returns
    /// [`DetachedStoreOutcome::DigestConflict`] without touching the transcript.
    /// Malformed persisted identifiers or digests fail closed instead of replaying.
    pub fn deliver_detached_result_once(
        &self,
        result_key: &str,
        session_id: &SessionId,
        payload_sha256: &str,
        recorded_at: i64,
        message: &Message,
    ) -> HermesResult<DetachedStoreOutcome> {
        self.settle_detached_result_once(
            result_key,
            session_id,
            payload_sha256,
            recorded_at,
            Some(message),
        )
    }

    /// Record an already-consumed detached result without adding a recap row.
    ///
    /// The withdrawal tombstone has the same replay and digest-conflict behavior
    /// as a delivered result, but commits no visible transcript message.
    pub fn withdraw_detached_result_once(
        &self,
        result_key: &str,
        session_id: &SessionId,
        payload_sha256: &str,
        recorded_at: i64,
    ) -> HermesResult<DetachedStoreOutcome> {
        self.settle_detached_result_once(result_key, session_id, payload_sha256, recorded_at, None)
    }

    fn settle_detached_result_once(
        &self,
        result_key: &str,
        session_id: &SessionId,
        payload_sha256: &str,
        recorded_at: i64,
        message: Option<&Message>,
    ) -> HermesResult<DetachedStoreOutcome> {
        validate_detached_result_field("result_key", result_key)?;
        validate_detached_result_field("session_id", session_id.as_str())?;
        validate_detached_payload_sha256(payload_sha256)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let session_exists = transaction
            .query_row(
                "SELECT 1 FROM sessions WHERE id = ?1",
                params![session_id.as_str()],
                |_| Ok(()),
            )
            .optional()
            .storage()?
            .is_some();
        if !session_exists {
            return Err(HermesError::NotFound(format!(
                "session '{session_id}' not found"
            )));
        }
        let changes = transaction
            .execute(
                "INSERT OR IGNORE INTO detached_results(result_key, session_id, payload_sha256, recorded_at) VALUES (?1, ?2, ?3, ?4)",
                params![result_key, session_id.as_str(), payload_sha256, recorded_at],
            )
            .storage()?;
        if changes == 0 {
            let (stored_session, stored_digest) = transaction
                .query_row(
                    "SELECT session_id, payload_sha256 FROM detached_results WHERE result_key = ?1",
                    params![result_key],
                    |row| Ok((row.get::<_, Option<String>>(0)?, row.get::<_, String>(1)?)),
                )
                .storage()?;
            validate_stored_detached_result(stored_session.as_deref(), &stored_digest)?;
            return if stored_session.as_deref() == Some(session_id.as_str())
                && stored_digest == payload_sha256
            {
                Ok(DetachedStoreOutcome::Duplicate)
            } else {
                Ok(DetachedStoreOutcome::DigestConflict)
            };
        }
        let outcome = match message {
            Some(message) => DetachedStoreOutcome::Recorded {
                message_id: insert_message_in_tx(&transaction, session_id, message)?,
            },
            None => DetachedStoreOutcome::Withdrawn,
        };
        transaction.commit().storage()?;
        Ok(outcome)
    }

    /// Return whether a detached result with `result_key` has already been recorded.
    ///
    /// Rejects empty, oversized, or control-character keys with
    /// [`HermesError::Validation`].
    pub fn has_detached_result(&self, result_key: &str) -> HermesResult<bool> {
        validate_detached_result_field("result_key", result_key)?;
        let connection = self.lock()?;
        let stored = connection
            .query_row(
                "SELECT session_id, payload_sha256 FROM detached_results WHERE result_key = ?1",
                params![result_key],
                |row| Ok((row.get::<_, Option<String>>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()
            .storage()?;
        if let Some((stored_session, stored_digest)) = stored {
            validate_stored_detached_result(stored_session.as_deref(), &stored_digest)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Return whether `result_key` belongs to `session_id`, without revealing
    /// whether a different session owns the same key.
    pub fn has_detached_result_for_scope(
        &self,
        result_key: &str,
        session_id: &SessionId,
    ) -> HermesResult<bool> {
        validate_detached_result_field("result_key", result_key)?;
        validate_detached_result_field("session_id", session_id.as_str())?;
        let connection = self.lock()?;
        let stored_digest = connection
            .query_row(
                "SELECT payload_sha256 FROM detached_results
                 WHERE result_key = ?1 AND session_id = ?2",
                params![result_key, session_id.as_str()],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .storage()?;
        if let Some(stored_digest) = stored_digest {
            validate_stored_detached_payload_sha256(&stored_digest)?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Delete detached results recorded strictly before `cutoff_unix_ts`.
    ///
    /// Returns the number of removed rows.
    pub fn prune_detached_results_before(&self, cutoff_unix_ts: i64) -> HermesResult<usize> {
        let connection = self.lock()?;
        let deleted = connection
            .execute(
                "DELETE FROM detached_results WHERE recorded_at < ?1",
                params![cutoff_unix_ts],
            )
            .storage()?;
        Ok(deleted)
    }

    /// Settle the delivery evidence one queued-correction transfer carries.
    ///
    /// The evidence is keyed by the transfer's admission identifier and is
    /// first-write-wins: once settled it never changes, so a receipt for the
    /// admission keeps answering with the same delivery verdict. Deleting the
    /// session that received the correction keeps the evidence until the retry
    /// horizon reclaims it, and [`StateStore::prune_steer_evidence_before`] is
    /// the single statement that removes it.
    ///
    /// Returns `true` when a new evidence row was written and `false` when the
    /// admission already carried settled evidence.
    pub fn settle_steer_evidence(
        &self,
        admission_id: &str,
        evidence: SteerEvidence,
        settled_at_unix_ts: i64,
    ) -> HermesResult<bool> {
        validate_admission_id(admission_id)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let written = transaction
            .execute(
                "INSERT INTO steer_evidence (admission_id, evidence, settled_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(admission_id) DO NOTHING",
                params![admission_id, evidence.as_str(), settled_at_unix_ts],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(written == 1)
    }

    /// Read the delivery evidence settled for one admission identifier.
    ///
    /// Returns `None` for admissions that never settled a transfer. A stored
    /// row with an unrecognized evidence spelling fails closed with
    /// [`HermesError::Storage`] instead of reading as unknown.
    pub fn steer_evidence(&self, admission_id: &str) -> HermesResult<Option<SteerEvidence>> {
        validate_admission_id(admission_id)?;
        let connection = self.lock()?;
        let stored: Option<String> = connection
            .query_row(
                "SELECT evidence FROM steer_evidence WHERE admission_id = ?1",
                params![admission_id],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        stored
            .map(|raw| {
                SteerEvidence::parse(&raw).ok_or_else(|| {
                    HermesError::Storage(
                        "steer evidence row for an admission carries an unrecognized state"
                            .to_owned(),
                    )
                })
            })
            .transpose()
    }

    /// Reclaim settled correction evidence recorded strictly before
    /// `cutoff_unix_ts`.
    ///
    /// Evidence leaves the database only through this single-statement reclaim
    /// (the tombstone prune's retry horizon) or through the admission identity
    /// it is keyed by; a user session deletion deliberately keeps the evidence
    /// so a receipt for the retired admission keeps answering it.
    ///
    /// Returns the number of removed rows.
    pub fn prune_steer_evidence_before(&self, cutoff_unix_ts: i64) -> HermesResult<usize> {
        let connection = self.lock()?;
        let deleted = connection
            .execute(
                "DELETE FROM steer_evidence WHERE settled_at < ?1",
                params![cutoff_unix_ts],
            )
            .storage()?;
        Ok(deleted)
    }

    /// Append a message to a session and return its SQLite row ID. Video attachments
    /// and messages over the 32 MiB approximate byte budget are rejected.
    ///
    /// A message that arrives without a durable occurrence identity is minted
    /// one, so every new occurrence - including a genuine resend of a prompt
    /// whose earlier copy was taken back - is its own scoped identity that
    /// display reads resolve independently of content-digest pairing.
    pub fn append_message(&self, session_id: &SessionId, msg: &Message) -> HermesResult<i64> {
        let mut minted = msg.clone();
        minted.ensure_uid();
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let row_id = insert_message_in_tx(&transaction, session_id, &minted)?;
        transaction.commit().storage()?;
        Ok(row_id)
    }

    /// Append `msg` to `session_id`'s transcript once per durable identity,
    /// settling a write whose first attempt raised.
    ///
    /// The early save of a turn's input can commit without its
    /// acknowledgement, and a rolled-back compaction can restore an in-memory
    /// list whose rows the store already holds. A plain retry would insert a
    /// second copy: by then the live message may no longer byte-match the
    /// stored row, so content cannot stop the resave. Identity can. A message
    /// carrying a non-empty `message_uid` is written once per session: when
    /// the session already holds a row under that uid, the newest such row is
    /// adopted by address and rewritten in place with the live body, keeping
    /// its row ID and transcript position, and only a confirmed absence
    /// inserts. An adoption rewrites a row the session already counted, so the
    /// message count and recency stay untouched. A message without a uid has
    /// no identity to stop anything and always inserts, and a row under the
    /// same uid in another session never stops this write, so a flush to
    /// another session still stores its copy. The lookup and the write share
    /// one `IMMEDIATE` transaction, and a failed lookup writes nothing: while
    /// the outcome of the first attempt is unknown, nothing is written over
    /// the stored row.
    pub fn append_message_once(
        &self,
        session_id: &SessionId,
        msg: &Message,
    ) -> HermesResult<AppendOnceOutcome> {
        validate_message_for_storage(msg)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        if let Some(uid) = msg.uid.as_deref().filter(|uid| !uid.is_empty())
            && let Some((row_id, seq)) = transaction
                .query_row(
                    "SELECT id, seq FROM messages \
                     WHERE session_id = ?1 AND message_uid = ?2 \
                     ORDER BY id DESC LIMIT 1",
                    params![session_id.as_str(), uid],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .storage()?
        {
            ensure_not_compression_closed(&transaction, session_id)?;
            rewrite_message_row(&transaction, row_id, msg, seq)?;
            transaction.commit().storage()?;
            return Ok(AppendOnceOutcome {
                row_id,
                inserted: false,
            });
        }
        let row_id = insert_message_in_tx(&transaction, session_id, msg)?;
        transaction.commit().storage()?;
        Ok(AppendOnceOutcome {
            row_id,
            inserted: true,
        })
    }

    /// Atomically import one complete session and its transcript.
    ///
    /// Inside a single `IMMEDIATE` transaction this checks whether `meta.id`
    /// already exists and returns `Ok(false)` without writing anything when it
    /// does. Otherwise the session row and every message are inserted in order,
    /// the session's original `updated_at` is restored, and the transaction is
    /// committed once. Any malformed message or storage failure rolls back the
    /// whole session, so a retry can never observe a partial transcript.
    pub fn import_session_atomic(
        &self,
        meta: &SessionMetadata,
        messages: &[Message],
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![meta.id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if exists {
            return Ok(false);
        }
        validate_messages_for_storage(messages)?;
        insert_session_row(&transaction, meta, false)?;
        for msg in messages {
            insert_message_in_tx(&transaction, &meta.id, msg)?;
        }
        transaction
            .execute(
                "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
                params![encode_time(meta.updated_at), meta.id.as_str()],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Append a batch of imported messages inside one `IMMEDIATE` transaction
    /// and preserve the session's original `updated_at` timestamp.
    ///
    /// This is a batch append to an existing session. Use
    /// [`Self::import_session_atomic`] when the session row itself still has to
    /// be created, so a validation failure cannot leave a durable partial
    /// session behind.
    pub fn append_imported_messages(
        &self,
        session_id: &SessionId,
        messages: &[Message],
        updated_at: OffsetDateTime,
    ) -> HermesResult<()> {
        validate_messages_for_storage(messages)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        for msg in messages {
            insert_message_in_tx(&transaction, session_id, msg)?;
        }
        transaction
            .execute(
                "UPDATE sessions SET updated_at = ?1 WHERE id = ?2",
                params![encode_time(updated_at), session_id.as_str()],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(())
    }

    /// Load all messages for a session in transcript order.
    ///
    /// Fails closed with [`HermesError::Storage`] once the transcript's
    /// cumulative approximate payload bytes would exceed a 32 MiB in-memory
    /// budget (or its row count would exceed one million rows), so a hostile
    /// or corrupted database cannot exhaust process memory through an
    /// unbounded load.
    pub fn load_messages(&self, session_id: &SessionId) -> HermesResult<Vec<Message>> {
        let connection = self.lock()?;
        load_connection_messages(&connection, session_id)
    }

    /// Return the role of `session_id`'s first message without loading the
    /// full transcript, or `None` when the session is missing or empty.
    ///
    /// Reads through the same locked writer connection and converts stored
    /// values with the same error semantics as [`StateStore::load_messages`].
    pub fn first_message_role(&self, session_id: &SessionId) -> HermesResult<Option<Role>> {
        let connection = self.lock()?;
        first_message_role_on(&connection, session_id)
    }

    /// Count `session_id`'s stored messages through the session sequence index
    /// without materializing transcript rows.
    ///
    /// Reads through the same locked writer connection as
    /// [`StateStore::load_messages`]. A missing session has zero messages.
    pub fn message_count(&self, session_id: &SessionId) -> HermesResult<usize> {
        let connection = self.lock()?;
        count_messages_on(&connection, session_id)
    }

    /// Load at most `limit` messages for `session_id` in ascending `(seq, id)` order.
    ///
    /// When `after_seq` is `Some(cursor)`, only rows with `seq > cursor` are returned.
    /// Probes `limit + 1` rows through `idx_messages_session_seq` so `has_more` is
    /// exact without a separate `COUNT(*)` query.
    pub fn load_messages_page(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
    ) -> HermesResult<MessagePage> {
        self.load_messages_page_inner(session_id, after_seq, offset, limit, None)
    }

    /// Like [`StateStore::load_messages_page`], stopping early once cumulative
    /// serialized payload bytes would exceed `max_bytes` (always retaining at
    /// least one row when available so cursor pagination makes forward progress).
    pub fn load_messages_page_bounded(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<MessagePage> {
        self.load_messages_page_inner(session_id, after_seq, offset, limit, Some(max_bytes))
    }

    /// Load a bounded transcript page for a reply to a waiting client.
    ///
    /// Takes SQLite's last committed snapshot without waiting for in-flight
    /// token accounting; request-started work keeps using the exact
    /// [`StateStore::load_messages_page_bounded`] reader.
    pub fn load_messages_page_bounded_snapshot(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<MessagePage> {
        let Some(connection) = self.snapshot_connection()? else {
            return self
                .load_messages_page_bounded(session_id, after_seq, offset, limit, max_bytes);
        };
        load_messages_page_on(
            &connection,
            session_id,
            after_seq,
            offset,
            limit,
            Some(max_bytes),
        )
    }

    /// Load only the visible ends of one session's transcript.
    ///
    /// Returns `head` leading and `tail` trailing messages in transcript
    /// order - every message when the transcript holds no more than
    /// `head + tail` and the shared `MAX_LOAD_MESSAGES_BYTES` budget -
    /// together with the transcript's total row count, so a reply about a
    /// long session never loads the middle it would drop.
    ///
    /// One deferred transaction covers the head read, tail read, and row
    /// count. It uses a committed-snapshot connection when available and the
    /// locked writer otherwise, so both connection kinds see one generation
    /// and share the same bounded head-plus-tail behavior.
    ///
    /// # Errors
    ///
    /// Returns storage errors for a failed read or a value SQLite cannot
    /// bind, and [`HermesError::Validation`] when `head + tail` or
    /// `head + tail + 1` exceeds `usize`.
    pub fn load_message_ends(
        &self,
        session_id: &SessionId,
        head: usize,
        tail: usize,
    ) -> HermesResult<MessageEnds> {
        let (fits, fetch_limit) = head
            .checked_add(tail)
            .and_then(|fits| fits.checked_add(1).map(|limit| (fits, limit)))
            .ok_or_else(|| HermesError::Validation("head + tail exceeds usize".to_owned()))?;
        if let Some(mut connection) = self.snapshot_connection()? {
            let transaction = match connection
                .transaction_with_behavior(TransactionBehavior::Deferred)
            {
                Ok(transaction) => transaction,
                Err(error) => {
                    debug!(%error, "session ends read cannot open a snapshot read transaction");
                    return self.load_message_ends_whole(session_id, fits, fetch_limit, head, tail);
                }
            };
            return load_message_ends_on(&transaction, session_id, fits, fetch_limit, head, tail);
        }
        self.load_message_ends_whole(session_id, fits, fetch_limit, head, tail)
    }

    /// Read bounded ends through the writer when a snapshot is unavailable.
    fn load_message_ends_whole(
        &self,
        session_id: &SessionId,
        fits: usize,
        fetch_limit: usize,
        head: usize,
        tail: usize,
    ) -> HermesResult<MessageEnds> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Deferred)
            .storage()?;
        load_message_ends_on(&transaction, session_id, fits, fetch_limit, head, tail)
    }

    fn load_messages_page_inner(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: Option<usize>,
    ) -> HermesResult<MessagePage> {
        let connection = self.lock()?;
        load_messages_page_on(&connection, session_id, after_seq, offset, limit, max_bytes)
    }

    /// Load one page of the session's display history.
    ///
    /// The projection resolves removed identities once per query: rows taken
    /// back by `/retry` or a rewind are gone from the transcript, but the
    /// identities they stood for keep hiding the live occurrences that share
    /// them - a copy carried into this session from its parent, or an equal
    /// anonymous lookalike written in the same second. Producer-bookkeeping
    /// rows never take a display slot. Visibility is resolved over the page's
    /// rows together with the session's and its parent's removed-identity
    /// ledgers, so paging never re-runs resolution for rows outside the
    /// window. The row limit is clamped to `MAX_LOAD_MESSAGES_ROWS`, and the
    /// raw scan stops at the smaller of `max_bytes` and
    /// `MAX_LOAD_MESSAGES_BYTES`.
    ///
    /// # Errors
    ///
    /// Returns storage errors for a failed read, and
    /// [`HermesError::Validation`] when `offset` exceeds SQLite's integer range.
    pub fn load_display_history_page_bounded(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<MessagePage> {
        let connection = self.lock()?;
        display_history_page_on(&connection, session_id, after_seq, offset, limit, max_bytes)
    }

    /// Snapshot form of [`StateStore::load_display_history_page_bounded`] for
    /// replies to waiting clients.
    ///
    /// Takes SQLite's last committed snapshot without waiting for in-flight
    /// token accounting, mirroring
    /// [`StateStore::load_messages_page_bounded_snapshot`].
    pub fn load_display_history_page_bounded_snapshot(
        &self,
        session_id: &SessionId,
        after_seq: Option<i64>,
        offset: usize,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<MessagePage> {
        let Some(connection) = self.snapshot_connection()? else {
            return self.load_display_history_page_bounded(
                session_id, after_seq, offset, limit, max_bytes,
            );
        };
        display_history_page_on(&connection, session_id, after_seq, offset, limit, max_bytes)
    }

    /// Atomically replace a transcript with a compressed set of messages.
    ///
    /// Unsupported video attachments, duplicate message IDs, and replacements over
    /// the per-message or total 32 MiB approximate budgets are rejected before any
    /// deletion. Otherwise the previous rows and FTS entries are removed
    /// transactionally, the new messages are inserted, a compression audit row is
    /// recorded, and the session's message count and update timestamp are refreshed.
    pub fn replace_messages_compressed(
        &self,
        session_id: &SessionId,
        messages: &[Message],
        summary_note: &str,
    ) -> HermesResult<()> {
        self.replace_messages_compressed_inner(session_id, messages, summary_note, None, None)
            .map(|_| ())
    }

    /// Replace a transcript only while it still equals `expected_messages`.
    ///
    /// The comparison and replacement share one immediate transaction. `false`
    /// means another writer committed first, so no rows or audit records are
    /// changed. A message that carries a durable occurrence identity must still
    /// match it; legacy expectations without one compare the full message
    /// value, because a compression summary may be merged into a retained tail
    /// instead of creating a separate occurrence.
    pub fn replace_messages_compressed_if_unchanged(
        &self,
        session_id: &SessionId,
        expected_messages: &[Message],
        messages: &[Message],
        summary_note: &str,
    ) -> HermesResult<bool> {
        self.replace_messages_compressed_inner(
            session_id,
            messages,
            summary_note,
            Some(expected_messages),
            None,
        )
    }

    /// Replace a transcript under a durable compression lease, only while it
    /// still equals `expected_messages`.
    ///
    /// This is the leased form of
    /// [`StateStore::replace_messages_compressed_if_unchanged`]: the lease
    /// ownership and liveness are verified inside the same immediate
    /// transaction that compares and replaces the transcript, so an attempt
    /// whose lease expired or was reclaimed while it summarized fails closed
    /// and commits nothing. `false` reports both ways the replacement did not
    /// land - a transcript that changed first, or a lost lease - and the
    /// caller should reload the live transcript either way: readers already
    /// see a lost lease as clear, and a turn admitted after the expiry must
    /// never find its history replaced underneath it.
    pub fn replace_messages_compressed_if_unchanged_leased(
        &self,
        session_id: &SessionId,
        expected_messages: &[Message],
        messages: &[Message],
        summary_note: &str,
        lease_holder: &str,
    ) -> HermesResult<bool> {
        self.replace_messages_compressed_inner(
            session_id,
            messages,
            summary_note,
            Some(expected_messages),
            Some(lease_holder),
        )
    }

    fn replace_messages_compressed_inner(
        &self,
        session_id: &SessionId,
        messages: &[Message],
        summary_note: &str,
        expected_messages: Option<&[Message]>,
        lease_holder: Option<&str>,
    ) -> HermesResult<bool> {
        validate_messages_for_storage(messages)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        ensure_not_compression_closed(&transaction, session_id)?;

        let before_count = if let Some(expected) = expected_messages {
            let current = load_connection_messages(&transaction, session_id)?;
            if current.len() != expected.len()
                || current
                    .iter()
                    .zip(expected.iter())
                    .any(|(stored, wanted)| !stored_message_matches(stored, wanted))
            {
                return Ok(false);
            }
            current.len()
        } else {
            let count: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                    params![session_id.as_str()],
                    |row| row.get(0),
                )
                .storage()?;
            count_to_usize(count)?
        };
        archive_session_live_rows(&transaction, session_id)?;
        transaction
            .execute(
                "DELETE FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
            )
            .storage()?;

        for (index, message) in messages.iter().enumerate() {
            let next_index = index
                .checked_add(1)
                .ok_or_else(|| HermesError::Validation("message sequence overflow".to_owned()))?;
            let seq = usize_to_i64(next_index)?;
            let tool_calls_json = if message.tool_calls.is_empty() {
                None
            } else {
                Some(serde_json::to_string(&message.tool_calls)?)
            };
            let created_at = encode_time(message.created_at);
            let display_metadata = serialize_display_metadata(message.display_metadata.as_ref())?;
            transaction
                .execute(
                    "INSERT INTO messages (
                        session_id, seq, role, content, reasoning, tool_calls_json,
                        tool_call_id, tool_name, created_at, message_uid, display_kind,
                        display_metadata
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                    params![
                        session_id.as_str(),
                        seq,
                        role_to_str(message.role),
                        message.content,
                        message.reasoning,
                        tool_calls_json,
                        message.tool_call_id,
                        message.name,
                        created_at,
                        message.uid,
                        message.display_kind,
                        display_metadata,
                    ],
                )
                .storage()?;
        }

        let after_count = messages.len();
        let now = encode_time(OffsetDateTime::now_utc());
        transaction
            .execute(
                "INSERT INTO session_compressions (
                    session_id, before_count, after_count, summary_note, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    session_id.as_str(),
                    usize_to_i64(before_count)?,
                    usize_to_i64(after_count)?,
                    summary_note,
                    now,
                ],
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![session_id.as_str(), usize_to_i64(after_count)?, now,],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        // The leased form verifies the lease inside this same transaction,
        // with a fresh clock, immediately before the commit: an attempt whose
        // lease expired or was reclaimed while it summarized must roll back
        // instead of landing stale history beside turns admitted after the
        // lease was lost. The rollback reports as `false`, the same
        // "replacement did not land" verdict as a lost compare-and-swap race.
        if let Some(lease_holder) = lease_holder {
            let lease_live = match verify_compression_lease(&transaction, session_id, lease_holder)
            {
                Ok(()) => true,
                Err(HermesError::Validation(_)) => false,
                Err(error) => return Err(error),
            };
            if !lease_live {
                return Ok(false);
            }
        }
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Watermark-fenced in-place transcript compaction, committed under the
    /// session's durable compression lease.
    ///
    /// A compressor that summarizes in place captures the transcript's
    /// high-water row id (`watermark`) before it starts, then runs behind the
    /// compression lock this commit verifies `lock_holder` still owns. Rows
    /// appended after the watermark while the summary ran are concurrent
    /// appends the commit never saw: they stay live as the tail of the final
    /// transcript, and no retained message may claim them - not even one whose
    /// role and content are identical, because equal text is not the same
    /// occurrence. Inside the watermark, a retained message claims the covered
    /// row carrying its `message_uid`, or, when it carries none (an
    /// unpersisted turn prompt), the single covered row without a durable uid
    /// whose stored role and content it replays - a claimed row's durable uid
    /// is never erased; a claim stands the stored row in for its carried
    /// copy, rewritten in place and repositioned, while an unclaimed message is
    /// inserted fresh, so a carried copy never swallows a concurrent append.
    /// Covered rows no retained message claims are archived as summarized
    /// history. The final transcript order is the compacted set (summary, then
    /// retained) followed by the concurrent tail, and the whole commit -
    /// lease check, deletes, rewrites, inserts, and the compression audit row -
    /// shares one `IMMEDIATE` transaction.
    pub fn replace_messages_in_place_compressed(
        &self,
        session_id: &SessionId,
        summary: &[Message],
        retained: &[Message],
        watermark: i64,
        lock_holder: &str,
        summary_note: &str,
    ) -> HermesResult<InPlaceCompactionOutcome> {
        self.replace_messages_in_place_inner(
            session_id,
            summary,
            retained,
            &InPlaceCoverage::Through(watermark),
            lock_holder,
            summary_note,
        )
    }

    /// Like [`StateStore::replace_messages_in_place_compressed`], with the
    /// coverage named by row identity instead of bounded by a watermark.
    ///
    /// The watermark form asserts the pass read every live row up to the
    /// bound, but a turn's history load cannot assert that: a delivery
    /// mirrored between the load and the early save of the input gets a row
    /// below the saved input, and treating everything up to the input as read
    /// archives a row no request ever saw. This form archives exactly the
    /// named rows and re-appends every other live row after the compacted
    /// transcript, so a row the pass never read keeps its place in the live
    /// chat whether it sits before, between, or after the named ones. Claims
    /// still resolve only against the named rows, so a retained carry can
    /// never claim a row outside the coverage. A named row that is not live
    /// is simply not covered, and empty coverage is rejected before any
    /// change. The lease, audit, and transaction rules are the watermark
    /// form's.
    pub fn replace_messages_in_place_compressed_covering(
        &self,
        session_id: &SessionId,
        summary: &[Message],
        retained: &[Message],
        covered_rows: &[i64],
        lock_holder: &str,
        summary_note: &str,
    ) -> HermesResult<InPlaceCompactionOutcome> {
        if covered_rows.is_empty() {
            return Err(HermesError::Validation(
                "in-place compaction coverage must name at least one row".to_owned(),
            ));
        }
        self.replace_messages_in_place_inner(
            session_id,
            summary,
            retained,
            &InPlaceCoverage::Rows(covered_rows.iter().copied().collect()),
            lock_holder,
            summary_note,
        )
    }

    fn replace_messages_in_place_inner(
        &self,
        session_id: &SessionId,
        summary: &[Message],
        retained: &[Message],
        coverage: &InPlaceCoverage,
        lock_holder: &str,
        summary_note: &str,
    ) -> HermesResult<InPlaceCompactionOutcome> {
        validate_messages_for_storage(summary)?;
        validate_messages_for_storage(retained)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        ensure_not_compression_closed(&transaction, session_id)?;
        verify_compression_lease(&transaction, session_id, lock_holder)?;

        let transcript = load_compaction_rows(&transaction, session_id)?;
        let before_count = transcript.len();
        // The concurrent tail is never claimable coverage, whatever it holds.
        let mut covered: Vec<CompactionRow> = Vec::new();
        let mut tail: Vec<i64> = Vec::new();
        for row in transcript {
            let is_covered = match coverage {
                InPlaceCoverage::Through(bound) => row.id <= *bound,
                InPlaceCoverage::Rows(named) => named.contains(&row.id),
            };
            if is_covered {
                covered.push(row);
            } else {
                tail.push(row.id);
            }
        }
        let claims = resolve_retained_claims(&covered, retained);
        let claimed: Vec<i64> = claims.iter().copied().flatten().collect();
        // A summary carrier stands for every covered row it archived out of
        // the live transcript: its durable identity comes to carry each
        // archived row's uid, so a display read can revive an absorbed copy
        // under its carrier end-to-end.
        record_absorbed_identities(&transaction, session_id, summary, &covered, &claimed)?;

        let mut archived_rows = 0_usize;
        for row in covered.iter().filter(|row| !claimed.contains(&row.id)) {
            archive_live_message_row(&transaction, row.id)?;
            transaction
                .execute("DELETE FROM messages WHERE id = ?1", params![row.id])
                .storage()?;
            archived_rows += 1;
        }
        let inserted_rows = write_compacted_transcript(
            &transaction,
            session_id,
            summary,
            retained,
            &claims,
            &tail,
        )?;

        let after_count = summary.len() + retained.len() + tail.len();
        let now = encode_time(OffsetDateTime::now_utc());
        transaction
            .execute(
                "INSERT INTO session_compressions (
                    session_id, before_count, after_count, summary_note, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    session_id.as_str(),
                    usize_to_i64(before_count)?,
                    usize_to_i64(after_count)?,
                    summary_note,
                    now,
                ],
            )
            .storage()?;
        transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![session_id.as_str(), usize_to_i64(after_count)?, now],
            )
            .storage()?;
        // The lease is re-verified on a fresh clock immediately before the
        // commit: a slow transaction that outlived its TTL must roll back
        // instead of landing stale history beside turns admitted after the
        // lease was lost. Readers treat an expired row as clear, so a commit
        // past expiry would race them with no fence at all.
        verify_compression_lease(&transaction, session_id, lock_holder)?;
        transaction.commit().storage()?;
        Ok(InPlaceCompactionOutcome {
            archived_rows,
            claimed_rows: claimed.len(),
            concurrent_tail_rows: tail.len(),
            inserted_rows,
        })
    }

    /// Prepend a missing index-0 system prompt atomically.
    ///
    /// The transcript's first row is checked and the prompt inserted inside
    /// one `IMMEDIATE` transaction, so a concurrent append between the check
    /// and the write cannot be wiped: appends committed before the
    /// transaction are shifted one sequence forward, and appends after it see
    /// the prompt in place. Returns `true` when the prompt was inserted and
    /// `false` when the transcript already opened with a system prompt (or is
    /// empty). A compression audit row records the repair, mirroring the
    /// transcript replacement the repair used to perform.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] for an unknown session, validation
    /// errors for an invalid prompt, and storage errors for a failed write.
    pub fn prepend_system_prompt_if_missing(
        &self,
        session_id: &SessionId,
        prompt: &Message,
        summary_note: &str,
    ) -> HermesResult<bool> {
        validate_message_for_storage(prompt)?;
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        ensure_not_compression_closed(&transaction, session_id)?;
        let first_role: Option<String> = transaction
            .query_row(
                "SELECT role FROM messages WHERE session_id = ?1 ORDER BY seq ASC, id ASC \
                 LIMIT 1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        if first_role.as_deref() == Some("system") {
            return Ok(false);
        }
        let before_count: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        transaction
            .execute(
                "UPDATE messages SET seq = seq + 1 WHERE session_id = ?1",
                params![session_id.as_str()],
            )
            .storage()?;
        insert_message_at_seq(&transaction, session_id, prompt, 1)?;
        let after_count = before_count.saturating_add(1);
        let now = encode_time(OffsetDateTime::now_utc());
        transaction
            .execute(
                "INSERT INTO session_compressions (
                    session_id, before_count, after_count, summary_note, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![
                    session_id.as_str(),
                    before_count,
                    after_count,
                    summary_note,
                    now,
                ],
            )
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE sessions SET message_count = ?2, updated_at = ?3 WHERE id = ?1",
                params![session_id.as_str(), after_count, now],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Record one durable lost-turn admission as queued.
    ///
    /// The row is committed before the caller acknowledges the webhook that
    /// carried the payload, so a process restart rehydrates the queue instead
    /// of losing the message to webhook dedupe. Returns the admission id.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] for an unknown session, validation
    /// errors for an empty session id, text over the retained byte cap, or a
    /// full unsettled queue, and storage errors for a failed write.
    pub fn record_lost_turn_admission(
        &self,
        session_id: &SessionId,
        text: &str,
    ) -> HermesResult<String> {
        if session_id.as_str().is_empty() {
            return Err(HermesError::Validation(
                "lost-turn admission requires a session id".to_owned(),
            ));
        }
        if text.len() > MAX_LOST_TURN_TEXT_BYTES {
            return Err(HermesError::Validation(format!(
                "lost-turn admission text must not exceed {MAX_LOST_TURN_TEXT_BYTES} bytes"
            )));
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        let unsettled: i64 = transaction
            .query_row(
                "SELECT COUNT(*) FROM lost_turn_admissions WHERE state <> 'settled'",
                [],
                |row| row.get(0),
            )
            .storage()?;
        if count_to_usize(unsettled)? >= MAX_UNSETTLED_LOST_TURN_ADMISSIONS {
            return Err(HermesError::Validation(format!(
                "lost-turn admission would exceed the {MAX_UNSETTLED_LOST_TURN_ADMISSIONS} unsettled row limit"
            )));
        }
        let admission_id = format!("lost-{}", Uuid::new_v4().simple());
        let now = wall_unix_millis(OffsetDateTime::now_utc())?;
        transaction
            .execute(
                "INSERT INTO lost_turn_admissions \
                    (session_id, admission_id, text, state, created_at, updated_at) \
                 VALUES (?1, ?2, ?3, 'queued', ?4, ?4)",
                params![session_id.as_str(), admission_id, text, now],
            )
            .storage()?;
        transaction.commit().storage()?;
        Ok(admission_id)
    }

    /// Transition one durable lost-turn admission, when the row still exists.
    ///
    /// Returns `false` when no row matches, so a caller that already deleted
    /// the admission (or never persisted one) treats the miss as a no-op.
    pub fn mark_lost_turn_admission(
        &self,
        session_id: &SessionId,
        admission_id: &str,
        state: LostTurnAdmissionState,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        let now = wall_unix_millis(OffsetDateTime::now_utc())?;
        let changed = connection
            .execute(
                "UPDATE lost_turn_admissions SET state = ?3, updated_at = ?4 \
                 WHERE session_id = ?1 AND admission_id = ?2",
                params![session_id.as_str(), admission_id, state.as_str(), now],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Delete one durable lost-turn admission after it settled terminally.
    ///
    /// Returns `false` when no row matched, which a repeated settlement
    /// accepts as a no-op.
    pub fn delete_lost_turn_admission(
        &self,
        session_id: &SessionId,
        admission_id: &str,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM lost_turn_admissions \
                 WHERE session_id = ?1 AND admission_id = ?2",
                params![session_id.as_str(), admission_id],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Up to 10,000 durable lost-turn admissions that have not settled
    /// terminally, oldest first, for boot recovery to rehydrate. A row with a
    /// corrupt lifecycle label is isolated and skipped without poisoning the
    /// other recovered rows. The cumulative payload is bounded by
    /// `MAX_LOAD_MESSAGES_BYTES`.
    pub fn list_unsettled_lost_turn_admissions(
        &self,
    ) -> HermesResult<Vec<LostTurnAdmissionRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT session_id, admission_id, text, state, created_at, updated_at \
             FROM lost_turn_admissions \
             WHERE state <> 'settled' \
             ORDER BY created_at ASC, rowid ASC, session_id ASC, admission_id ASC \
             LIMIT {MAX_LIST_ROWS}"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, i64>(5)?,
                ))
            })
            .storage()?;
        let mut records = Vec::new();
        let mut used_bytes = 0_usize;
        for row in rows {
            let (session_id, admission_id, text, state, created_at, updated_at) = row.storage()?;
            let row_bytes = session_id
                .len()
                .saturating_add(admission_id.len())
                .saturating_add(text.len())
                .saturating_add(state.len());
            let stored = StoredLostTurnAdmissionRow {
                session_id,
                admission_id,
                text,
                state,
                created_at,
                updated_at,
            };
            if LostTurnAdmissionState::parse(&stored.state).is_err() {
                tracing::warn!(
                    session_id = %stored.session_id.escape_default(),
                    admission_id = %stored.admission_id.escape_default(),
                    "skipping corrupt lost-turn webhook admission during recovery"
                );
                continue;
            }
            let Some(record) = stored.into_recovery_record() else {
                continue;
            };
            if used_bytes.saturating_add(row_bytes) > MAX_LOAD_MESSAGES_BYTES {
                return Err(HermesError::Storage(
                    "unsettled lost-turn admissions exceed maximum in-memory load budget"
                        .to_owned(),
                ));
            }
            used_bytes = used_bytes.saturating_add(row_bytes);
            records.push(record);
        }
        Ok(records)
    }

    /// The durable identities each carrier uid in `session_id` absorbed, as
    /// recorded by an in-place compaction, keyed by carrier uid.
    pub fn session_absorbed_identities(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<BTreeMap<String, Vec<String>>> {
        let connection = self.lock()?;
        absorbed_identities_on(&connection, session_id)
    }

    /// Count the durable compression audit records of a session.
    ///
    /// The count is read directly from `session_compressions`, so it is exact
    /// even when the bounded audit listing would cap its newest rows. Callers
    /// use it as a compaction generation: a changed count means an in-turn
    /// compaction ran during the interval they are comparing.
    pub fn count_session_compressions(&self, session_id: &SessionId) -> HermesResult<usize> {
        let connection = self.lock()?;
        let count: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM session_compressions WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()?;
        count_to_usize(count)
    }

    /// List up to 10,000 compression audit records for a session, newest first.
    pub fn list_compressions(
        &self,
        session_id: &SessionId,
    ) -> HermesResult<Vec<CompressionRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {COMPRESSION_COLUMNS} FROM session_compressions \
             WHERE session_id = ?1 ORDER BY id DESC LIMIT {MAX_LIST_ROWS}"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![session_id.as_str()], compression_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Claim this session's durable compression lease for one attempt.
    ///
    /// The claim and the liveness check share one `IMMEDIATE` transaction, so
    /// two attempts cannot both acquire. The wall clock is read only after the
    /// connection lock is held, so a stalled acquire can neither widen nor
    /// shorten the claimed TTL, and a zero TTL acquires nothing instead of
    /// inserting an already-expired row that reports success. A row whose
    /// `expires_at` has passed is a stale lease a failed refresher never
    /// released: it is reclaimed by the new attempt instead of blocking
    /// compression forever. An empty session id or holder name acquires
    /// nothing.
    pub fn try_acquire_compression_lock(
        &self,
        session_id: &SessionId,
        holder: &str,
        ttl_seconds: u64,
    ) -> HermesResult<bool> {
        if session_id.as_str().is_empty() || holder.is_empty() {
            return Ok(false);
        }
        if holder.len() > MAX_COMPRESSION_LOCK_HOLDER_BYTES {
            return Err(HermesError::Validation(format!(
                "compression lock holder must not exceed {MAX_COMPRESSION_LOCK_HOLDER_BYTES} bytes"
            )));
        }
        if ttl_seconds == 0 {
            return Ok(false);
        }
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let now = OffsetDateTime::now_utc();
        let now_ms = wall_unix_millis(now)?;
        let expires_at = now_ms
            .checked_add(
                i64::try_from(ttl_seconds.saturating_mul(1000)).map_err(|_| {
                    HermesError::Validation("compression lock ttl overflow".to_owned())
                })?,
            )
            .ok_or_else(|| HermesError::Validation("compression lock ttl overflow".to_owned()))?;
        transaction
            .execute(
                "DELETE FROM session_compression_locks \
                 WHERE session_id = ?1 AND expires_at <= ?2",
                params![session_id.as_str(), now_ms],
            )
            .storage()?;
        transaction
            .execute(
                "INSERT OR IGNORE INTO session_compression_locks \
                 (session_id, holder, acquired_at, expires_at) VALUES (?1, ?2, ?3, ?4)",
                params![session_id.as_str(), holder, encode_time(now), expires_at],
            )
            .storage()?;
        let owner: Option<String> = transaction
            .query_row(
                "SELECT holder FROM session_compression_locks WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        transaction.commit().storage()?;
        Ok(owner.as_deref() == Some(holder))
    }

    /// Extend this session's compression lease while `holder` still owns it
    /// live.
    ///
    /// Only a row naming `holder` whose `expires_at` is still in the future is
    /// extended, and the wall clock is read only after the connection lock is
    /// held so a stalled refresh never extends against a stale reading. A zero
    /// TTL is refused outright: it would rewrite the row as already expired.
    /// Once a lease expires, readers already treat the session as clear, so a
    /// refresher that stalled past its TTL has lost the lease for good:
    /// reviving the row would let a stale attempt commit over history another
    /// turn already loaded. A missing, foreign, or expired lease fails with
    /// [`HermesError::Conflict`] and the row is left untouched.
    pub fn refresh_compression_lock(
        &self,
        session_id: &SessionId,
        holder: &str,
        ttl_seconds: u64,
    ) -> HermesResult<()> {
        if session_id.as_str().is_empty() || holder.is_empty() {
            return Err(HermesError::Validation(
                "compression lock refresh requires a session id and holder".to_owned(),
            ));
        }
        if ttl_seconds == 0 {
            return Err(HermesError::Validation(
                "compression lock refresh requires a positive ttl".to_owned(),
            ));
        }
        let connection = self.lock()?;
        let now_ms = wall_unix_millis(OffsetDateTime::now_utc())?;
        let expires_at = now_ms
            .checked_add(
                i64::try_from(ttl_seconds.saturating_mul(1000)).map_err(|_| {
                    HermesError::Validation("compression lock ttl overflow".to_owned())
                })?,
            )
            .ok_or_else(|| HermesError::Validation("compression lock ttl overflow".to_owned()))?;
        let changed = connection
            .execute(
                "UPDATE session_compression_locks SET expires_at = ?3 \
                 WHERE session_id = ?1 AND holder = ?2 AND expires_at > ?4",
                params![session_id.as_str(), holder, expires_at, now_ms],
            )
            .storage()?;
        if changed != 1 {
            return Err(HermesError::Conflict(format!(
                "compression lease for session {session_id} is lost or expired"
            )));
        }
        Ok(())
    }

    /// Release this session's compression lease, but only when `holder` still
    /// owns it. Returns whether a row was removed.
    pub fn release_compression_lock(
        &self,
        session_id: &SessionId,
        holder: &str,
    ) -> HermesResult<bool> {
        if session_id.as_str().is_empty() || holder.is_empty() {
            return Ok(false);
        }
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM session_compression_locks \
                 WHERE session_id = ?1 AND holder = ?2",
                params![session_id.as_str(), holder],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// The live compression lease holder for this session, if any.
    ///
    /// A row whose `expires_at` has passed reads as clear even before it is
    /// reclaimed: the lock it describes is already lost to its holder.
    pub fn compression_lock_holder(&self, session_id: &SessionId) -> HermesResult<Option<String>> {
        if session_id.as_str().is_empty() {
            return Ok(None);
        }
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT holder FROM session_compression_locks \
                 WHERE session_id = ?1 AND expires_at > ?2",
                params![
                    session_id.as_str(),
                    wall_unix_millis(OffsetDateTime::now_utc())?
                ],
                |row| row.get(0),
            )
            .optional()
            .storage()
    }

    /// The session transcript's high-water row id: the newest live row's id,
    /// or zero when the session has no rows.
    ///
    /// A compressor that summarizes in place reads this before it starts, then
    /// passes it back as the watermark of its
    /// [`Self::replace_messages_in_place_compressed`] commit, fencing every
    /// row appended after the capture outside its coverage.
    pub fn active_transcript_watermark(&self, session_id: &SessionId) -> HermesResult<i64> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .storage()
    }

    /// Search root-session message content using FTS5 with a LIKE fallback.
    ///
    /// Child-worker transcripts are excluded in both query paths. Query text is
    /// reduced to quoted alphanumeric tokens before being passed to FTS5, so
    /// punctuation and other operator-looking input cannot produce
    /// a malformed MATCH expression. If no tokens remain, a literal LIKE lookup
    /// is used instead. Both paths truncate the snippet inside SQL before a
    /// row is materialized, so a match sitting next to a multi-megabyte token
    /// cannot allocate that token into memory. When SQLite reports corruption
    /// scoped to the `messages_fts` index itself during the FTS query, the
    /// index is checked under the write lock and rebuilt from the intact
    /// messages only when the damage remains ([`StateStore::repair_fts_index`]),
    /// then the query is retried before failing.
    pub fn search_sessions(&self, query: &str, limit: usize) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(None, query, limit, None)
    }

    /// Search root-session message content, keeping only sessions `scope`
    /// admits (judged on their stored platform, sender, and chat origin
    /// columns).
    ///
    /// The predicate is applied inside SQL before `LIMIT`, so an out-of-scope
    /// session's matches are neither exposed nor able to crowd out the
    /// caller's own results. `None` keeps every root session.
    pub fn search_sessions_scoped(
        &self,
        query: &str,
        limit: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(None, query, limit, scope)
    }

    /// Search a single session's transcript using SQLite FTS5, falling back to a
    /// literal LIKE lookup when no searchable tokens remain.
    ///
    /// This is the deliberate exception to root-only discovery: the named root or
    /// child session is matched exactly, never by parent lineage. Filtering occurs
    /// inside SQL prior to `LIMIT` so matches in other sessions are neither exposed
    /// nor able to crowd out the caller's own results.
    ///
    /// This lookup does not apply a sender scope. Callers serving user-facing
    /// requests must enforce `SenderScope` themselves or use
    /// [`StateStore::search_sessions_scoped`].
    pub fn search_session(
        &self,
        session_id: &SessionId,
        query: &str,
        limit: usize,
    ) -> HermesResult<Vec<SearchHit>> {
        self.search_sessions_inner(Some(session_id), query, limit, None)
    }

    fn search_sessions_inner(
        &self,
        session_filter: Option<&SessionId>,
        query: &str,
        limit: usize,
        scope: Option<&SenderScope>,
    ) -> HermesResult<Vec<SearchHit>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = bounded_list_limit(limit);
        let scoped_id = session_filter.map(SessionId::as_str);
        let (scope_sql, scope_params) = sender_scope_predicate(scope, "s", 5);
        let probe_len = usize_to_i64(MAX_LIKE_SNIPPET_CHARS.saturating_add(1))?;
        if let Some(fts_query) = sanitize_fts_query(query) {
            let sql = fts_search_sql(&scope_sql);
            // The raw rusqlite error is kept so FTS-scoped corruption stays
            // classifiable by SQLite result code before it becomes a message.
            let first = {
                let connection = self.lock()?;
                fts_search_rows(
                    &connection,
                    &sql,
                    &fts_query,
                    scoped_id,
                    limit,
                    probe_len,
                    &scope_params,
                )
            };
            let mut hits = match first {
                Ok(hits) => hits,
                Err(error) if is_fts_scoped_corruption_error(&error) => {
                    // SQLite scoped the corruption to the `messages_fts` index
                    // itself, so the stored messages are sound. A sibling
                    // connection may already have rebuilt the index while this
                    // call waited for the write lock, so check first and only
                    // rebuild when damage remains. One repair, one retry -
                    // bounded, and scoped to this store's own search-index
                    // objects.
                    debug!(
                        error = %error,
                        "search hit corruption in the FTS index; checking messages_fts"
                    );
                    self.repair_fts_index_if_damaged()?;
                    let connection = self.lock()?;
                    fts_search_rows(
                        &connection,
                        &sql,
                        &fts_query,
                        scoped_id,
                        limit,
                        probe_len,
                        &scope_params,
                    )
                    .storage()?
                }
                Err(error) => return Err(HermesError::Storage(error.to_string())),
            };
            for hit in &mut hits {
                truncate_snippet_in_place(&mut hit.snippet, MAX_LIKE_SNIPPET_CHARS);
            }
            return Ok(hits);
        }

        debug!(
            query_len = query.len(),
            "FTS query had no searchable tokens; using LIKE fallback"
        );
        let escaped = escape_like(query);
        let pattern = format!("%{escaped}%");
        let connection = self.lock()?;
        let mut statement = connection
            .prepare(&format!(
                "SELECT m.id, m.session_id, s.title, m.role, m.created_at,
                        substr(m.content, 1, ?4), 0.0
                 FROM messages m
                 JOIN sessions s ON s.id = m.session_id
                 WHERE m.content LIKE ?1 ESCAPE '\\'
                   AND ((?2 IS NULL AND s.parent_session_id IS NULL)
                        OR (?2 IS NOT NULL AND m.session_id = ?2))
                   AND {scope_sql}
                 ORDER BY m.id DESC
                 LIMIT ?3",
            ))
            .storage()?;
        let mut bound: Vec<&dyn rusqlite::ToSql> = vec![&pattern, &scoped_id, &limit, &probe_len];
        bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
        let rows = statement
            .query_map(bound.as_slice(), search_hit_from_row)
            .storage()?;
        let mut hits = rows.collect::<rusqlite::Result<Vec<_>>>().storage()?;
        for hit in &mut hits {
            truncate_snippet_in_place(&mut hit.snippet, MAX_LIKE_SNIPPET_CHARS);
        }
        Ok(hits)
    }

    /// Search transcript messages across one or more sessions.
    ///
    /// With `compacted_only` true, only compaction-archived originals are
    /// searched; each owner gets its own page (`limit` / `offset`) and the
    /// pages are joined in owner order after one grouped full-text pass.
    /// Otherwise live rows and archived originals are searched together, one
    /// hit per logical message, ordered by `sort`.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    #[allow(clippy::too_many_arguments)]
    pub fn search_messages(
        &self,
        query: &str,
        session_ids: Option<&[SessionId]>,
        role_filter: Option<&[String]>,
        limit: usize,
        offset: usize,
        sort: SearchSort,
        scope: Option<&SenderScope>,
        compacted_only: bool,
    ) -> HermesResult<Vec<SearchHit>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let connection = self.lock()?;
        let mut visibility_cache: BTreeMap<String, Arc<BTreeSet<i64>>> = BTreeMap::new();
        if compacted_only {
            let Some(owners) = session_ids else {
                return Ok(Vec::new());
            };
            if owners.is_empty() {
                return Ok(Vec::new());
            }
            let raw = query_search_source(
                &connection,
                true,
                query,
                SearchOwners::List(owners),
                role_filter,
                scope,
                false,
            )?;
            let mut grouped: BTreeMap<String, Vec<RawSearchHit>> = BTreeMap::new();
            for candidate in raw {
                let visible = recall_visible_id_cached(
                    &connection,
                    &candidate.hit.session_id,
                    &mut visibility_cache,
                )?;
                if !visible.contains(&candidate.hit.message_id) {
                    continue;
                }
                grouped
                    .entry(candidate.hit.session_id.as_str().to_owned())
                    .or_default()
                    .push(candidate);
            }
            let mut out = Vec::new();
            let mut seen = BTreeSet::new();
            for owner in owners {
                if !seen.insert(owner.as_str().to_owned()) {
                    continue;
                }
                if !grouped.contains_key(owner.as_str()) {
                    let single = std::slice::from_ref(owner);
                    let retry = query_search_source(
                        &connection,
                        true,
                        query,
                        SearchOwners::List(single),
                        role_filter,
                        scope,
                        true,
                    )?;
                    for candidate in retry {
                        let visible = recall_visible_id_cached(
                            &connection,
                            &candidate.hit.session_id,
                            &mut visibility_cache,
                        )?;
                        if visible.contains(&candidate.hit.message_id) {
                            grouped
                                .entry(candidate.hit.session_id.as_str().to_owned())
                                .or_default()
                                .push(candidate);
                        }
                    }
                }
                let page = grouped.remove(owner.as_str()).unwrap_or_default();
                let mut page = dedupe_raw_hits(page);
                sort_raw_hits(&mut page, sort);
                out.extend(
                    page.into_iter()
                        .skip(offset)
                        .take(limit)
                        .map(|candidate| candidate.hit),
                );
            }
            return Ok(out);
        }
        let raw = match session_ids {
            Some(owners) => {
                if owners.is_empty() {
                    return Ok(Vec::new());
                }
                let mut combined = query_search_source(
                    &connection,
                    false,
                    query,
                    SearchOwners::List(owners),
                    role_filter,
                    scope,
                    false,
                )?;
                combined.extend(query_search_source(
                    &connection,
                    true,
                    query,
                    SearchOwners::List(owners),
                    role_filter,
                    scope,
                    false,
                )?);
                combined
            }
            None => query_search_source(
                &connection,
                false,
                query,
                SearchOwners::Roots,
                role_filter,
                scope,
                false,
            )?,
        };
        let mut visible_raw = Vec::new();
        for candidate in raw {
            let visible = recall_visible_id_cached(
                &connection,
                &candidate.hit.session_id,
                &mut visibility_cache,
            )?;
            if visible.contains(&candidate.hit.message_id) {
                visible_raw.push(candidate);
            }
        }
        let mut deduped = dedupe_raw_hits(visible_raw);
        sort_raw_hits(&mut deduped, sort);
        Ok(deduped
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(|candidate| candidate.hit)
            .collect())
    }

    /// Recall rows on both sides of an anchor row id, optionally excluding
    /// undone messages before counting while keeping compaction-retired
    /// originals.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    pub fn read_around(
        &self,
        session_id: &SessionId,
        anchor: i64,
        window: usize,
        exclude_rewound: bool,
    ) -> HermesResult<AnchoredWindow> {
        let connection = self.lock()?;
        let rows = if exclude_rewound {
            visible_recall_rows_on(&connection, session_id)?
        } else {
            load_recall_rows_on(&connection, session_id)?
        };
        let Some(anchor_index) = rows.iter().position(|row| row.id == anchor) else {
            return Ok(AnchoredWindow::default());
        };
        let before_start = anchor_index.saturating_sub(window);
        let after_end = anchor_index
            .saturating_add(1)
            .saturating_add(window)
            .min(rows.len());
        let window_rows = rows[before_start..after_end]
            .iter()
            .map(RecallRow::stored)
            .collect();
        Ok(AnchoredWindow {
            window: window_rows,
            before: anchor_index.saturating_sub(before_start),
            after: after_end.saturating_sub(anchor_index.saturating_add(1)),
        })
    }

    /// Anchored window filtered to `keep_roles` (the anchor is always kept)
    /// plus leading and trailing session bookends.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    #[allow(clippy::too_many_arguments)]
    pub fn read_anchored_view(
        &self,
        session_id: &SessionId,
        anchor: i64,
        window: usize,
        bookend: usize,
        keep_roles: Option<&[String]>,
        exclude_rewound: bool,
    ) -> HermesResult<AnchoredView> {
        let connection = self.lock()?;
        let rows = if exclude_rewound {
            visible_recall_rows_on(&connection, session_id)?
        } else {
            load_recall_rows_on(&connection, session_id)?
        };
        Ok(anchored_view_from_rows(
            &rows, anchor, window, bookend, keep_roles,
        ))
    }

    /// Hydrate several anchors of one session from a single visibility and
    /// transcript load.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    #[allow(clippy::too_many_arguments)]
    pub fn read_anchored_views(
        &self,
        session_id: &SessionId,
        anchors: &[i64],
        window: usize,
        bookend: usize,
        keep_roles: Option<&[String]>,
        exclude_rewound: bool,
    ) -> HermesResult<BTreeMap<i64, AnchoredView>> {
        let mut views = BTreeMap::new();
        if anchors.is_empty() {
            return Ok(views);
        }
        let connection = self.lock()?;
        let rows = if exclude_rewound {
            visible_recall_rows_on(&connection, session_id)?
        } else {
            load_recall_rows_on(&connection, session_id)?
        };
        for anchor in anchors {
            views.insert(
                *anchor,
                anchored_view_from_rows(&rows, *anchor, window, bookend, keep_roles),
            );
        }
        Ok(views)
    }

    /// First recallable id after the missing anchor, otherwise the last
    /// recallable id; `None` when the session has no recallable row.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    pub fn nearest_recall_id(
        &self,
        session_id: &SessionId,
        anchor: i64,
    ) -> HermesResult<Option<i64>> {
        let connection = self.lock()?;
        let rows = visible_recall_rows_on(&connection, session_id)?;
        Ok(rows
            .iter()
            .find(|row| row.id > anchor)
            .or_else(|| rows.last())
            .map(|row| row.id))
    }

    /// The session owning a stored or taken-back row id, if any.
    ///
    /// # Errors
    ///
    /// Returns storage errors for a failed lookup.
    pub fn message_owner(&self, message_id: i64) -> HermesResult<Option<SessionId>> {
        let connection = self.lock()?;
        let owner: Option<String> = connection
            .query_row(
                "SELECT session_id FROM messages WHERE id = ?1
                 UNION ALL
                 SELECT session_id FROM messages_archive WHERE original_id = ?1
                 UNION ALL
                 SELECT session_id FROM removed_message_identities WHERE row_id = ?1
                 LIMIT 1",
                params![message_id],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        Ok(owner.map(SessionId))
    }

    /// The human prompts first stored after `message_id`'s message, oldest
    /// first and once each, through compaction copies, with the user's own
    /// words as content. Prompts whose newest stored copy was undone are left
    /// out; a foreign message yields an empty result.
    ///
    /// Without a uid lookup (no index and an incomplete side table), the
    /// prompt list fails closed and returns empty rather than scanning the
    /// session once per copy.
    ///
    /// # Errors
    ///
    /// Returns storage errors for failed reads or malformed stored rows.
    pub fn read_later_prompts(
        &self,
        session_id: &SessionId,
        message_id: i64,
        limit: usize,
    ) -> HermesResult<Vec<StoredMessage>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let connection = self.lock()?;
        // Without a uid lookup every copy lookup would scan the session, so
        // the prompt list stays empty until the side table walk is done.
        if !uid_lookup_available(&connection)? {
            return Ok(Vec::new());
        }
        let rows = visible_recall_rows_on(&connection, session_id)?;
        let mut groups: BTreeMap<String, Vec<&RecallRow>> = BTreeMap::new();
        for row in &rows {
            let key = row
                .message
                .uid
                .as_deref()
                .filter(|uid| !uid.is_empty())
                .map_or_else(|| format!("row:{}", row.id), |uid| format!("uid:{uid}"));
            groups.entry(key).or_default().push(row);
        }
        let Some(anchor_group) = groups
            .values()
            .find(|group| group.iter().any(|row| row.id == message_id))
        else {
            return Ok(Vec::new());
        };
        let anchor_first = anchor_group
            .iter()
            .map(|row| row.id)
            .min()
            .unwrap_or(message_id);
        let mut ordered: Vec<(i64, &Vec<&RecallRow>)> = groups
            .values()
            .filter_map(|group| {
                let first = group.iter().map(|row| row.id).min()?;
                (first > anchor_first).then_some((first, group))
            })
            .collect();
        ordered.sort_by_key(|(first, _)| *first);
        let mut out = Vec::new();
        for (_, group) in ordered {
            let Some(newest) = group.iter().max_by_key(|row| row.id) else {
                continue;
            };
            if newest.message.role != Role::User {
                continue;
            }
            let text = user_prompt_text(&newest.message);
            if text.trim().is_empty() {
                continue;
            }
            let mut message = newest.message.clone();
            message.content = text;
            out.push(StoredMessage {
                id: newest.id,
                session_id: session_id.clone(),
                message,
                visibility: newest.visibility,
            });
            if out.len() >= limit {
                break;
            }
        }
        Ok(out)
    }

    /// Insert or update a memory entry, returning its canonical stored form.
    pub fn upsert_memory(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
    ) -> HermesResult<MemoryEntry> {
        self.upsert_memory_inner(scope, key, content, tags, None)
    }

    /// Insert or update a memory entry while enforcing `max_entries` atomically
    /// inside an `IMMEDIATE` transaction for brand-new `(scope, key)` pairs.
    ///
    /// Updating an already-stored `(scope, key)` remains permitted even when the
    /// table is at capacity.
    pub fn upsert_memory_bounded(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
        max_entries: usize,
    ) -> HermesResult<MemoryEntry> {
        self.upsert_memory_inner(scope, key, content, tags, Some(max_entries))
    }

    fn upsert_memory_inner(
        &self,
        scope: MemoryScope,
        key: &str,
        content: &str,
        tags: &[String],
        max_entries: Option<usize>,
    ) -> HermesResult<MemoryEntry> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        if let Some(limit) = max_entries {
            let exists: bool = transaction
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM memories WHERE scope = ?1 AND key = ?2)",
                    params![scope.as_str(), key],
                    |row| row.get(0),
                )
                .storage()?;
            if !exists {
                let count: i64 = transaction
                    .query_row("SELECT COUNT(*) FROM memories", [], |row| row.get(0))
                    .storage()?;
                let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
                if count >= limit_i64 {
                    return Err(HermesError::Validation(format!(
                        "memory entry limit of {limit} reached"
                    )));
                }
            }
        }
        let now = encode_time(OffsetDateTime::now_utc());
        let tags_json = serde_json::to_string(tags)?;
        let id = Uuid::new_v4().to_string();
        transaction
            .execute(
                "INSERT INTO memories (id, scope, key, content, tags_json, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(scope, key) DO UPDATE SET
                     content = excluded.content,
                     tags_json = excluded.tags_json,
                     updated_at = excluded.updated_at",
                params![id, scope.as_str(), key, content, tags_json, now],
            )
            .storage()?;
        let query = format!("SELECT {MEMORY_COLUMNS} FROM memories WHERE scope = ?1 AND key = ?2");
        let entry = transaction
            .query_row(&query, params![scope.as_str(), key], memory_from_row)
            .storage()?;
        transaction.commit().storage()?;
        Ok(entry)
    }

    /// List up to 10,000 memory entries, optionally filtered by scope.
    pub fn list_memory(&self, scope: Option<MemoryScope>) -> HermesResult<Vec<MemoryEntry>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE (?1 IS NULL OR scope = ?1) \
             ORDER BY scope ASC, updated_at DESC, key ASC LIMIT {MAX_LIST_ROWS}"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![scope.map(MemoryScope::as_str)], memory_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// List up to `limit` memory entries whose cumulative approximate field
    /// bytes do not exceed `max_bytes`, optionally filtered by scope.
    ///
    /// Enforces `LIMIT` in SQL so callers never scan or materialize the entire
    /// `memories` table. Returns an empty vector when `limit == 0` or
    /// `max_bytes == 0`.
    pub fn list_memory_bounded(
        &self,
        scope: Option<MemoryScope>,
        limit: usize,
        max_bytes: usize,
    ) -> HermesResult<Vec<MemoryEntry>> {
        if limit == 0 || max_bytes == 0 {
            return Ok(Vec::new());
        }
        let sql_limit = bounded_list_limit(limit);
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE (?1 IS NULL OR scope = ?1) \
             ORDER BY scope ASC, updated_at DESC, key ASC \
             LIMIT ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(
                params![scope.map(MemoryScope::as_str), sql_limit],
                memory_from_row,
            )
            .storage()?;
        let mut entries = Vec::new();
        let mut used_bytes = 0_usize;
        for row in rows {
            let entry = row.storage()?;
            let entry_bytes = approx_memory_bytes(&entry);
            if used_bytes.saturating_add(entry_bytes) > max_bytes {
                break;
            }
            used_bytes = used_bytes.saturating_add(entry_bytes);
            entries.push(entry);
        }
        Ok(entries)
    }

    /// Delete a scoped memory entry, returning whether it existed.
    pub fn delete_memory(&self, scope: MemoryScope, key: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM memories WHERE scope = ?1 AND key = ?2",
                params![scope.as_str(), key],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Search memory keys, content, and tags using a literal LIKE match.
    pub fn search_memory(&self, query: &str, limit: usize) -> HermesResult<Vec<MemoryEntry>> {
        let query = query.trim();
        if query.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let limit = bounded_list_limit(limit);
        let escaped = escape_like(query);
        let pattern = format!("%{escaped}%");
        let connection = self.lock()?;
        let sql = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             WHERE LOWER(content) LIKE LOWER(?1) ESCAPE '\\' \
                OR LOWER(key) LIKE LOWER(?1) ESCAPE '\\' \
                OR LOWER(tags_json) LIKE LOWER(?1) ESCAPE '\\' \
             ORDER BY updated_at DESC, scope ASC, key ASC LIMIT ?2"
        );
        let mut statement = connection.prepare(&sql).storage()?;
        let rows = statement
            .query_map(params![pattern, limit], memory_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Render up to `max_entries` memory entries as a deterministic markdown block,
    /// capped at [`MAX_MEMORY_BLOCK_BYTES`] on a valid UTF-8 boundary.
    ///
    /// Untrusted keys and content are neutralized first: keys collapse to a single
    /// line with markdown-significant characters replaced, and content lines that
    /// would start structural markdown are indented so they stay inside their
    /// memory list item instead of forging headings or sibling entries.
    pub fn render_memory_block(&self, max_entries: usize) -> HermesResult<String> {
        self.render_memory_block_with_budget(max_entries, MAX_MEMORY_BLOCK_BYTES)
    }

    pub(crate) fn render_memory_block_with_budget(
        &self,
        max_entries: usize,
        max_bytes: usize,
    ) -> HermesResult<String> {
        if !self.memory_enabled() || max_entries == 0 || max_bytes == 0 {
            return Ok(String::new());
        }
        let limit = bounded_list_limit(max_entries);
        let mut output = String::new();
        let mut active_scope = None;
        let connection = self.lock()?;
        let query = format!(
            "SELECT {MEMORY_COLUMNS} FROM memories \
             ORDER BY scope ASC, updated_at DESC, key ASC LIMIT ?1"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![limit], memory_from_row)
            .storage()?;
        for row in rows {
            let entry = row.storage()?;
            if output.is_empty() {
                output.push_str("# Memory");
                if output.len() > max_bytes {
                    output.truncate(output.floor_char_boundary(max_bytes));
                    return Ok(output);
                }
            }
            let key = sanitize_memory_key(&entry.key);
            let content = sanitize_memory_content(&entry.content);
            let body = content.trim();
            let mut prefix = String::new();
            if active_scope != Some(entry.scope) {
                let heading = match entry.scope {
                    MemoryScope::Agent => "Agent",
                    MemoryScope::User => "User",
                };
                prefix.push_str("\n\n## ");
                prefix.push_str(heading);
            }
            prefix.push_str("\n- **");
            prefix.push_str(&key);
            prefix.push_str("**: ");
            if output
                .len()
                .saturating_add(prefix.len())
                .saturating_add(body.len())
                <= max_bytes
            {
                output.push_str(&prefix);
                output.push_str(body);
                active_scope = Some(entry.scope);
                continue;
            }
            let ellipsis = "...";
            let min_needed = output
                .len()
                .saturating_add(prefix.len())
                .saturating_add(ellipsis.len());
            if min_needed <= max_bytes {
                let remaining = max_bytes - min_needed;
                let cut = body.floor_char_boundary(remaining);
                output.push_str(&prefix);
                output.push_str(&body[..cut]);
                output.push_str(ellipsis);
            }
            break;
        }
        Ok(output)
    }

    /// Insert or update a cron job definition.
    pub fn upsert_cron_job(&self, job: &CronJobRecord) -> HermesResult<()> {
        let connection = self.lock()?;
        execute_upsert_cron_job(&connection, job)
    }

    /// Atomically update a cron job's enabled state and next occurrence.
    ///
    /// Returns `false` when the job does not exist. Execution metadata is left unchanged.
    pub fn set_cron_job_enabled(
        &self,
        id: &str,
        enabled: bool,
        next_run_at: Option<OffsetDateTime>,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        let enabled = i64::from(enabled);
        let next_run_at = next_run_at.map(encode_time);
        let updated = connection
            .execute(
                "UPDATE cron_jobs SET enabled = ?2, next_run_at = ?3, \
                 schedule_generation = schedule_generation + 1 WHERE id = ?1",
                params![id, enabled, next_run_at],
            )
            .storage()?;
        Ok(updated > 0)
    }

    /// Atomically insert or update a cron job inside an `IMMEDIATE` transaction while enforcing
    /// global (`max_total`) and per-session (`max_per_target`, for `Some(target)`) caps.
    ///
    /// Updating an existing job ID in place remains permitted even when a cap is reached; moving
    /// an existing job onto a different `target` still checks `max_per_target` on the destination.
    pub fn upsert_cron_job_bounded(
        &self,
        job: &CronJobRecord,
        max_total: usize,
        max_per_target: usize,
    ) -> HermesResult<()> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let existing_target: Option<Option<String>> = transaction
            .query_row(
                "SELECT target FROM cron_jobs WHERE id = ?1",
                params![job.id],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        let is_new = existing_target.is_none();
        if is_new {
            let total: i64 = transaction
                .query_row("SELECT COUNT(*) FROM cron_jobs", [], |row| row.get(0))
                .storage()?;
            let total_limit = i64::try_from(max_total).unwrap_or(i64::MAX);
            if total >= total_limit {
                return Err(HermesError::Validation(format!(
                    "maximum number of cron jobs ({max_total}) reached"
                )));
            }
        }
        let target_changed = existing_target
            .as_ref()
            .is_none_or(|old| old.as_deref() != job.target.as_deref());
        if target_changed && let Some(target) = job.target.as_deref() {
            let per_target: i64 = transaction
                .query_row(
                    "SELECT COUNT(*) FROM cron_jobs WHERE target = ?1",
                    params![target],
                    |row| row.get(0),
                )
                .storage()?;
            let target_limit = i64::try_from(max_per_target).unwrap_or(i64::MAX);
            if per_target >= target_limit {
                return Err(HermesError::Validation(format!(
                    "cron job limit of {max_per_target} per session reached"
                )));
            }
        }
        execute_upsert_cron_job(&transaction, job)?;
        transaction.commit().storage()?;
        Ok(())
    }

    /// Look up a cron job by ID.
    pub fn get_cron_job(&self, id: &str) -> HermesResult<Option<CronJobRecord>> {
        let connection = self.lock()?;
        let query = format!("SELECT {CRON_JOB_COLUMNS} FROM cron_jobs WHERE id = ?1");
        connection
            .query_row(&query, params![id], cron_job_from_row)
            .optional()
            .storage()
    }

    /// List up to 10,000 configured cron jobs in creation order.
    pub fn list_cron_jobs(&self) -> HermesResult<Vec<CronJobRecord>> {
        let connection = self.lock()?;
        let query = format!(
            "SELECT {CRON_JOB_COLUMNS} FROM cron_jobs \
             ORDER BY created_at ASC, id ASC LIMIT {MAX_LIST_ROWS}"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement.query_map([], cron_job_from_row).storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Delete a cron job and all of its run records.
    pub fn delete_cron_job(&self, id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute("DELETE FROM cron_jobs WHERE id = ?1", params![id])
            .storage()?;
        Ok(changed > 0)
    }

    /// Atomically claim one enabled occurrence by advancing its schedule, generation, and
    /// cross-instance lease (`DEFAULT_CRON_LEASE_SECS`).
    ///
    /// Returns the new `schedule_generation` token when this caller claimed the
    /// occurrence, or `None` when the job was paused, deleted, already leased in flight,
    /// or claimed elsewhere.
    pub fn claim_scheduled_cron_job(
        &self,
        id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
    ) -> HermesResult<Option<i64>> {
        self.claim_scheduled_cron_job_with_lease(
            id,
            scheduled_at,
            next_run_at,
            OffsetDateTime::now_utc(),
            DEFAULT_CRON_LEASE_SECS,
        )
    }

    /// Atomically claim one enabled occurrence using an explicit reference clock `now` and
    /// lease duration `lease_secs` (passing `0` clears `in_flight_until`, e.g. when skipping
    /// a stale occurrence without executing it).
    pub fn claim_scheduled_cron_job_with_lease(
        &self,
        id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
        now: OffsetDateTime,
        lease_secs: u64,
    ) -> HermesResult<Option<i64>> {
        let scheduled_at = encode_time(scheduled_at);
        let next_run_at = encode_time(next_run_at);
        let now_encoded = encode_time(now);
        let in_flight_until = if lease_secs == 0 {
            None
        } else {
            let clamped_secs = i64::try_from(lease_secs).unwrap_or(i64::MAX);
            let delta = TimeDuration::seconds(clamped_secs);
            let until = now
                .checked_add(delta)
                .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc());
            // Keep year <= 9999 so RFC 3339 timestamps compare lexicographically in SQLite.
            let max_rfc3339 =
                OffsetDateTime::from_unix_timestamp_nanos(253_402_300_799_999_999_999_i128)
                    .unwrap_or(until);
            Some(encode_time(until.min(max_rfc3339)))
        };
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let generation = transaction
            .query_row(
                "UPDATE cron_jobs
                 SET next_run_at = ?3,
                     schedule_generation = schedule_generation + 1,
                     in_flight_until = ?5
                 WHERE id = ?1
                   AND enabled = 1
                   AND next_run_at IS ?2
                   AND (in_flight_until IS NULL OR in_flight_until <= ?4)
                 RETURNING schedule_generation",
                params![id, scheduled_at, next_run_at, now_encoded, in_flight_until],
                |row| row.get(0),
            )
            .optional()
            .storage()?;
        transaction.commit().storage()?;
        Ok(generation)
    }

    /// Whether a claimed occurrence is still enabled and owns its generation token.
    pub fn scheduled_cron_job_is_current(
        &self,
        id: &str,
        claim_generation: i64,
    ) -> HermesResult<bool> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_jobs \
                 WHERE id = ?1 AND enabled = 1 AND schedule_generation = ?2)",
                params![id, claim_generation],
                |row| row.get(0),
            )
            .storage()
    }

    /// Record a cron execution, update job status metadata, and return the row ID.
    pub fn record_cron_run(&self, run: &CronRunRecord) -> HermesResult<i64> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let exists: bool = transaction
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_jobs WHERE id = ?1)",
                params![job_id],
                |row| row.get(0),
            )
            .storage()?;
        if !exists {
            return Err(HermesError::NotFound(format!("cron job {job_id}")));
        }
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
        let changed = transaction
            .execute(
                "UPDATE cron_jobs SET last_run_at = ?2, last_status = ?3 WHERE id = ?1",
                params![job_id, started_at, run.status],
            )
            .storage()?;
        if changed == 0 {
            return Err(HermesError::NotFound(format!("cron job {job_id}")));
        }
        transaction.commit().storage()?;
        Ok(id)
    }

    /// Durably record that one whole-run delivery obligation was completely
    /// redelivered.
    ///
    /// Matching the stored job and run identifiers makes a replay idempotent:
    /// the same obligation returns `true` without rewriting its settlement,
    /// while a reused obligation identifier for a different run returns
    /// `false` and leaves the original record untouched.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the transaction, lookup, insert, or commit
    /// fails.
    pub fn settle_cron_redelivery(
        &self,
        obligation_id: &str,
        job_id: &str,
        run_id: &str,
    ) -> HermesResult<bool> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let existing: Option<(String, String)> = transaction
            .query_row(
                "SELECT job_id, run_id FROM cron_redelivery_settlements WHERE obligation_id = ?1",
                params![obligation_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()
            .storage()?;
        let settled = if let Some((stored_job, stored_run)) = existing {
            stored_job == job_id && stored_run == run_id
        } else {
            transaction
                .execute(
                    "INSERT INTO cron_redelivery_settlements \
                     (obligation_id, job_id, run_id, settled_at) VALUES (?1, ?2, ?3, ?4)",
                    params![
                        obligation_id,
                        job_id,
                        run_id,
                        encode_time(OffsetDateTime::now_utc())
                    ],
                )
                .storage()?;
            true
        };
        transaction.commit().storage()?;
        Ok(settled)
    }

    /// Return whether `obligation_id` has a durable settlement row.
    ///
    /// # Errors
    ///
    /// Returns a storage error when the lookup fails.
    pub fn is_cron_redelivery_settled(&self, obligation_id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM cron_redelivery_settlements \
                 WHERE obligation_id = ?1)",
                params![obligation_id],
                |row| row.get(0),
            )
            .storage()
    }

    /// Record a claimed occurrence, clear its `in_flight_until` lease, and retain the most recent
    /// [`MAX_CRON_RUNS_PER_JOB`] history rows.
    ///
    /// Performs the conditional `schedule_generation` update before inserting into `cron_runs`
    /// so deleted, paused, or superseded claims return `Ok(None)` without writing stale rows.
    pub fn complete_scheduled_cron_run(
        &self,
        run: &CronRunRecord,
        claim_generation: i64,
    ) -> HermesResult<Option<i64>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        let changed = transaction
            .execute(
                "UPDATE cron_jobs \
                 SET last_run_at = ?2, last_status = ?3, in_flight_until = NULL \
                 WHERE id = ?1 AND enabled = 1 AND schedule_generation = ?4",
                params![job_id, started_at, run.status, claim_generation],
            )
            .storage()?;
        if changed == 0 {
            transaction.commit().storage()?;
            return Ok(None);
        }
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
        transaction.commit().storage()?;
        Ok(Some(id))
    }

    /// Record an unusable occurrence and disable only that still-current occurrence.
    ///
    /// Performs the conditional schedule update before inserting into `cron_runs`
    /// so paused, deleted, edited, or already-failed jobs do not accrue duplicate
    /// failure history rows.
    pub fn fail_scheduled_cron_job(
        &self,
        run: &CronRunRecord,
        scheduled_at: OffsetDateTime,
    ) -> HermesResult<Option<i64>> {
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let job_id = run.job_id.as_str();
        let started_at = encode_time(run.started_at);
        let finished_at = run.finished_at.map(encode_time);
        let expected_occurrence = encode_time(scheduled_at);
        let changed = transaction
            .execute(
                "UPDATE cron_jobs \
                 SET last_run_at = ?2, last_status = ?3, next_run_at = NULL, \
                     in_flight_until = NULL, schedule_generation = schedule_generation + 1 \
                 WHERE id = ?1 AND enabled = 1 AND next_run_at IS ?4",
                params![job_id, started_at, run.status, expected_occurrence],
            )
            .storage()?;
        if changed == 0 {
            transaction.commit().storage()?;
            return Ok(None);
        }
        transaction
            .execute(
                "INSERT INTO cron_runs (
                    job_id, started_at, finished_at, status, summary
                ) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![job_id, started_at, finished_at, run.status, run.summary],
            )
            .storage()?;
        let id = transaction.last_insert_rowid();
        prune_cron_runs_for_job(&transaction, job_id, MAX_CRON_RUNS_PER_JOB)?;
        transaction.commit().storage()?;
        Ok(Some(id))
    }

    /// List recent cron runs for a job, newest first.
    pub fn list_cron_runs(&self, job_id: &str, limit: usize) -> HermesResult<Vec<CronRunRecord>> {
        let limit = bounded_list_limit(limit);
        let connection = self.lock()?;
        let query = format!(
            "SELECT {CRON_RUN_COLUMNS} FROM cron_runs \
             WHERE job_id = ?1 ORDER BY started_at DESC, id DESC LIMIT ?2"
        );
        let mut statement = connection.prepare(&query).storage()?;
        let rows = statement
            .query_map(params![job_id, limit], cron_run_from_row)
            .storage()?;
        rows.collect::<rusqlite::Result<Vec<_>>>().storage()
    }

    /// Load the automatic re-run ladder state parked for a cron job.
    ///
    /// Returns `None` when no re-run is parked for the job, which is also the
    /// case once the job was deleted: its row goes with it.
    pub fn load_cron_unreachable_retry(
        &self,
        job_id: &str,
    ) -> HermesResult<Option<CronUnreachableRetryRecord>> {
        let connection = self.lock()?;
        connection
            .query_row(
                "SELECT job_id, attempt, next_retry_at, natural_next_run_at, updated_at \
                 FROM cron_unreachable_retries WHERE job_id = ?1",
                params![job_id],
                cron_unreachable_retry_from_row,
            )
            .optional()
            .storage()
    }

    /// Insert or replace the automatic re-run ladder state of a cron job.
    ///
    /// The single upsert is atomic, and at most one row ever exists per job.
    /// A negative `attempt`, an empty `job_id`, or a job that does not exist
    /// is refused: the row references its job, so it can never outlive it.
    pub fn save_cron_unreachable_retry(
        &self,
        record: &CronUnreachableRetryRecord,
    ) -> HermesResult<()> {
        if record.job_id.is_empty() {
            return Err(HermesError::Validation(
                "cron unreachable retry requires a job id".to_owned(),
            ));
        }
        if record.attempt < 0 {
            return Err(HermesError::Validation(
                "cron unreachable retry attempt must not be negative".to_owned(),
            ));
        }
        let connection = self.lock()?;
        Self::upsert_cron_unreachable_retry(&connection, record)
    }

    /// Pull a cron job's occurrence ahead to a parked re-run in one transaction.
    ///
    /// The conditional schedule update lands only while `job_id` is still
    /// enabled, still points at `expected_next_run_at`, and holds no live claim
    /// lease, which is the same pull a scheduled claim performs before it parks
    /// a retry. The ladder row is upserted in the same `BEGIN IMMEDIATE`
    /// transaction:
    ///
    /// * a refused update writes neither table and returns `Ok(false)`, so a
    ///   job paused, deleted, or edited while it ran keeps the schedule it was
    ///   given;
    /// * a refused ladder row, such as one whose negative `attempt` violates
    ///   the table's check, fails the whole transaction, so the schedule update
    ///   is rolled back with it.
    ///
    /// `next_run_at` therefore never moves ahead of the durable attempt row
    /// that records why it moved, which is what lets a restarted scheduler
    /// resume the ladder instead of looping on the same pulled occurrence.
    ///
    /// The row's own admission rules stay with the ladder table: its
    /// `attempt >= 0` check and its job foreign key are the single source of
    /// truth, so a row those rules refuse aborts the paired schedule update
    /// instead of passing a check that could drift from the schema.
    ///
    /// `now` is the instant the claim lease is compared against: a job whose
    /// lease is still live belongs to another scheduler and is left alone.
    pub fn park_cron_unreachable_retry(
        &self,
        job_id: &str,
        expected_next_run_at: OffsetDateTime,
        now: OffsetDateTime,
        retry_record: &CronUnreachableRetryRecord,
    ) -> HermesResult<bool> {
        if retry_record.job_id != job_id {
            return Err(HermesError::Validation(
                "cron unreachable retry must name the job it parks".to_owned(),
            ));
        }
        let Some(retry_at) = retry_record.next_retry_at else {
            return Err(HermesError::Validation(
                "cron unreachable retry must name the instant it parks".to_owned(),
            ));
        };
        let expected_occurrence = encode_time(expected_next_run_at);
        let retry_at = encode_time(retry_at);
        let now = encode_time(now);
        let mut connection = self.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        let changed = transaction
            .execute(
                "UPDATE cron_jobs \
                 SET next_run_at = ?3, \
                     schedule_generation = schedule_generation + 1, \
                     in_flight_until = NULL \
                 WHERE id = ?1 \
                   AND enabled = 1 \
                   AND next_run_at IS ?2 \
                   AND (in_flight_until IS NULL OR in_flight_until <= ?4)",
                params![job_id, expected_occurrence, retry_at, now],
            )
            .storage()?;
        if changed == 0 {
            transaction.rollback().storage()?;
            return Ok(false);
        }
        Self::upsert_cron_unreachable_retry(&transaction, retry_record)?;
        transaction.commit().storage()?;
        Ok(true)
    }

    /// Upsert one ladder row through `connection`.
    ///
    /// The table's own constraints, the `attempt >= 0` check and the job
    /// foreign key, decide whether the row is admissible. A caller inside a
    /// transaction therefore also gets the refusal at this statement and can
    /// rely on SQLite to roll every earlier write of the same transaction back.
    fn upsert_cron_unreachable_retry(
        connection: &Connection,
        record: &CronUnreachableRetryRecord,
    ) -> HermesResult<()> {
        let next_retry_at = record.next_retry_at.map(encode_time);
        let natural_next_run_at = record.natural_next_run_at.map(encode_time);
        let updated_at = encode_time(record.updated_at);
        connection
            .execute(
                "INSERT INTO cron_unreachable_retries (
                    job_id, attempt, next_retry_at, natural_next_run_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)
                ON CONFLICT(job_id) DO UPDATE SET
                    attempt = excluded.attempt,
                    next_retry_at = excluded.next_retry_at,
                    natural_next_run_at = excluded.natural_next_run_at,
                    updated_at = excluded.updated_at",
                params![
                    record.job_id,
                    record.attempt,
                    next_retry_at,
                    natural_next_run_at,
                    updated_at,
                ],
            )
            .storage()?;
        Ok(())
    }

    /// Drop the automatic re-run ladder state of a cron job.
    ///
    /// Returns `false` when no re-run was parked, which a repeated reset
    /// accepts as a no-op.
    pub fn clear_cron_unreachable_retry(&self, job_id: &str) -> HermesResult<bool> {
        let connection = self.lock()?;
        let changed = connection
            .execute(
                "DELETE FROM cron_unreachable_retries WHERE job_id = ?1",
                params![job_id],
            )
            .storage()?;
        Ok(changed > 0)
    }

    /// Write a consistent snapshot to `dest` using `VACUUM INTO` and atomic rename.
    ///
    /// Refuses symlink destinations and destinations that resolve to the same
    /// canonical path as, or share a Unix `(dev, ino)` identity with, the live
    /// database file or its `-wal`/`-shm`/`-journal` sidecars. The destination's
    /// parent directory is always validated through [`ensure_private_dir`]
    /// (which never tightens the current working directory itself when `dest`
    /// is a bare relative filename). The snapshot is staged inside a freshly
    /// created `0700` sibling subdirectory under a fixed-length UUID filename
    /// (avoiding both umask exposure and `ENAMETOOLONG` for long destination
    /// basenames). The staged file is tightened to `0600` via its opened
    /// descriptor before renaming into `dest`.
    pub fn backup_to(&self, dest: &Path) -> HermesResult<()> {
        if dest.file_name().is_none() {
            return Err(HermesError::Validation(format!(
                "backup destination has no file name: {}",
                dest.display()
            )));
        }
        reject_symlink_backup_dest(dest)?;
        let live_path = {
            let connection = self.lock()?;
            live_database_path(&connection)?
        };
        if let Some(live_path) = live_path {
            reject_live_database_backup_dest(dest, &live_path)?;
        }
        let explicit_parent = dest
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let parent = explicit_parent.unwrap_or(Path::new("."));
        ensure_private_dir(parent)?;
        let backup_id = Uuid::new_v4().simple();
        let staging_dir = parent.join(format!(".hermes-bak-{backup_id}"));
        create_private_staging_dir(&staging_dir)?;
        let _staging_guard = StagingDirGuard(&staging_dir);
        let temp_path = staging_dir.join(format!(".backup.{backup_id}"));
        let temp_sql = temp_path.to_str().ok_or_else(|| {
            HermesError::Validation(format!(
                "backup temporary path is not valid UTF-8: {}",
                temp_path.display()
            ))
        })?;

        let connection = self.lock()?;
        connection
            .execute("VACUUM INTO ?1", params![temp_sql])
            .storage()?;
        tighten_existing_file_mode(&temp_path, true)?;
        reject_symlink_backup_dest(dest)?;
        fs::rename(&temp_path, dest)?;
        debug!(path = %dest.display(), "wrote Hermes state backup");
        Ok(())
    }

    /// Quarantine a closed database's `-wal` sidecar and remove a regular `-shm` sidecar.
    ///
    /// Refuses with [`HermesError::Security`] when `db_path`, `<db>-wal`, or `<db>-shm`
    /// is a symbolic link, or when the `-wal` path is not a regular file. Returns
    /// `Ok(None)` when no `-wal` sidecar exists. Otherwise a cross-process lock
    /// serializes recovery and the `-wal` file is opened without following
    /// symlinks, tightened to `0600`, and atomically hard-linked in the same
    /// directory to `<db>-wal.corrupt.<unix_ts>`. When that destination already
    /// exists the call fails closed with [`HermesError::Conflict`] and leaves
    /// both sidecars untouched. The original path is removed only after its
    /// `(dev, ino)` identity is re-verified. A regular `-shm` sidecar is then
    /// removed; symbolic links are never followed.
    pub fn quarantine_wal_sidecar(db_path: &Path) -> HermesResult<Option<PathBuf>> {
        quarantine_wal_sidecar_at(db_path, OffsetDateTime::now_utc().unix_timestamp())
    }

    /// Open a short-lived query-only connection for a read that answers a
    /// waiting client.
    ///
    /// The writer connection serializes every in-process mutation, including
    /// token accounting, and may wait on SQLite's busy budget. A snapshot
    /// reader instead observes the last committed WAL snapshot with a zero
    /// busy budget, so it never queues behind that writer. In-memory stores
    /// have no second connection and fall back to the writer.
    ///
    /// The reader never attaches to anything but the writer's own file: the
    /// path is checked before and after the open - no symbolic link, a
    /// regular owner-only file with a single link, the same `(dev, ino)` the
    /// writer hardened on Unix, and clean sidecars - and the opened handle
    /// must carry Hermes' `application_id` and the writer's `database_id`, so
    /// a database swapped in only while SQLite opened the path is still
    /// refused. Any mismatch fails closed with
    /// [`HermesError::Security`]. The open is strictly `SQLITE_OPEN_READ_ONLY`
    /// with `SQLITE_OPEN_NOFOLLOW` and never retried read-write; when a
    /// platform cannot attach the WAL index read-only to the verified file,
    /// the hardened writer answers instead.
    ///
    /// The path checks use `lstat` rather than a second descriptor: closing
    /// any descriptor on the live database or its `-shm` would release the
    /// POSIX advisory locks SQLite holds on them for this process.
    pub(crate) fn snapshot_connection(&self) -> HermesResult<Option<Connection>> {
        if self.connection.is_poisoned() {
            return Err(HermesError::Storage(
                "state database connection mutex is poisoned".to_owned(),
            ));
        }
        let Some(target) = self.snapshot_target.as_ref() else {
            return Ok(None);
        };
        target.verify()?;
        let connection = match Connection::open_with_flags(
            &target.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        ) {
            Ok(connection) => connection,
            Err(error) => return target.read_only_attach_failure(&error),
        };
        target.bind_snapshot_connection(connection)
    }

    /// Open the watcher's strictly read-only snapshot connection with a real
    /// bounded busy timeout and no writer fallback.
    ///
    /// A WAL reader takes the last committed snapshot even while another
    /// connection holds an exclusive write transaction; a rollback-journal
    /// reader waits at most `busy_timeout` for its SHARED lock. Neither path
    /// ever touches the writer connection.
    fn watch_snapshot_connection(
        &self,
        busy_timeout: std::time::Duration,
    ) -> HermesResult<Connection> {
        if self.connection.is_poisoned() {
            return Err(HermesError::Storage(
                "state database connection mutex is poisoned".to_owned(),
            ));
        }
        let Some(target) = self.snapshot_target.as_ref() else {
            return Err(HermesError::Storage(
                "watcher snapshot reader requires a file-backed state store".to_owned(),
            ));
        };
        target.verify()?;
        let connection = match Connection::open_with_flags(
            &target.path,
            OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        ) {
            Ok(connection) => connection,
            Err(error) => {
                target.read_only_attach_failure_with(&error, false)?;
                return Err(HermesError::Storage(error.to_string()));
            }
        };
        target
            .bind_snapshot_connection_with_timeout(connection, busy_timeout, false)?
            .ok_or_else(|| {
                HermesError::Storage(
                    "watcher snapshot reader fell back to the writer connection".to_owned(),
                )
            })
    }

    /// Lock the database connection, converting mutex poisoning into an error.
    ///
    /// The writer connection is shared by all writes and exact reads, so a
    /// waiter uses the transcript-row write patience. A wake at least one
    /// second past the deadline is treated as the whole machine having stood
    /// still: the waiter takes one bounded extra wait of `min(late, patience)`
    /// before refusing.
    pub(crate) fn lock(&self) -> HermesResult<MutexGuard<'_, Connection>> {
        let deadline = std::time::Instant::now()
            .checked_add(WRITER_LOCK_PATIENCE)
            .ok_or_else(|| {
                HermesError::Storage(
                    "state database connection lock deadline overflowed".to_owned(),
                )
            })?;
        match acquire_writer_lock_until(&self.connection, deadline) {
            WriterLockOutcome::Acquired(guard) => Ok(guard),
            WriterLockOutcome::Poisoned => Err(HermesError::Storage(
                "state database connection mutex is poisoned".to_owned(),
            )),
            WriterLockOutcome::TimedOut => Err(HermesError::Storage(
                "state database connection mutex wait timed out".to_owned(),
            )),
        }
    }
}

/// Outcome of waiting for the in-process writer connection lock.
enum WriterLockOutcome<'a, T> {
    Acquired(MutexGuard<'a, T>),
    TimedOut,
    Poisoned,
}

/// One bounded extra wait a stalled writer-lock waiter may take.
///
/// A wake at least [`WRITER_LOCK_STALL`] past the deadline means the machine
/// stood still, so the holder could not finish either. Wait once more, as
/// long as the wake was late and never longer than the original patience; an
/// ordinary timeout retries nothing.
fn stalled_writer_wait(
    patience: std::time::Duration,
    late: std::time::Duration,
) -> Option<std::time::Duration> {
    (late >= WRITER_LOCK_STALL).then(|| late.min(patience))
}

/// Wait for a mutex until `deadline`, polling in bounded intervals.
fn try_lock_until<'a, T>(
    lock: &'a Mutex<T>,
    deadline: std::time::Instant,
    now: &mut impl FnMut() -> std::time::Instant,
    wait: &mut impl FnMut(std::time::Duration),
) -> Option<WriterLockOutcome<'a, T>> {
    loop {
        match lock.try_lock() {
            Ok(guard) => return Some(WriterLockOutcome::Acquired(guard)),
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Some(WriterLockOutcome::Poisoned);
            }
            Err(std::sync::TryLockError::WouldBlock) => {
                let current = now();
                if current >= deadline {
                    return None;
                }
                let remaining = deadline.saturating_duration_since(current);
                wait(remaining.min(WRITER_LOCK_POLL_INTERVAL));
            }
        }
    }
}

/// Take `lock` by `deadline`, allowing one bounded extra wait after a stall.
fn lock_until_with<'a, T>(
    lock: &'a Mutex<T>,
    deadline: std::time::Instant,
    now: &mut impl FnMut() -> std::time::Instant,
    wait: &mut impl FnMut(std::time::Duration),
) -> WriterLockOutcome<'a, T> {
    let patience = deadline.saturating_duration_since(now());
    if let Some(outcome) = try_lock_until(lock, deadline, now, wait) {
        return outcome;
    }
    let late = now().saturating_duration_since(deadline);
    let Some(extra_wait) = stalled_writer_wait(patience, late) else {
        return WriterLockOutcome::TimedOut;
    };
    let Some(retry_deadline) = now().checked_add(extra_wait) else {
        return WriterLockOutcome::TimedOut;
    };
    try_lock_until(lock, retry_deadline, now, wait).unwrap_or(WriterLockOutcome::TimedOut)
}

/// Acquire the writer lock by `deadline` with real time and sleeping.
fn acquire_writer_lock_until<T>(
    lock: &Mutex<T>,
    deadline: std::time::Instant,
) -> WriterLockOutcome<'_, T> {
    let mut now = std::time::Instant::now;
    let mut wait = thread::sleep;
    lock_until_with(lock, deadline, &mut now, &mut wait)
}

/// Read one session row through either the writer or a snapshot connection.
fn get_session_on(
    connection: &Connection,
    id: &SessionId,
) -> HermesResult<Option<SessionMetadata>> {
    let query = format!("SELECT {SESSION_COLUMNS} FROM sessions WHERE id = ?1");
    connection
        .query_row(&query, params![id.as_str()], session_from_row)
        .optional()
        .storage()
}

/// Read one session tool pin through either connection kind.
fn get_session_tool_pin_on(
    connection: &Connection,
    id: &SessionId,
) -> HermesResult<Option<ToolPin>> {
    let encoded = connection
        .query_row(
            "SELECT tools FROM sessions WHERE id = ?1",
            params![id.as_str()],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()
        .storage()?
        .flatten();
    encoded.as_deref().map(ToolPin::from_json).transpose()
}

/// Read one session's platform origin through either connection kind.
fn get_session_origin_on(
    connection: &Connection,
    id: &SessionId,
) -> HermesResult<Option<SessionOrigin>> {
    connection
        .query_row(
            "SELECT user_id, chat_id, chat_type FROM sessions WHERE id = ?1",
            params![id.as_str()],
            |row| {
                Ok(SessionOrigin {
                    user_id: row.get(0)?,
                    chat_id: row.get(1)?,
                    chat_type: row.get(2)?,
                })
            },
        )
        .optional()
        .storage()
}

/// Whether walking `session_id`'s parent chain reaches `owner` on one
/// connection.
///
/// The chain is bounded by `MAX_SEGMENT_LINEAGE_HOPS`; a longer or cyclic
/// chain is not lineage evidence, and a missing row ends the walk.
fn segment_lineage_reaches_on(
    connection: &Connection,
    session_id: &SessionId,
    owner: &str,
) -> HermesResult<bool> {
    let mut current = session_id.clone();
    for _ in 0..MAX_SEGMENT_LINEAGE_HOPS {
        if current.as_str() == owner {
            return Ok(true);
        }
        match get_session_on(connection, &current)? {
            Some(row) => match row.parent_session_id {
                Some(parent) => current = parent,
                None => return Ok(false),
            },
            None => return Ok(false),
        }
    }
    Ok(false)
}

/// Resolve a local session segment's logical owner through one connection.
fn local_segment_owner_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<SessionId> {
    let Some(row) = get_session_on(connection, session_id)? else {
        return Ok(session_id.clone());
    };
    let origin = get_session_origin_on(connection, session_id)?;
    let owner = origin
        .and_then(|origin| origin.chat_id)
        .map_or_else(String::new, |chat_id| chat_id.trim().to_owned());
    // A hosted-room member (bot_room) or a cron job runs on a local session
    // whose row carries that label instead of `local`, so the row's local
    // owner chat_id decides, as session authorization already does.
    let local_row = owner.starts_with(LOCAL_OWNER_PREFIX)
        || LOCAL_SESSION_SOURCES.contains(&row.platform.trim());
    if !local_row {
        return Ok(session_id.clone());
    }
    if !owner.is_empty() && session_id.as_str() == owner {
        // The caller already names the owner: a compression tip outside its
        // receipt's lineage is still the read's own business, as before this
        // mapping. Without this early return a pre-adoption tip would be
        // refused instead of read.
        return Ok(session_id.clone());
    }
    if !owner.starts_with(LOCAL_OWNER_PREFIX) {
        return Ok(session_id.clone()); // an unbound legacy row: read paths never adopt it
    }
    // A copied chat_id is not evidence that this row belongs to the owner's
    // lineage: the parent walk must reach the owner the id names.
    if !segment_lineage_reaches_on(connection, session_id, &owner)? {
        return Err(HermesError::NotFound(LOCAL_SEGMENT_REFUSED.to_owned()));
    }
    Ok(SessionId(owner))
}

/// Read one page of root sessions through either connection kind.
fn list_sessions_on(
    connection: &Connection,
    limit: i64,
    offset: i64,
) -> HermesResult<Vec<SessionMetadata>> {
    let query = StateStore::list_sessions_query();
    let mut statement = connection.prepare(&query).storage()?;
    let rows = statement
        .query_map(params![limit, offset], session_from_row)
        .storage()?;
    rows.collect::<rusqlite::Result<Vec<_>>>().storage()
}

/// Read direct child sessions through either connection kind.
fn list_child_sessions_on(
    connection: &Connection,
    parent: &SessionId,
) -> HermesResult<Vec<SessionMetadata>> {
    let query = format!(
        "SELECT {SESSION_COLUMNS} FROM sessions \
         WHERE parent_session_id = ?1 ORDER BY created_at ASC, id ASC LIMIT {MAX_LIST_ROWS}"
    );
    let mut statement = connection.prepare(&query).storage()?;
    let rows = statement
        .query_map(params![parent.as_str()], session_from_row)
        .storage()?;
    rows.collect::<rusqlite::Result<Vec<_>>>().storage()
}

/// Read bounded ends and their exact row count through one open transaction.
fn load_message_ends_on(
    connection: &Connection,
    session_id: &SessionId,
    fits: usize,
    fetch_limit: usize,
    head: usize,
    tail: usize,
) -> HermesResult<MessageEnds> {
    let first = load_messages_page_on(
        connection,
        session_id,
        None,
        0,
        fetch_limit,
        Some(MAX_LOAD_MESSAGES_BYTES),
    )?;
    // A byte-budget stop and an EOF both leave `has_more` false when the probe
    // saw no extra row, so only a complete page within the visible ends may
    // claim the whole transcript fits.
    if !first.has_more && first.messages.len() <= fits {
        let total = first.messages.len();
        return Ok(MessageEnds {
            messages: first.messages,
            total,
        });
    }
    let total = count_messages_on(connection, session_id)?;
    // If the row count fits but the byte budget stopped the prefix early, the
    // tail read covers the whole transcript so their union can be returned.
    let tail_limit = if total <= fits { total } else { tail };
    let last = load_latest_messages_on(
        connection,
        session_id,
        tail_limit,
        Some(MAX_LOAD_MESSAGES_BYTES),
    )?;
    let messages = merge_message_ends(first.messages, last, total, fits, head);
    Ok(MessageEnds { messages, total })
}

/// Give the newest tail priority in the shared byte budget, then fill the
/// remainder with the earliest non-overlapping head messages.
fn merge_message_ends(
    mut first: Vec<Message>,
    last: Vec<Message>,
    total: usize,
    fits: usize,
    head: usize,
) -> Vec<Message> {
    let last = bound_tail_to_bytes(last, MAX_LOAD_MESSAGES_BYTES);
    if total > fits {
        first.truncate(head);
    } else {
        let overlap = first.len().saturating_add(last.len()).saturating_sub(total);
        first.truncate(first.len().saturating_sub(overlap.min(first.len())));
    }
    let tail_ids: BTreeSet<&str> = last
        .iter()
        .filter_map(|message| message.uid.as_deref())
        .collect();
    first.retain(|message| {
        message
            .uid
            .as_deref()
            .is_none_or(|uid| !tail_ids.contains(uid))
    });
    let head_budget = MAX_LOAD_MESSAGES_BYTES.saturating_sub(approx_messages_bytes(&last));
    let mut messages = bound_head_to_bytes(first, head_budget);
    messages.extend(last);
    messages
}

/// Read one bounded transcript page through either connection kind.
fn load_messages_page_on(
    connection: &Connection,
    session_id: &SessionId,
    after_seq: Option<i64>,
    offset: usize,
    limit: usize,
    max_bytes: Option<usize>,
) -> HermesResult<MessagePage> {
    let cursor = after_seq.unwrap_or(i64::MIN);
    let offset = usize_to_i64(offset)?;
    let fetch_limit = usize_to_i64(limit.saturating_add(1))?;
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, message_uid, display_kind, display_metadata, created_at, seq
             FROM messages
             WHERE session_id = ?1 AND seq > ?2
             ORDER BY seq ASC, id ASC
             LIMIT ?3 OFFSET ?4",
        )
        .storage()?;
    let rows = statement
        .query_map(
            params![session_id.as_str(), cursor, fetch_limit, offset],
            |row| Ok((message_from_row(row)?, row.get::<_, i64>(10)?)),
        )
        .storage()?;
    let mut messages = Vec::new();
    let mut has_more = false;
    let mut next_after_seq = None;
    let mut used_bytes = 0_usize;
    for row in rows {
        let (message, seq) = row.storage()?;
        if messages.len() >= limit {
            has_more = true;
            break;
        }
        let message_bytes = approx_message_bytes(&message);
        if let Some(budget) = max_bytes
            && !messages.is_empty()
            && used_bytes.saturating_add(message_bytes) > budget
        {
            has_more = true;
            break;
        }
        used_bytes = used_bytes.saturating_add(message_bytes);
        next_after_seq = Some(seq);
        messages.push(message);
    }
    Ok(MessagePage {
        messages,
        has_more,
        next_after_seq,
    })
}

/// Load the last `limit` messages of `session_id`'s transcript in ascending
/// `(seq, id)` order through `connection`.
///
/// With `max_bytes`, the newest messages are kept and the scan stops before
/// an older row that would push the cumulative approximate payload past the
/// budget; at least one row is always retained when one exists.
fn load_latest_messages_on(
    connection: &Connection,
    session_id: &SessionId,
    limit: usize,
    max_bytes: Option<usize>,
) -> HermesResult<Vec<Message>> {
    let fetch_limit = usize_to_i64(limit)?;
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, message_uid, display_kind, display_metadata, created_at
             FROM messages
             WHERE session_id = ?1
             ORDER BY seq DESC, id DESC
             LIMIT ?2",
        )
        .storage()?;
    let rows = statement
        .query_map(params![session_id.as_str(), fetch_limit], message_from_row)
        .storage()?;
    let mut messages = Vec::new();
    let mut used_bytes = 0_usize;
    for row in rows {
        let message = row.storage()?;
        let message_bytes = approx_message_bytes(&message);
        if let Some(budget) = max_bytes
            && !messages.is_empty()
            && used_bytes.saturating_add(message_bytes) > budget
        {
            break;
        }
        used_bytes = used_bytes.saturating_add(message_bytes);
        messages.push(message);
    }
    // The descending scan is reversed into the transcript order readers use.
    messages.reverse();
    Ok(messages)
}

/// Approximate serialized bytes of `messages`.
fn approx_messages_bytes(messages: &[Message]) -> usize {
    messages
        .iter()
        .map(approx_message_bytes)
        .fold(0_usize, usize::saturating_add)
}

/// Keep the earliest messages whose cumulative approximate bytes fit
/// `budget`, dropping from the inner end.
fn bound_head_to_bytes(mut messages: Vec<Message>, budget: usize) -> Vec<Message> {
    let mut used_bytes = approx_messages_bytes(&messages);
    while used_bytes > budget {
        let Some(message) = messages.pop() else {
            break;
        };
        used_bytes = used_bytes.saturating_sub(approx_message_bytes(&message));
    }
    messages
}

/// Keep the latest messages whose cumulative approximate bytes fit `budget`,
/// dropping from the oldest end.
fn bound_tail_to_bytes(mut messages: Vec<Message>, budget: usize) -> Vec<Message> {
    let mut used_bytes = approx_messages_bytes(&messages);
    let mut first_kept = 0_usize;
    while used_bytes > budget && first_kept < messages.len() {
        used_bytes = used_bytes.saturating_sub(approx_message_bytes(&messages[first_kept]));
        first_kept += 1;
    }
    if first_kept > 0 {
        messages = messages.split_off(first_kept);
    }
    messages
}

/// Read the first message role of `session_id` through `connection`.
fn first_message_role_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Option<Role>> {
    let role = connection
        .query_row(
            "SELECT role FROM messages WHERE session_id = ?1 \
             ORDER BY seq ASC, id ASC LIMIT 1",
            params![session_id.as_str()],
            |row| column_role(row, 0),
        )
        .optional()
        .storage()?;
    Ok(role)
}

/// Count `session_id`'s transcript rows through `connection`.
fn count_messages_on(connection: &Connection, session_id: &SessionId) -> HermesResult<usize> {
    let count: i64 = connection
        .query_row(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .storage()?;
    count_to_usize(count)
}

/// Load a session's full transcript through `connection`, bounded by
/// [`MAX_LOAD_MESSAGES_BYTES`] and [`MAX_LOAD_MESSAGES_ROWS`].
///
/// Used by compare-and-swap transcript replacement, which must hold the stored
/// transcript next to the caller's expectation; oversized transcripts fail with
/// [`HermesError::Storage`] instead of being materialized.
/// One row of a display-history page, with the identity columns resolution
/// needs beside the materialized message.
struct DisplayHistoryRow {
    /// SQLite row id; visibility is resolved per row id.
    id: i64,
    /// Transcript sequence of the row.
    seq: i64,
    /// Materialized message for rows that stay visible.
    message: Message,
    /// Durable per-occurrence identity, when the row carries one.
    uid: Option<String>,
    /// Provider-facing comparison key of the row's display columns.
    digest: DisplayDigest,
    /// Whether the row is producer bookkeeping and never takes a display slot.
    model_only: bool,
}

/// One visible entry a display page can return.
///
/// A repaired reply contributes several entries with the same raw `seq`, in
/// display order. `part` is the filtered constituent index and `previous_seq`
/// is the raw row immediately before this row, which is the ordinary cursor a
/// page uses when it stops before this row's first constituent.
struct DisplayPageEntry {
    /// Message text and metadata returned to the caller.
    message: Message,
    /// Raw transcript sequence of the row that produced this entry.
    seq: i64,
    /// Index among the filtered visible constituents of that row.
    part: usize,
    /// Raw sequence immediately before the producing row, when one exists.
    previous_seq: Option<i64>,
}

/// The transcript lineage a read crosses, newest segment first.
///
/// The session itself, then only the ancestors it continues through verified
/// compression links: each hop must be a durable compression continuation of
/// an existing parent whose stop reason is exactly `compression`. A branch,
/// reset, fork, delegate, tool, or other child boundary therefore ends the
/// walk, so such a session never inherits its parent chat's rows or outcomes.
/// The walk is bounded and cycle-safe like every lineage walk.
fn transcript_lineage_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<SessionId>> {
    let mut lineage = vec![session_id.clone()];
    let mut seen: BTreeSet<String> = BTreeSet::from([session_id.as_str().to_owned()]);
    let mut current = session_id.clone();
    while lineage.len() < MAX_SESSION_LINEAGE_IDS {
        if !is_compression_continuation_child_on(connection, &current)? {
            return Ok(lineage);
        }
        let Some(parent) = parent_session_id_on(connection, &current)? else {
            return Ok(lineage);
        };
        let parent = SessionId(parent.as_str().trim().to_owned());
        if parent.as_str().is_empty() || !seen.insert(parent.as_str().to_owned()) {
            return Ok(lineage);
        }
        lineage.push(parent.clone());
        current = parent;
    }
    Err(HermesError::Storage(
        "transcript lineage exceeds the stored lineage limit".to_owned(),
    ))
}

/// Fingerprint the rows one view of `session_id` reads through `connection`.
///
/// `content_revision` sums `LENGTH(content)` plus `LENGTH(tool_calls_json)`
/// over exactly the rows the view reads. An in-place rewrite moves the
/// fingerprint only when it changes the row identities or that sum; `SQLite`
/// counts characters here.
fn conversation_revision_on(
    connection: &Connection,
    session_id: &SessionId,
    view: TranscriptView,
    include_lineage: bool,
) -> HermesResult<ConversationRevision> {
    let lineage = if include_lineage {
        transcript_lineage_on(connection, session_id)?
    } else {
        vec![session_id.clone()]
    };
    let ids: Vec<&str> = lineage.iter().map(SessionId::as_str).collect();
    let marks = ids.iter().map(|_| "?").collect::<Vec<_>>().join(", ");
    let (row_count, max_row_id, content_revision) = match view {
        TranscriptView::Active => connection
            .query_row(
                &format!(
                    "SELECT COUNT(*), COALESCE(MAX(id), 0), \
                     COALESCE(SUM(LENGTH(content) + COALESCE(LENGTH(tool_calls_json), 0)), 0) \
                     FROM messages WHERE session_id IN ({marks})"
                ),
                params_from_iter(ids.iter()),
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i64>(2)?,
                    ))
                },
            )
            .storage()?,
        TranscriptView::Display => {
            let live = connection
                .query_row(
                    &format!(
                        "SELECT COUNT(*), COALESCE(MAX(id), 0), \
                         COALESCE(SUM(LENGTH(content) + COALESCE(LENGTH(tool_calls_json), 0)), 0) \
                         FROM messages WHERE session_id IN ({marks})"
                    ),
                    params_from_iter(ids.iter()),
                    |row| {
                        Ok((
                            row.get::<_, i64>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)?,
                        ))
                    },
                )
                .storage()?;
            let archived = connection
                .query_row(
                    &format!(
                        "SELECT COUNT(*), COALESCE(MAX(archive_id), 0), \
                         COALESCE(SUM(LENGTH(content) + COALESCE(LENGTH(tool_calls_json), 0)), 0) \
                         FROM messages_archive WHERE session_id IN ({marks})"
                    ),
                    params_from_iter(ids.iter()),
                    |row| {
                        Ok((
                            row.get::<_, i64>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)?,
                        ))
                    },
                )
                .storage()?;
            (
                live.0.saturating_add(archived.0),
                live.1.max(archived.1),
                live.2.saturating_add(archived.2),
            )
        }
    };
    Ok(ConversationRevision {
        lineage_ids: lineage,
        row_count,
        max_row_id,
        content_revision,
    })
}

/// The preview text of one settled-turn row, capped like every picker preview.
fn latest_outcome_preview(role: &str, content: &str, display_kind: Option<&str>) -> Option<String> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return None;
    }
    if role == "user" {
        // A safety-refused ask shows the notice the transcript shows for it,
        // never its error detail; its content is the ask itself.
        return (display_kind == Some(REFUSED_ASK_DISPLAY_KIND)).then(|| capped_preview(trimmed));
    }
    (role == "assistant" && display_kind != Some("hidden")).then(|| capped_preview(trimmed))
}

/// Cap one preview to the picker's bounded length, on a character boundary.
fn capped_preview(text: &str) -> String {
    const MAX_PREVIEW_CHARS: usize = 240;
    text.chars().take(MAX_PREVIEW_CHARS).collect()
}

/// `{session id: how its newest settled turn reads}` through `connection`.
///
/// Finished replies (an assistant row that calls tools is a turn still at
/// work) and the rows a failed turn leaves, own segment first, then its
/// compression ancestors.
fn latest_outcomes_on(
    connection: &Connection,
    session_ids: &[SessionId],
) -> HermesResult<HashMap<SessionId, String>> {
    let mut found: HashMap<SessionId, String> = HashMap::new();
    for session_id in session_ids {
        if found.contains_key(session_id) {
            continue;
        }
        for segment in transcript_lineage_on(connection, session_id)? {
            let rows = {
                let mut statement = connection
                    .prepare(
                        "SELECT role, content, display_kind FROM messages \
                         WHERE session_id = ?1 AND content IS NOT NULL AND content <> '' \
                         AND (role = 'assistant'
                              AND COALESCE(tool_calls_json, '') IN ('', '[]')
                              AND COALESCE(display_kind, '') <> 'hidden'
                              OR role = 'user' AND display_kind = ?2)
                         ORDER BY id DESC LIMIT 8",
                    )
                    .storage()?;
                let rows = statement
                    .query_map(params![segment.as_str(), REFUSED_ASK_DISPLAY_KIND], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, Option<String>>(2)?,
                        ))
                    })
                    .storage()?;
                rows.collect::<rusqlite::Result<Vec<_>>>().storage()?
            };
            let outcome = rows.into_iter().find_map(|(role, content, display_kind)| {
                latest_outcome_preview(&role, &content, display_kind.as_deref())
            });
            if let Some(preview) = outcome {
                found.insert(session_id.clone(), preview);
                break;
            }
        }
    }
    Ok(found)
}

/// Load one page of a session's display history through `connection`.
///
/// The raw page is fetched like [`load_messages_page_on`]; visibility is then
/// resolved once over the page's rows together with the session's and its
/// parent's removed-identity ledgers. Hidden rows still advance the cursor, so
/// a page whose rows are all hidden makes forward progress.
///
/// A repaired reply expands into its filtered visible constituents before the
/// limit and byte budget apply. If a page ends between those constituents,
/// `next_after_seq` is a negative opaque cursor carrying both the carrier's
/// raw sequence and the next constituent index; positive values remain raw
/// row sequences. A limit or byte-budget stop between constituents therefore
/// never repeats an emitted one or falls back to the unfiltered combined
/// carrier.
fn display_history_page_on(
    connection: &Connection,
    session_id: &SessionId,
    after_seq: Option<i64>,
    offset: usize,
    limit: usize,
    max_bytes: usize,
) -> HermesResult<MessagePage> {
    let (cursor, resume_part) = display_cursor_parts(after_seq);
    let clamped_limit = limit.min(MAX_LOAD_MESSAGES_ROWS);
    let byte_budget = max_bytes.min(MAX_LOAD_MESSAGES_BYTES);
    let (raw, overflow) = scan_display_history_rows(
        connection,
        session_id,
        cursor,
        resume_part,
        offset,
        clamped_limit,
        byte_budget,
    )?;
    let (visible, tombstones) = resolve_display_history(connection, session_id, &raw)?;
    let mut entries: Vec<DisplayPageEntry> = Vec::new();
    let mut previous_seq = None;
    for row in &raw {
        if visible.contains(&row.id) {
            // A repaired assistant reply carries the durable identities of
            // the separate rows it joined. Show those archived constituents
            // in their joined order instead of the carrier's combined body,
            // and keep the carrier itself out of the display slot. Filtering
            // happens before pagination so a hidden constituent can never be
            // resurrected by falling back to the combined carrier.
            let substituted = repaired_reply_parts(connection, session_id, &row.message)?;
            let candidates: Vec<Message> = match &substituted {
                Some(parts) => parts
                    .iter()
                    .filter(|part| repaired_reply_part_is_visible(part))
                    .filter(|part| {
                        part.uid
                            .as_deref()
                            .is_none_or(|uid| !tombstones.contains(uid))
                    })
                    .cloned()
                    .collect(),
                None => vec![row.message.clone()],
            };
            let skip_part =
                if resume_part > 0 && row.seq == cursor && resume_part < candidates.len() {
                    resume_part
                } else {
                    // A negative cursor can outlive its repaired carrier or be
                    // malformed. It is a continuation only inside the actual
                    // visible expansion; otherwise include the row from its start.
                    0
                };
            for (part, message) in candidates.into_iter().enumerate() {
                if part < skip_part {
                    continue;
                }
                entries.push(DisplayPageEntry {
                    message,
                    seq: row.seq,
                    part,
                    previous_seq,
                });
            }
        }
        previous_seq = Some(row.seq);
    }

    let mut messages = Vec::new();
    let mut has_more = overflow;
    let mut used_bytes = 0_usize;
    let mut pending = None;
    for (index, entry) in entries.iter().enumerate() {
        if messages.len() >= clamped_limit {
            pending = Some(index);
            has_more = true;
            break;
        }
        let message_bytes = approx_message_bytes(&entry.message);
        if !messages.is_empty() && used_bytes.saturating_add(message_bytes) > byte_budget {
            pending = Some(index);
            has_more = true;
            break;
        }
        used_bytes = used_bytes.saturating_add(message_bytes);
        messages.push(entry.message.clone());
    }
    let next_after_seq = if let Some(index) = pending {
        display_entry_cursor(&entries[index])?
    } else {
        raw.last().map(|row| row.seq)
    };
    Ok(MessagePage {
        messages,
        has_more,
        next_after_seq,
    })
}

/// Fetch and truncate the raw rows one display page will resolve.
///
/// A partial constituent cursor uses `>=` so its carrier row remains in the
/// scan. The scan always accepts its first row, even when that row alone
/// exceeds the byte budget, and reports overflow when a probe row or the byte
/// budget stopped it early.
fn scan_display_history_rows(
    connection: &Connection,
    session_id: &SessionId,
    cursor: i64,
    resume_part: usize,
    offset: usize,
    limit: usize,
    byte_budget: usize,
) -> HermesResult<(Vec<DisplayHistoryRow>, bool)> {
    let offset_i64 = usize_to_i64(offset)?;
    let fetch_limit = usize_to_i64(limit.saturating_add(1))?;
    let cursor_operator = if resume_part == 0 { ">" } else { ">=" };
    let query = format!(
        "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                tool_name, message_uid, display_kind, display_metadata,
                created_at, id, seq
         FROM messages
         WHERE session_id = ?1 AND seq {cursor_operator} ?2
         ORDER BY seq ASC, id ASC
         LIMIT ?3 OFFSET ?4"
    );
    let mut raw: Vec<DisplayHistoryRow> = Vec::new();
    let mut fetched_bytes = 0_usize;
    let mut byte_overflow = false;
    {
        let mut statement = connection.prepare(query.as_str()).storage()?;
        let mut rows = statement
            .query(params![
                session_id.as_str(),
                cursor,
                fetch_limit,
                offset_i64
            ])
            .storage()?;
        while let Some(row) = rows.next().storage()? {
            let message = message_from_row(row).storage()?;
            let message_bytes = approx_message_bytes(&message);
            if !raw.is_empty() && fetched_bytes.saturating_add(message_bytes) > byte_budget {
                byte_overflow = true;
                break;
            }
            fetched_bytes = fetched_bytes.saturating_add(message_bytes);
            let role: String = row.get(0).storage()?;
            let content: String = row.get(1).storage()?;
            let tool_calls_json: Option<String> = row.get(3).storage()?;
            let tool_call_id: Option<String> = row.get(4).storage()?;
            let tool_name: Option<String> = row.get(5).storage()?;
            let uid: Option<String> = row.get(6).storage()?;
            let display_kind: Option<String> = row.get(7).storage()?;
            let created_at = column_time(row, 9).storage()?;
            let id: i64 = row.get(10).storage()?;
            let seq: i64 = row.get(11).storage()?;
            let digest = DisplayDigest::text(role, content, created_at.unix_timestamp())
                .with_tools(tool_call_id, tool_name, tool_calls_json.unwrap_or_default());
            // A restatement row marks itself model-only through its display
            // metadata (the producer constant lives in hermes-agent, above
            // this crate in the dependency order), so the literal repeats it.
            let model_only = is_hidden_display_kind(display_kind.as_deref())
                || message
                    .display_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.get("model_only"))
                    .and_then(serde_json::Value::as_bool)
                    == Some(true);
            raw.push(DisplayHistoryRow {
                id,
                seq,
                message,
                uid: uid.filter(|uid| !uid.is_empty()),
                digest,
                model_only,
            });
        }
    }
    let overflow = raw.len() > limit || byte_overflow;
    raw.truncate(limit);
    Ok((raw, overflow))
}

/// Split an optional display cursor into its raw sequence and constituent index.
///
/// A negative cursor is the opaque continuation form produced when a repaired
/// reply was only partly paged. Other values remain ordinary raw sequences.
fn display_cursor_parts(after_seq: Option<i64>) -> (i64, usize) {
    let Some(cursor) = after_seq else {
        return (i64::MIN, 0);
    };
    let Some(packed) = cursor.checked_neg() else {
        return (cursor, 0);
    };
    let Ok(part) = usize::try_from(packed & DISPLAY_PART_CURSOR_MASK) else {
        return (cursor, 0);
    };
    let seq = packed >> DISPLAY_PART_CURSOR_BITS;
    if seq > 0 && part > 0 {
        (seq, part)
    } else {
        (cursor, 0)
    }
}

/// Return whether `after_seq` is a valid display-history pagination cursor.
///
/// Non-negative values are raw transcript sequences. Negative values must be
/// well-formed opaque continuations with a positive carrier sequence and a
/// nonzero constituent index. This validates the encoding, not whether the
/// referenced carrier still has the same visible constituents.
#[must_use]
pub fn is_valid_display_cursor(after_seq: i64) -> bool {
    if after_seq >= 0 {
        return true;
    }
    let (seq, part) = display_cursor_parts(Some(after_seq));
    seq > 0 && part > 0
}

/// Encode the next visible constituent of one carrier row as an opaque cursor.
///
/// The cursor is negative so it cannot be confused with a stored sequence.
/// The storage row bound leaves the sequence far inside the packed range.
fn display_entry_cursor(entry: &DisplayPageEntry) -> HermesResult<Option<i64>> {
    if entry.part == 0 {
        return Ok(entry.previous_seq);
    }
    let part = i64::try_from(entry.part)
        .map_err(|error| HermesError::Storage(format!("display part index: {error}")))?;
    let packed = entry
        .seq
        .checked_mul(1_i64 << DISPLAY_PART_CURSOR_BITS)
        .and_then(|value| value.checked_add(part))
        .ok_or_else(|| HermesError::Storage("display cursor overflow".to_owned()))?;
    packed
        .checked_neg()
        .map(Some)
        .ok_or_else(|| HermesError::Storage("display cursor overflow".to_owned()))
}

/// Resolve which of the page's rows a display read may show.
///
/// The copies carry the live rows plus the removed-identity tombstones of the
/// session and its complete ancestor chain, so an identity taken back
/// anywhere in the lineage hides its live occurrences here. Rows whose
/// durable identity absorbed other identities carry them, so an absorbed
/// copy can revive under its carrier. The tombstone set is returned with the
/// visible ids so repaired-reply substitution can honor the same removals.
fn resolve_display_history(
    connection: &Connection,
    session_id: &SessionId,
    rows: &[DisplayHistoryRow],
) -> HermesResult<(BTreeSet<i64>, BTreeSet<String>)> {
    let segment = session_id.as_str().to_owned();
    let mut copies: Vec<HistoryCopy> = Vec::with_capacity(rows.len());
    let absorbed = absorbed_identities_on(connection, session_id)?;
    for row in rows {
        let mut copy = HistoryCopy::display(row.id, segment.clone(), row.digest.clone());
        let row_uid = row.uid.as_deref().filter(|uid| !uid.is_empty());
        let mut absorbed_uids: Vec<String> = row_uid
            .and_then(|uid| absorbed.get(uid))
            .cloned()
            .unwrap_or_default();
        // A carrier's own display metadata can name absorbed identities the
        // durable ledger has not recorded (the producer constant lives in
        // hermes-agent, above this crate). `with_absorbed_uids` replaces, so
        // merge both sources instead of choosing one. Only a compressed
        // summary carrier with a durable uid speaks for absorbed identities:
        // a row without that marker cannot claim other rows' identities by
        // writing them into its display metadata.
        if row_uid.is_some()
            && is_compressed_summary_carrier(row.message.display_metadata.as_ref())
            && let Some(entries) = row
                .message
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get(ABSORBED_REPLY_UIDS_METADATA_KEY))
                .and_then(serde_json::Value::as_array)
        {
            absorbed_uids.extend(
                entries
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .filter(|entry| !entry.is_empty())
                    .map(str::to_owned),
            );
        }
        if let Some(uid) = row.uid.as_deref() {
            copy = copy.with_uid(uid.to_owned());
        }
        let absorbed_uids = bounded_absorbed_uids(absorbed_uids);
        if !absorbed_uids.is_empty() {
            copy = copy.with_absorbed_uids(absorbed_uids).summary();
        }
        if row.model_only {
            copy = copy.model_only();
        }
        copies.push(copy);
    }
    append_removed_identity_copies(connection, session_id, &segment, &mut copies)?;
    // Walk the COMPLETE ancestor chain: a tombstone written anywhere in the
    // lineage must hide its live occurrences here.
    for ancestor in session_lineage_on(connection, session_id)?
        .into_iter()
        .skip(1)
    {
        append_removed_identity_copies(connection, &ancestor, ancestor.as_str(), &mut copies)?;
    }
    let tombstones = tombstoned_identities_on(connection, session_id)?;
    Ok((
        resolve_history(&copies).visible_ids.into_iter().collect(),
        tombstones,
    ))
}

/// Whether a row's display metadata marks it as a compaction summary carrier.
///
/// The producer constant lives in hermes-core; the flag is a strict boolean
/// so a lookalike string value never qualifies a row to speak for absorbed
/// identities.
fn is_compressed_summary_carrier(
    metadata: Option<&serde_json::Map<String, serde_json::Value>>,
) -> bool {
    metadata
        .and_then(|values| values.get(hermes_core::COMPRESSED_SUMMARY_METADATA_KEY))
        .and_then(serde_json::Value::as_bool)
        == Some(true)
}

/// Bound one row's absorbed-uid list: drop empty and oversized entries,
/// dedupe in first-seen order, and cap the list at
/// [`MAX_ABSORBED_MESSAGE_UIDS_PER_ROW`].
fn bounded_absorbed_uids(absorbed_uids: Vec<String>) -> Vec<String> {
    let capacity = absorbed_uids.len().min(MAX_ABSORBED_MESSAGE_UIDS_PER_ROW);
    let mut seen = std::collections::HashSet::with_capacity(capacity);
    let mut bounded: Vec<String> = Vec::with_capacity(capacity);
    for uid in absorbed_uids {
        if bounded.len() == MAX_ABSORBED_MESSAGE_UIDS_PER_ROW {
            break;
        }
        if uid.is_empty() || uid.len() > MAX_ABSORBED_MESSAGE_UID_BYTES {
            continue;
        }
        if seen.insert(uid.clone()) {
            bounded.push(uid);
        }
    }
    bounded
}

/// The ordered durable identities a repaired assistant reply absorbed.
///
/// The carrier's own uid is the first constituent, followed by the witness
/// list it recorded. Only an assistant carrier with a durable uid and a
/// non-summary witness list qualifies: a compressed summary uses the same
/// metadata key for a different purpose, and no other role joins separate
/// replies into one model-facing message.
fn repaired_reply_uids(message: &Message) -> Vec<String> {
    if message.role != Role::Assistant {
        return Vec::new();
    }
    let Some(carrier_uid) = message.uid.as_deref().filter(|uid| !uid.is_empty()) else {
        return Vec::new();
    };
    let Some(metadata) = message.display_metadata.as_ref() else {
        return Vec::new();
    };
    if is_compressed_summary_carrier(Some(metadata)) {
        return Vec::new();
    }
    let Some(entries) = metadata
        .get(ABSORBED_REPLY_UIDS_METADATA_KEY)
        .and_then(serde_json::Value::as_array)
    else {
        return Vec::new();
    };
    let mut uids = Vec::with_capacity(MAX_REPAIRED_REPLY_PARTS);
    uids.push(carrier_uid.to_owned());
    uids.extend(
        entries
            .iter()
            .filter_map(serde_json::Value::as_str)
            .take(MAX_REPAIRED_REPLY_PARTS.saturating_sub(1))
            .map(str::to_owned),
    );
    bounded_absorbed_uids(uids)
        .into_iter()
        .take(MAX_REPAIRED_REPLY_PARTS)
        .collect()
}

/// Bounded archived candidates for one repaired reply.
struct ArchivedReplyCandidates {
    /// Distinct plain-text assistant messages grouped by durable identity.
    by_uid: BTreeMap<String, Vec<Message>>,
    /// Whether any identity had more archived rows than its query could read.
    truncated: bool,
}

/// Archived assistant candidates for the ordered uids a repaired reply names.
///
/// Each uid gets its own bounded newest-first query, so archived copies of one
/// constituent can never starve another uid out of the search. Candidates are
/// deduplicated by `(uid, content)` before backtracking. Reading one extra row
/// records when truncation prevents a complete search; a later match failure
/// then fails closed instead of exposing a carrier with hidden constituents.
fn archived_reply_candidates(
    connection: &Connection,
    session_id: &SessionId,
    uids: &[String],
) -> HermesResult<ArchivedReplyCandidates> {
    let row_limit =
        i64::try_from(MAX_REPAIRED_REPLY_CANDIDATES_PER_UID.saturating_add(1)).unwrap_or(i64::MAX);
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id, \
                    tool_name, message_uid, display_kind, display_metadata, created_at \
             FROM messages_archive \
             WHERE session_id = ?1 AND message_uid = ?2 \
             ORDER BY archive_id DESC LIMIT ?3",
        )
        .storage()?;
    let mut by_uid: BTreeMap<String, Vec<Message>> = BTreeMap::new();
    let mut truncated = false;
    for uid in uids {
        let mut fetched = 0_usize;
        {
            let mapped = statement
                .query_map(params![session_id.as_str(), uid, row_limit], |row| {
                    message_from_row(row)
                })
                .storage()?;
            for row in mapped {
                let message = row.storage()?;
                fetched = fetched.saturating_add(1);
                if message.role != Role::Assistant
                    || !message.tool_calls.is_empty()
                    || message.content.trim().is_empty()
                {
                    continue;
                }
                let Some(message_uid) = message
                    .uid
                    .as_deref()
                    .filter(|uid| !uid.is_empty())
                    .map(str::to_owned)
                else {
                    continue;
                };
                let bucket = by_uid.entry(message_uid).or_default();
                if bucket
                    .iter()
                    .any(|existing| existing.content == message.content)
                {
                    continue;
                }
                if bucket.len() >= MAX_REPAIRED_REPLY_CANDIDATES_PER_UID {
                    continue;
                }
                bucket.push(message);
            }
        }
        truncated |= fetched > MAX_REPAIRED_REPLY_CANDIDATES_PER_UID;
    }
    Ok(ArchivedReplyCandidates { by_uid, truncated })
}

/// The display parts of a repaired assistant reply, in the order the carrier
/// recorded them, when the archived copies still join to its stored body.
///
/// An exhaustive joined-text mismatch identifies a genuine carrier edit and
/// leaves the edited carrier visible. Missing identities, truncated candidate
/// searches, or combination-budget exhaustion instead return no constituents,
/// which keeps model-only and tombstoned text in the raw carrier hidden.
fn repaired_reply_parts(
    connection: &Connection,
    session_id: &SessionId,
    carrier: &Message,
) -> HermesResult<Option<Vec<Message>>> {
    let uids = repaired_reply_uids(carrier);
    if uids.is_empty() {
        return Ok(None);
    }
    let candidates = archived_reply_candidates(connection, session_id, &uids)?;
    if uids.iter().any(|uid| !candidates.by_uid.contains_key(uid)) {
        return Ok(Some(Vec::new()));
    }
    // Compare the raw carrier bytes. Trimming here would let an edit that
    // only adds leading or trailing whitespace claim the archived originals
    // and hide the edit from display history.
    let wanted = carrier.content.as_str();
    let mut chosen = Vec::with_capacity(uids.len());
    let mut attempts = 0_usize;
    match select_repaired_reply_parts(
        &uids,
        &candidates.by_uid,
        0,
        wanted,
        &mut chosen,
        &mut attempts,
    ) {
        RepairedReplySelection::Matched => Ok(Some(chosen)),
        RepairedReplySelection::NotMatched if candidates.truncated => Ok(Some(Vec::new())),
        RepairedReplySelection::NotMatched => Ok(None),
        RepairedReplySelection::BudgetExhausted => Ok(Some(Vec::new())),
    }
}

/// Result of bounded backtracking over per-uid archived candidates.
enum RepairedReplySelection {
    /// One candidate for every uid reproduced the carrier exactly.
    Matched,
    /// Every candidate combination was checked without an exact match.
    NotMatched,
    /// The candidate-combination budget stopped the search early.
    BudgetExhausted,
}

/// Bounded backtracking over per-uid archived candidates.
fn select_repaired_reply_parts(
    uids: &[String],
    candidates: &BTreeMap<String, Vec<Message>>,
    index: usize,
    wanted: &str,
    chosen: &mut Vec<Message>,
    attempts: &mut usize,
) -> RepairedReplySelection {
    if *attempts >= MAX_REPAIRED_REPLY_COMBINATIONS {
        return RepairedReplySelection::BudgetExhausted;
    }
    if index == uids.len() {
        *attempts = attempts.saturating_add(1);
        return if repaired_reply_content(chosen) == wanted {
            RepairedReplySelection::Matched
        } else {
            RepairedReplySelection::NotMatched
        };
    }
    let Some(options) = candidates.get(&uids[index]) else {
        return RepairedReplySelection::NotMatched;
    };
    for option in options {
        chosen.push(option.clone());
        match select_repaired_reply_parts(uids, candidates, index + 1, wanted, chosen, attempts) {
            RepairedReplySelection::Matched => return RepairedReplySelection::Matched,
            RepairedReplySelection::BudgetExhausted => {
                chosen.pop();
                return RepairedReplySelection::BudgetExhausted;
            }
            RepairedReplySelection::NotMatched => {
                chosen.pop();
            }
        }
    }
    RepairedReplySelection::NotMatched
}

/// Join repaired-reply parts exactly as the carrier stored them.
fn repaired_reply_content(parts: &[Message]) -> String {
    parts
        .iter()
        .map(|part| part.content.trim())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether a repaired-reply constituent may take a display slot.
fn repaired_reply_part_is_visible(part: &Message) -> bool {
    if is_hidden_display_kind(part.display_kind.as_deref()) {
        return false;
    }
    part.display_metadata
        .as_ref()
        .and_then(|metadata| metadata.get("model_only"))
        .and_then(serde_json::Value::as_bool)
        != Some(true)
}

/// The session itself plus its complete ancestor chain, failing closed above
/// [`MAX_DISPLAY_ANCESTOR_CHAIN`] and cut short by a visited set so a cyclic
/// lineage terminates instead of looping.
fn session_lineage_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<SessionId>> {
    let mut lineage = vec![session_id.clone()];
    let mut visited = BTreeSet::from([session_id.as_str().to_owned()]);
    let mut current = parent_session_id_on(connection, session_id)?;
    while let Some(id) = current {
        if lineage.len() > MAX_DISPLAY_ANCESTOR_CHAIN {
            return Err(HermesError::Storage(format!(
                "session ancestor chain exceeds maximum depth of {MAX_DISPLAY_ANCESTOR_CHAIN}"
            )));
        }
        if !visited.insert(id.as_str().to_owned()) {
            break;
        }
        lineage.push(id.clone());
        current = parent_session_id_on(connection, &id)?;
    }
    Ok(lineage)
}

/// The removed-identity tombstone identities recorded for `session_id` and
/// its complete ancestor chain.
fn tombstoned_identities_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<BTreeSet<String>> {
    let mut identities = BTreeSet::new();
    for member in session_lineage_on(connection, session_id)? {
        let mut statement = connection
            .prepare("SELECT identity FROM removed_message_identities WHERE session_id = ?1")
            .storage()?;
        let mut rows = statement.query(params![member.as_str()]).storage()?;
        while let Some(row) = rows.next().storage()? {
            let identity: String = row.get(0).storage()?;
            identities.insert(identity);
        }
    }
    Ok(identities)
}

/// The source rows a fork must not copy: live rows whose display visibility
/// is hidden by a removal tombstone anywhere in the source's lineage.
///
/// Producer-bookkeeping rows stay in the fork's model context even though
/// they never take a display slot, so they are never reported hidden here.
fn hidden_removed_row_ids(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<BTreeSet<i64>> {
    let segment = session_id.as_str().to_owned();
    let mut copies: Vec<HistoryCopy> = Vec::new();
    let mut model_only_ids: BTreeSet<i64> = BTreeSet::new();
    let mut live_ids: BTreeSet<i64> = BTreeSet::new();
    let mut used_bytes = 0_usize;
    {
        let mut statement = connection
            .prepare(
                "SELECT id, role, content, tool_calls_json, tool_call_id, tool_name, \
                        message_uid, display_kind, created_at \
                 FROM messages WHERE session_id = ?1 ORDER BY seq ASC, id ASC",
            )
            .storage()?;
        let mut rows = statement.query(params![session_id.as_str()]).storage()?;
        while let Some(row) = rows.next().storage()? {
            if copies.len() >= MAX_LOAD_MESSAGES_ROWS {
                return Err(HermesError::Storage(
                    "hidden-row history exceeds maximum in-memory load budget".to_owned(),
                ));
            }
            let id: i64 = row.get(0).storage()?;
            let role: String = row.get(1).storage()?;
            let content: String = row.get(2).storage()?;
            let tool_calls_json: Option<String> = row.get(3).storage()?;
            let tool_call_id: Option<String> = row.get(4).storage()?;
            let tool_name: Option<String> = row.get(5).storage()?;
            let uid: Option<String> = row.get(6).storage()?;
            let display_kind: Option<String> = row.get(7).storage()?;
            let row_bytes = segment
                .len()
                .saturating_add(role.len())
                .saturating_add(content.len())
                .saturating_add(tool_calls_json.as_deref().map_or(0, str::len))
                .saturating_add(tool_call_id.as_deref().map_or(0, str::len))
                .saturating_add(tool_name.as_deref().map_or(0, str::len))
                .saturating_add(uid.as_deref().map_or(0, str::len))
                .saturating_add(display_kind.as_deref().map_or(0, str::len));
            if used_bytes.saturating_add(row_bytes) > MAX_LOAD_MESSAGES_BYTES {
                return Err(HermesError::Storage(
                    "hidden-row history exceeds maximum in-memory load budget".to_owned(),
                ));
            }
            used_bytes = used_bytes.saturating_add(row_bytes);
            let created_at = column_time(row, 8).storage()?;
            let mut copy = HistoryCopy::display(
                id,
                segment.clone(),
                DisplayDigest::text(role, content, created_at.unix_timestamp()).with_tools(
                    tool_call_id,
                    tool_name,
                    tool_calls_json.unwrap_or_default(),
                ),
            );
            if let Some(uid) = uid.as_deref().filter(|uid| !uid.is_empty()) {
                copy = copy.with_uid(uid.to_owned());
            }
            if is_machinery_display_kind(display_kind.as_deref()) {
                model_only_ids.insert(id);
                copy = copy.model_only();
            }
            live_ids.insert(id);
            copies.push(copy);
        }
    }
    for member in session_lineage_on(connection, session_id)? {
        append_removed_identity_copies(connection, &member, member.as_str(), &mut copies)?;
    }
    let visible: BTreeSet<i64> = resolve_history(&copies).visible_ids.into_iter().collect();
    Ok(live_ids
        .into_iter()
        .filter(|id| !visible.contains(id) && !model_only_ids.contains(id))
        .collect())
}

/// The durable identities each carrier uid in `session_id` absorbed, as
/// recorded by an in-place compaction.
fn absorbed_identities_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<BTreeMap<String, Vec<String>>> {
    let mut absorbed: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut statement = connection
        .prepare(
            "SELECT carrier_uid, absorbed_uid FROM message_absorbed_identities \
             WHERE session_id = ?1 ORDER BY carrier_uid, absorbed_uid",
        )
        .storage()?;
    let mut rows = statement.query(params![session_id.as_str()]).storage()?;
    while let Some(row) = rows.next().storage()? {
        let carrier_uid: String = row.get(0).storage()?;
        let absorbed_uid: String = row.get(1).storage()?;
        if carrier_uid.is_empty() || absorbed_uid.is_empty() {
            continue;
        }
        absorbed.entry(carrier_uid).or_default().push(absorbed_uid);
    }
    Ok(absorbed)
}

/// Append one session's removed-identity tombstones as removed copies.
///
/// A tombstone keeps its original row id, so the newest-copy ordering in
/// resolution stays truthful: a live copy written after the takeback
/// supersedes the tombstone, and an older copy stays hidden. The pairing
/// digest is built from the tombstone's stored SHA-256 columns, never from a
/// retained payload.
fn append_removed_identity_copies(
    connection: &Connection,
    session_id: &SessionId,
    segment: &str,
    copies: &mut Vec<HistoryCopy>,
) -> HermesResult<()> {
    let mut statement = connection
        .prepare(
            "SELECT row_id, message_uid, role, content_sha256, tool_call_id, tool_name, \
                    tool_calls_sha256, created_at \
             FROM removed_message_identities WHERE session_id = ?1 ORDER BY identity",
        )
        .storage()?;
    let mut rows = statement.query(params![session_id.as_str()]).storage()?;
    while let Some(row) = rows.next().storage()? {
        let row_id: i64 = row.get(0).storage()?;
        let message_uid: Option<String> = row.get(1).storage()?;
        let role: Option<String> = row.get(2).storage()?;
        let content_sha256: Option<String> = row.get(3).storage()?;
        let tool_call_id: Option<String> = row.get(4).storage()?;
        let tool_name: Option<String> = row.get(5).storage()?;
        let tool_calls_sha256: Option<String> = row.get(6).storage()?;
        let created_at: Option<String> = row.get(7).storage()?;
        let timestamp = created_at
            .as_deref()
            .and_then(|stamp| parse_time(7, stamp).ok())
            .map_or(0, time::OffsetDateTime::unix_timestamp);
        // A tombstone without a stored payload hash pairs with nothing: its
        // digest is keyed on its own row id so no live row can match it.
        let content_digest = content_sha256.unwrap_or_else(|| {
            let fallback = format!("removed-row:{row_id}");
            sha256_hex_of(&fallback)
        });
        let digest = DisplayDigest::hashed(
            role.unwrap_or_default(),
            content_digest,
            timestamp,
            tool_call_id,
            tool_name,
            tool_calls_sha256.unwrap_or_else(|| sha256_hex_of("")),
        );
        let mut copy = HistoryCopy::display(row_id, segment.to_owned(), digest);
        if let Some(uid) = message_uid.as_deref().filter(|uid| !uid.is_empty()) {
            copy = copy.with_uid(uid.to_owned());
        }
        copies.push(copy.taken_back());
    }
    Ok(())
}

/// The parent session of `session_id`, when one is recorded.
fn parent_session_id_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Option<SessionId>> {
    Ok(connection
        .query_row(
            "SELECT parent_session_id FROM sessions WHERE id = ?1",
            params![session_id.as_str()],
            |row| row.get::<_, Option<String>>(0),
        )
        .optional()
        .storage()?
        .flatten()
        .map(SessionId))
}

/// Snapshot live rows selected by one fixed query, with their row ids, in
/// transcript order.
fn snapshot_removed_rows_query(
    transaction: &Transaction<'_>,
    sql: &str,
    values: &[SqlValue],
) -> HermesResult<Vec<(i64, RemovedMessageRow)>> {
    let mut snapshot = Vec::new();
    let mut used_bytes = 0_usize;
    let mut statement = transaction.prepare(sql).storage()?;
    let mut rows = statement.query(params_from_iter(values.iter())).storage()?;
    while let Some(row) = rows.next().storage()? {
        let row_id: i64 = row.get(0).storage()?;
        let content: String = row.get(3).storage()?;
        let tool_calls_json: Option<String> = row.get(5).storage()?;
        let row_bytes = content
            .len()
            .saturating_add(tool_calls_json.as_deref().map_or(0, str::len));
        if snapshot.len() >= MAX_LOAD_MESSAGES_ROWS
            || used_bytes.saturating_add(row_bytes) > MAX_LOAD_MESSAGES_BYTES
        {
            return Err(HermesError::Storage(
                "retry snapshot exceeds maximum in-memory load budget".to_owned(),
            ));
        }
        used_bytes = used_bytes.saturating_add(row_bytes);
        snapshot.push((
            row_id,
            RemovedMessageRow {
                seq: row.get(1).storage()?,
                role: row.get(2).storage()?,
                content,
                reasoning: row.get(4).storage()?,
                tool_calls_json,
                tool_call_id: row.get(6).storage()?,
                tool_name: row.get(7).storage()?,
                created_at: row.get(8).storage()?,
                message_uid: row.get(9).storage()?,
                display_kind: row.get(10).storage()?,
                display_metadata: row.get(11).storage()?,
            },
        ));
    }
    Ok(snapshot)
}

/// Snapshot the stored rows a takeback is about to remove, in transcript
/// order, so a failed re-run can restore the exact prior exchange.
fn snapshot_removed_rows_with_ids(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    from_seq: i64,
) -> HermesResult<Vec<(i64, RemovedMessageRow)>> {
    snapshot_removed_rows_query(
        transaction,
        "SELECT id, seq, role, content, reasoning, tool_calls_json, tool_call_id, \
                tool_name, created_at, message_uid, display_kind, display_metadata \
         FROM messages WHERE session_id = ?1 AND seq >= ?2 ORDER BY seq ASC, id ASC",
        &[
            SqlValue::Text(session_id.as_str().to_owned()),
            SqlValue::Integer(from_seq),
        ],
    )
}

/// Snapshot the live rows carrying one durable identity.
fn snapshot_removed_rows_by_uid(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    message_uid: &str,
) -> HermesResult<Vec<(i64, RemovedMessageRow)>> {
    snapshot_removed_rows_query(
        transaction,
        "SELECT id, seq, role, content, reasoning, tool_calls_json, tool_call_id, \
                tool_name, created_at, message_uid, display_kind, display_metadata \
         FROM messages WHERE session_id = ?1 AND message_uid = ?2 \
         ORDER BY seq ASC, id ASC",
        &[
            SqlValue::Text(session_id.as_str().to_owned()),
            SqlValue::Text(message_uid.to_owned()),
        ],
    )
}

/// The next per-session takeback sequence, one above the newest recorded.
fn next_removed_identity_takeback_seq(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
) -> HermesResult<i64> {
    let latest: i64 = transaction
        .query_row(
            "SELECT COALESCE(MAX(takeback_seq), 0) FROM removed_message_identities \
             WHERE session_id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .storage()?;
    latest
        .checked_add(1)
        .ok_or_else(|| HermesError::Storage("takeback sequence overflow".to_owned()))
}

/// Record the identities of the rows a takeback is about to remove.
///
/// Every removed row keeps a compact tombstone: its durable identity, the
/// original row id for recency ordering, and SHA-256 digests of its payload
/// columns so equal anonymous lookalikes can pair with it without the
/// removed plaintext ever being retained. All entries of one takeback share
/// its `takeback_seq`; the retention prune keeps the newest
/// [`MAX_REMOVED_IDENTITIES_PER_SESSION`] entries ordered by whole takebacks,
/// so the boundary never drops part of a single takeback.
fn write_removed_identity_rows(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    rows: &[(i64, RemovedMessageRow)],
    removed_at: i64,
    takeback_seq: i64,
) -> HermesResult<()> {
    for (row_id, row) in rows {
        let identity = match row.message_uid.as_deref() {
            Some(uid) if !uid.is_empty() => uid.to_owned(),
            _ => format!("row:{row_id}"),
        };
        let content_sha256 = sha256_hex_of(&row.content);
        let tool_calls_sha256 = row
            .tool_calls_json
            .as_deref()
            .map_or_else(|| sha256_hex_of(""), sha256_hex_of);
        transaction
            .execute(
                "INSERT OR REPLACE INTO removed_message_identities \
                    (session_id, identity, row_id, message_uid, takeback_seq, role, \
                     content_sha256, tool_call_id, tool_name, tool_calls_sha256, \
                     created_at, removed_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    session_id.as_str(),
                    identity,
                    row_id,
                    row.message_uid.as_deref().filter(|uid| !uid.is_empty()),
                    takeback_seq,
                    Some(row.role.as_str()),
                    content_sha256,
                    row.tool_call_id.as_deref(),
                    row.tool_name.as_deref(),
                    tool_calls_sha256,
                    Some(row.created_at.as_str()),
                    removed_at
                ],
            )
            .storage()?;
    }
    let retained = i64::try_from(MAX_REMOVED_IDENTITIES_PER_SESSION).unwrap_or(i64::MAX);
    // Prune to the newest compact entries, ordered by whole takebacks: the
    // boundary lands on a takeback_seq and deletes strictly older takebacks,
    // so no single takeback is ever partially dropped. A NULL boundary means
    // the ledger is already within the bound.
    transaction
        .execute(
            "DELETE FROM removed_message_identities WHERE session_id = ?1 AND takeback_seq < (\
                SELECT takeback_seq FROM removed_message_identities WHERE session_id = ?1 \
                ORDER BY takeback_seq DESC, identity DESC LIMIT 1 OFFSET ?2)",
            params![session_id.as_str(), retained.saturating_sub(1)],
        )
        .storage()?;
    Ok(())
}

/// The display digest of one removed live row for archive matching.
fn removed_row_digest(row: &RemovedMessageRow) -> Option<DisplayDigest> {
    let timestamp = parse_time(7, &row.created_at).ok()?.unix_timestamp();
    Some(
        DisplayDigest::text(row.role.clone(), row.content.clone(), timestamp).with_tools(
            row.tool_call_id.clone(),
            row.tool_name.clone(),
            row.tool_calls_json.clone().unwrap_or_default(),
        ),
    )
}

/// The display digest of one archived row for archive matching.
fn archived_row_digest(row: &ArchivedMessageRow) -> Option<DisplayDigest> {
    let timestamp = parse_time(9, &row.created_at).ok()?.unix_timestamp();
    Some(
        DisplayDigest::text(row.role.clone(), row.content.clone(), timestamp).with_tools(
            row.tool_call_id.clone(),
            row.tool_name.clone(),
            row.tool_calls_json.clone().unwrap_or_default(),
        ),
    )
}

/// Reinterpret one deleted archived row as a live removal snapshot so its
/// identity can still be tombstoned when no live row carried it.
fn archived_row_as_removed(row: &ArchivedMessageRow) -> (i64, RemovedMessageRow) {
    (
        row.original_id,
        RemovedMessageRow {
            seq: row.seq,
            role: row.role.clone(),
            content: row.content.clone(),
            reasoning: row.reasoning.clone(),
            tool_calls_json: row.tool_calls_json.clone(),
            tool_call_id: row.tool_call_id.clone(),
            tool_name: row.tool_name.clone(),
            created_at: row.created_at.clone(),
            message_uid: row.message_uid.clone(),
            display_kind: row.display_kind.clone(),
            display_metadata: row.display_metadata.clone(),
        },
    )
}

/// Delete archived copies matching a removal, across the session and its
/// descendants, returning the deleted rows so a failed retry can restore them.
fn delete_matching_archived_copies(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    live_rows: &[(i64, RemovedMessageRow)],
    extra_uid: Option<&str>,
) -> HermesResult<Vec<ArchivedMessageRow>> {
    let mut ids = BTreeSet::new();
    let mut uids = BTreeSet::new();
    let mut digests = BTreeSet::new();
    for (row_id, row) in live_rows {
        ids.insert(*row_id);
        if let Some(uid) = row.message_uid.as_deref().filter(|uid| !uid.is_empty()) {
            uids.insert(uid.to_owned());
        }
        if let Some(digest) = removed_row_digest(row) {
            digests.insert(digest);
        }
    }
    if let Some(uid) = extra_uid.filter(|uid| !uid.is_empty()) {
        uids.insert(uid.to_owned());
    }
    let candidates: Vec<ArchivedMessageRow> = {
        let mut statement = transaction
            .prepare(
                "WITH RECURSIVE descendants(id) AS (
                     SELECT ?1
                     UNION
                     SELECT s.id FROM sessions s
                     JOIN descendants d ON s.parent_session_id = d.id
                 )
                 SELECT a.archive_id, a.original_id, a.session_id, a.seq, a.role,
                        a.content, a.reasoning, a.tool_calls_json, a.tool_call_id,
                        a.tool_name, a.created_at, a.message_uid, a.display_kind,
                        a.display_metadata, a.archived_at
                 FROM messages_archive a
                 JOIN descendants d ON d.id = a.session_id
                 ORDER BY a.archive_id",
            )
            .storage()?;
        let mapped = statement
            .query_map(params![session_id.as_str()], |row| {
                Ok(ArchivedMessageRow {
                    archive_id: row.get(0)?,
                    original_id: row.get(1)?,
                    session_id: row.get(2)?,
                    seq: row.get(3)?,
                    role: row.get(4)?,
                    content: row.get(5)?,
                    reasoning: row.get(6)?,
                    tool_calls_json: row.get(7)?,
                    tool_call_id: row.get(8)?,
                    tool_name: row.get(9)?,
                    created_at: row.get(10)?,
                    message_uid: row.get(11)?,
                    display_kind: row.get(12)?,
                    display_metadata: row.get(13)?,
                    archived_at: row.get(14)?,
                })
            })
            .storage()?;
        let mut candidates = Vec::new();
        for row in mapped {
            candidates.push(row.storage()?);
        }
        candidates
    };
    let mut deleted = Vec::new();
    for row in candidates {
        let uid_matches = row
            .message_uid
            .as_deref()
            .filter(|uid| !uid.is_empty())
            .is_some_and(|uid| uids.contains(uid));
        let digest_matches =
            archived_row_digest(&row).is_some_and(|digest| digests.contains(&digest));
        if !(ids.contains(&row.original_id) || uid_matches || digest_matches) {
            continue;
        }
        transaction
            .execute(
                "DELETE FROM messages_archive WHERE archive_id = ?1",
                params![row.archive_id],
            )
            .storage()?;
        deleted.push(row);
    }
    Ok(deleted)
}

fn load_connection_messages(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<Message>> {
    let mut statement = connection
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, message_uid, display_kind, display_metadata, created_at
             FROM messages WHERE session_id = ?1 ORDER BY seq ASC, id ASC",
        )
        .storage()?;
    let rows = statement
        .query_map(params![session_id.as_str()], message_from_row)
        .storage()?;
    let mut messages = Vec::new();
    let mut used_bytes = 0_usize;
    for row in rows {
        let message = row.storage()?;
        let message_bytes = approx_message_bytes(&message);
        if messages.len() >= MAX_LOAD_MESSAGES_ROWS
            || used_bytes.saturating_add(message_bytes) > MAX_LOAD_MESSAGES_BYTES
        {
            return Err(HermesError::Storage(
                "session transcript exceeds maximum in-memory load budget".to_owned(),
            ));
        }
        used_bytes = used_bytes.saturating_add(message_bytes);
        messages.push(message);
    }
    Ok(messages)
}

fn session_stop_from_row(row: &Row<'_>) -> rusqlite::Result<SessionStop> {
    Ok(SessionStop {
        session_id: SessionId(row.get(0)?),
        reason: row.get(1)?,
        stopped_at: column_time(row, 2)?,
    })
}

fn session_from_row(row: &Row<'_>) -> rusqlite::Result<SessionMetadata> {
    let parent_session_id: Option<String> = row.get(6)?;
    Ok(SessionMetadata {
        id: SessionId(row.get(0)?),
        title: row.get(1)?,
        platform: row.get(2)?,
        provider: row.get(3)?,
        model: row.get(4)?,
        cwd: row.get(5)?,
        parent_session_id: parent_session_id.map(SessionId),
        usage: TokenUsage {
            input_tokens: column_u64(row, 7)?,
            output_tokens: column_u64(row, 8)?,
            cache_read_tokens: column_u64(row, 9)?,
            cache_write_tokens: column_u64(row, 10)?,
            reasoning_tokens: column_u64(row, 11)?,
        },
        message_count: column_usize(row, 12)?,
        created_at: column_time(row, 13)?,
        updated_at: column_time(row, 14)?,
        turn_started_at: column_epoch_seconds(row, 15)?,
    })
}

fn validate_response_field(field: &str, value: &str) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "response {field} must not be empty"
        )));
    }
    if value.len() > MAX_RESPONSE_FIELD_BYTES {
        return Err(HermesError::Validation(format!(
            "response {field} must not exceed {MAX_RESPONSE_FIELD_BYTES} bytes"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "response {field} must not contain control characters"
        )));
    }
    Ok(())
}

fn validate_detached_result_field(field: &str, value: &str) -> HermesResult<()> {
    if value.is_empty() {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not be empty"
        )));
    }
    if value.len() > MAX_DETACHED_RESULT_FIELD_BYTES {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not exceed {MAX_DETACHED_RESULT_FIELD_BYTES} bytes"
        )));
    }
    if value.chars().any(char::is_control) || value.contains('\0') {
        return Err(HermesError::Validation(format!(
            "detached result {field} must not contain control characters or NUL"
        )));
    }
    Ok(())
}

/// Validate the admission identifier one settled correction transfer is keyed
/// by, with the same shape rules as every other durable identity.
fn validate_admission_id(admission_id: &str) -> HermesResult<()> {
    validate_detached_result_field("admission_id", admission_id)
}

fn validate_detached_payload_sha256(payload_sha256: &str) -> HermesResult<()> {
    if payload_sha256.len() != DETACHED_RESULT_SHA256_HEX_LEN
        || !payload_sha256
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(HermesError::Validation(format!(
            "detached result payload_sha256 must be exactly {DETACHED_RESULT_SHA256_HEX_LEN} lowercase hex characters"
        )));
    }
    Ok(())
}

fn validate_stored_detached_payload_sha256(payload_sha256: &str) -> HermesResult<()> {
    validate_detached_payload_sha256(payload_sha256).map_err(|_| {
        HermesError::Storage(
            "detached result payload_sha256 failed stored integrity validation".to_owned(),
        )
    })
}

fn validate_stored_detached_result(
    session_id: Option<&str>,
    payload_sha256: &str,
) -> HermesResult<()> {
    if let Some(session_id) = session_id {
        validate_detached_result_field("session_id", session_id).map_err(|_| {
            HermesError::Storage(
                "detached result session_id failed stored integrity validation".to_owned(),
            )
        })?;
    }
    validate_stored_detached_payload_sha256(payload_sha256)
}

fn map_response_insert_error(
    error: &rusqlite::Error,
    response_id: &str,
    session_id: &SessionId,
) -> HermesError {
    if let rusqlite::Error::SqliteFailure(sqlite_err, _) = error
        && sqlite_err.code == rusqlite::ErrorCode::ConstraintViolation
    {
        return match sqlite_err.extended_code {
            rusqlite::ffi::SQLITE_CONSTRAINT_PRIMARYKEY
            | rusqlite::ffi::SQLITE_CONSTRAINT_UNIQUE => {
                HermesError::Conflict(format!("response {response_id} already exists"))
            }
            rusqlite::ffi::SQLITE_CONSTRAINT_FOREIGNKEY => {
                HermesError::NotFound(format!("session {session_id}"))
            }
            _ => HermesError::Validation("response violates storage constraint".to_owned()),
        };
    }
    HermesError::Storage(error.to_string())
}

fn response_from_row(row: &Row<'_>) -> rusqlite::Result<StoredResponse> {
    Ok(StoredResponse {
        id: row.get(0)?,
        session_id: SessionId(row.get(1)?),
        model: row.get(2)?,
        status: row.get(3)?,
        payload_json: row.get(4)?,
        created_at: column_time(row, 5)?,
    })
}

fn fork_title(source_title: &str, override_title: Option<&str>) -> String {
    let source_title = source_title.trim();
    let candidate = match override_title.map(str::trim) {
        Some(title) if !title.is_empty() => title.to_owned(),
        _ => format!("{source_title} (fork)"),
    };
    let sanitized: String = candidate
        .chars()
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect();
    let collapsed = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    let collapsed = if collapsed.is_empty() {
        "Fork".to_owned()
    } else {
        collapsed
    };
    collapsed.chars().take(MAX_FORK_TITLE_CHARS).collect()
}

fn message_from_row(row: &Row<'_>) -> rusqlite::Result<Message> {
    let role = column_role(row, 0)?;
    let tool_calls_json: Option<String> = row.get(3)?;
    let tool_calls = match tool_calls_json {
        Some(raw) => serde_json::from_str(&raw)
            .map_err(|source| conversion_error(3, StorageErr::Json { column: 3, source }))?,
        None => Vec::new(),
    };
    let display_metadata_json: Option<String> = row.get(8)?;
    let display_metadata = match display_metadata_json {
        // Bound the raw value before the JSON parser ever sees it: a stored
        // blob beyond the display-metadata budget fails closed instead of
        // driving unbounded parse cost.
        Some(raw) if raw.len() > MAX_DISPLAY_METADATA_BYTES => {
            return Err(conversion_error(
                8,
                StorageErr::Oversized {
                    limit: MAX_DISPLAY_METADATA_BYTES,
                },
            ));
        }
        Some(raw) => Some(
            serde_json::from_str(&raw)
                .map_err(|source| conversion_error(8, StorageErr::Json { column: 8, source }))?,
        ),
        None => None,
    };
    Ok(Message {
        role,
        content: row.get(1)?,
        images: Vec::new(),
        videos: Vec::new(),
        audio: Vec::new(),
        reasoning: row.get(2)?,
        tool_calls,
        tool_call_id: row.get(4)?,
        name: row.get(5)?,
        display_kind: row.get(7)?,
        display_metadata,
        uid: row.get(6)?,
        created_at: column_time(row, 9)?,
    })
}

fn stored_message_matches(stored: &Message, wanted: &Message) -> bool {
    stored.role == wanted.role
        && stored.content == wanted.content
        && stored.images == wanted.images
        && stored.videos == wanted.videos
        && stored.audio == wanted.audio
        && stored.reasoning == wanted.reasoning
        && stored.tool_calls == wanted.tool_calls
        && stored.tool_call_id == wanted.tool_call_id
        && stored.name == wanted.name
        && (wanted.display_kind.as_deref() == Some(hermes_core::STEER_DISPLAY_KIND)
            || stored.display_kind == wanted.display_kind)
        && stored.display_metadata == wanted.display_metadata
        && (wanted.uid.is_none() || stored.uid == wanted.uid)
        && stored.created_at == wanted.created_at
}

/// Refuse raw media at the durable history boundary.
///
/// The agent ingests inbound audio and video into its session-scoped retained
/// store and persists the resulting text projection, so this boundary keeps
/// media bytes out of SQLite while the saved markers stay replayable.
fn validate_message_for_storage(message: &Message) -> HermesResult<()> {
    if !message.videos.is_empty() {
        return Err(HermesError::Validation(
            "persisting raw video attachments in session history is not supported".to_owned(),
        ));
    }
    if !message.audio.is_empty() {
        return Err(HermesError::Validation(
            "persisting raw audio attachments in session history is not supported".to_owned(),
        ));
    }
    if approx_message_bytes(message) > MAX_LOAD_MESSAGES_BYTES {
        return Err(HermesError::Validation(format!(
            "persisted message must not exceed {MAX_LOAD_MESSAGES_BYTES} approximate bytes"
        )));
    }
    Ok(())
}

fn validate_messages_for_storage(messages: &[Message]) -> HermesResult<()> {
    if messages.len() > MAX_LOAD_MESSAGES_ROWS {
        return Err(HermesError::Validation(format!(
            "message batch must not exceed {MAX_LOAD_MESSAGES_ROWS} rows"
        )));
    }
    let mut seen_uids = std::collections::HashSet::new();
    let mut total_bytes = 0_usize;
    for message in messages {
        validate_message_for_storage(message)?;
        total_bytes = total_bytes.saturating_add(approx_message_bytes(message));
        if total_bytes > MAX_LOAD_MESSAGES_BYTES {
            return Err(HermesError::Validation(format!(
                "persisted message batch must not exceed {MAX_LOAD_MESSAGES_BYTES} approximate bytes"
            )));
        }
        if let Some(uid) = message.uid.as_deref()
            && !seen_uids.insert(uid)
        {
            return Err(HermesError::Validation(
                "message batch contains a duplicate message_uid".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Refuse a raw `display_metadata` value beyond the reader's byte bound.
///
/// This is the single source of truth for [`MAX_DISPLAY_METADATA_BYTES`]:
/// values landing in the `display_metadata` column are measured here before
/// they are written, so a stored row can always be read back by
/// [`message_from_row`] instead of stranding it with [`StorageErr::Oversized`]
/// at read time.
fn validate_raw_display_metadata_len(raw: Option<&str>) -> HermesResult<()> {
    if raw.is_some_and(|value| value.len() > MAX_DISPLAY_METADATA_BYTES) {
        return Err(HermesError::Storage(
            StorageErr::Oversized {
                limit: MAX_DISPLAY_METADATA_BYTES,
            }
            .to_string(),
        ));
    }
    Ok(())
}

/// Serialize one message's display metadata for durable storage, refusing any
/// value the reader would later reject.
///
/// [`approx_message_bytes`] counts unescaped key and value lengths, so a map
/// whose characters JSON must escape (quotes above all) can stay inside the
/// whole-message approximate budget while its exact serialization grows past
/// [`MAX_DISPLAY_METADATA_BYTES`]. [`message_from_row`] refuses such a blob at
/// read time with [`StorageErr::Oversized`], which would strand the row
/// permanently, so every write path serializes through this helper and is
/// refused with the same error class before any row lands.
fn serialize_display_metadata(
    metadata: Option<&serde_json::Map<String, serde_json::Value>>,
) -> HermesResult<Option<String>> {
    let Some(metadata) = metadata else {
        return Ok(None);
    };
    let serialized = serde_json::to_string(metadata)?;
    validate_raw_display_metadata_len(Some(&serialized))?;
    Ok(Some(serialized))
}

/// Validate the stored transcript a no-history [`StateStore::fork_session`] is
/// about to copy, returning the row count the copy inserts (display-only
/// refused-ask rows are validated but not copied).
///
/// The `INSERT ... SELECT` copy never passes through the Rust message
/// validation path, so the source rows are checked inside the copying
/// transaction instead. The row cap and the approximate byte budget fail with
/// [`HermesError::Validation`], matching the supplied-batch limits enforced
/// by [`validate_messages_for_storage`]; byte sizes are measured in SQL over
/// the persisted columns with `length(CAST(column AS BLOB))`, mirroring
/// [`approx_message_bytes`] (images are never persisted). Duplicate non-empty
/// durable message IDs cannot be produced by any public write path anymore, so
/// their presence marks a tampered or pre-validation legacy store and fails
/// with [`HermesError::Storage`]. Everything is checked before the forked
/// session row is created.
/// Copy a source session's stored rows into a fork's transcript.
///
/// Display-only refused asks are never replayed (the fork's transcript is a
/// model context), and rows whose display visibility a removal tombstone
/// hides anywhere in the source's lineage are dropped, so a taken-back
/// message never resurrects in the fork. Rows keep their original transcript
/// positions.
fn fork_copy_source_rows(
    transaction: &Transaction<'_>,
    source_id: &SessionId,
    forked_id: &SessionId,
    hidden_rows: &BTreeSet<i64>,
) -> HermesResult<()> {
    if hidden_rows.is_empty() {
        transaction
            .execute(
                "INSERT INTO messages (
                    session_id, seq, role, content, reasoning, tool_calls_json,
                    tool_call_id, tool_name, created_at, message_uid, display_kind,
                    display_metadata
                )
                SELECT ?1, seq, role, content, reasoning, tool_calls_json,
                       tool_call_id, tool_name, created_at, message_uid, display_kind,
                       display_metadata
                FROM messages
                WHERE session_id = ?2 AND COALESCE(display_kind, '') <> ?3
                ORDER BY seq ASC, id ASC",
                params![
                    forked_id.as_str(),
                    source_id.as_str(),
                    REFUSED_ASK_DISPLAY_KIND
                ],
            )
            .storage()?;
        return Ok(());
    }
    let mut statement = transaction
        .prepare(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                    tool_name, message_uid, display_kind, display_metadata, created_at, seq, id
             FROM messages
             WHERE session_id = ?1 AND COALESCE(display_kind, '') <> ?2
             ORDER BY seq ASC, id ASC",
        )
        .storage()?;
    let mut rows = statement
        .query(params![source_id.as_str(), REFUSED_ASK_DISPLAY_KIND])
        .storage()?;
    let mut copied: Vec<(Message, i64)> = Vec::new();
    while let Some(row) = rows.next().storage()? {
        let id: i64 = row.get(11).storage()?;
        if hidden_rows.contains(&id) {
            continue;
        }
        let message = message_from_row(row).storage()?;
        let seq: i64 = row.get(10).storage()?;
        copied.push((message, seq));
    }
    drop(rows);
    drop(statement);
    for (message, seq) in &copied {
        insert_message_at_seq(transaction, forked_id, message, *seq)?;
    }
    Ok(())
}

fn validate_fork_source_rows(
    transaction: &Transaction<'_>,
    source_id: &SessionId,
) -> HermesResult<usize> {
    let (rows, total_bytes): (i64, i64) = transaction
        .query_row(
            "SELECT COUNT(*),
                    COALESCE(SUM(
                        length(CAST(content AS BLOB))
                        + COALESCE(length(CAST(reasoning AS BLOB)), 0)
                        + COALESCE(length(CAST(tool_calls_json AS BLOB)), 0)
                        + COALESCE(length(CAST(tool_call_id AS BLOB)), 0)
                        + COALESCE(length(CAST(tool_name AS BLOB)), 0)
                        + COALESCE(length(CAST(message_uid AS BLOB)), 0)
                        + COALESCE(length(CAST(display_kind AS BLOB)), 0)
                        + COALESCE(length(CAST(display_metadata AS BLOB)), 0)
                    ), 0)
             FROM messages WHERE session_id = ?1",
            params![source_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .storage()?;
    let row_cap = i64::try_from(MAX_LOAD_MESSAGES_ROWS).unwrap_or(i64::MAX);
    let byte_cap = i64::try_from(MAX_LOAD_MESSAGES_BYTES).unwrap_or(i64::MAX);
    if rows > row_cap {
        return Err(HermesError::Validation(format!(
            "fork source exceeds the {MAX_LOAD_MESSAGES_ROWS} row copy limit"
        )));
    }
    if total_bytes > byte_cap {
        return Err(HermesError::Validation(format!(
            "fork source exceeds the {MAX_LOAD_MESSAGES_BYTES} approximate byte copy limit"
        )));
    }
    let duplicate_uid = transaction
        .query_row(
            "SELECT 1 FROM messages
             WHERE session_id = ?1 AND message_uid != ''
             GROUP BY message_uid HAVING COUNT(*) > 1 LIMIT 1",
            params![source_id.as_str()],
            |row| row.get::<_, i64>(0),
        )
        .optional()
        .storage()?;
    if duplicate_uid.is_some() {
        return Err(HermesError::Storage(
            "fork source contains duplicate durable message IDs".to_owned(),
        ));
    }
    // The row and byte caps above hold over every stored row (the stricter
    // bound); the returned count names what the copy inserts, so the forked
    // session's message count matches its replayed transcript, which excludes
    // display-only refused-ask rows.
    let copyable_rows: i64 = transaction
        .query_row(
            "SELECT COUNT(*) FROM messages
             WHERE session_id = ?1 AND COALESCE(display_kind, '') <> ?2",
            params![source_id.as_str(), REFUSED_ASK_DISPLAY_KIND],
            |row| row.get(0),
        )
        .storage()?;
    count_to_usize(copyable_rows)
}

/// Collapse an untrusted memory key onto one safe line for markdown rendering.
///
/// Control characters, whitespace runs, Markdown delimiters, and HTML/XML
/// metacharacters collapse to single spaces, so a key can neither forge inline or
/// structural markup nor spill onto its own line. Keys that sanitize away entirely
/// fall back to `entry`.
fn sanitize_memory_key(key: &str) -> String {
    let mut sanitized = String::with_capacity(key.len());
    let mut pending_space = false;
    for ch in key.chars() {
        if ch.is_control()
            || ch.is_whitespace()
            || matches!(
                ch,
                '*' | '`'
                    | '#'
                    | '['
                    | ']'
                    | '\\'
                    | '<'
                    | '>'
                    | '&'
                    | '!'
                    | '('
                    | ')'
                    | '_'
                    | '~'
                    | '|'
            )
        {
            pending_space = true;
            continue;
        }
        if pending_space && !sanitized.is_empty() {
            sanitized.push(' ');
        }
        pending_space = false;
        sanitized.push(ch);
    }
    if sanitized.is_empty() {
        "entry".to_owned()
    } else {
        sanitized
    }
}

/// Whether a line's leading text would begin structural markdown - headings,
/// ordered/unordered list items, quotes, tilde/backtick code fences, or
/// setext/thematic rules - once it starts a rendered line.
fn starts_structural_markdown(line: &str) -> bool {
    let trimmed = line.trim_start();
    if trimmed.starts_with('#')
        || matches!(trimmed, "-" | "*" | "+")
        || trimmed.starts_with("- ")
        || trimmed.starts_with("-\t")
        || trimmed.starts_with("* ")
        || trimmed.starts_with("*\t")
        || trimmed.starts_with("+ ")
        || trimmed.starts_with("+\t")
        || trimmed.starts_with('>')
        || trimmed.starts_with("---")
        || trimmed.starts_with("***")
        || trimmed.starts_with("___")
        || trimmed.starts_with("===")
        || trimmed.starts_with("```")
        || trimmed.starts_with("~~~")
    {
        return true;
    }
    let digits = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0
        && trimmed
            .as_bytes()
            .get(digits)
            .is_some_and(|byte| matches!(byte, b'.' | b')'))
        && trimmed
            .as_bytes()
            .get(digits + 1)
            .is_none_or(|byte| matches!(byte, b' ' | b'\t'))
}

/// Neutralize inline markdown hazards in one pass over a single line.
///
/// Every character is escaped at most once: backslashes are doubled before
/// the bracket escapes exist, so an attacker-supplied `\[` becomes `\\\[` -
/// the leading `\\` renders as one literal backslash and the `\[` stays an
/// escape. Without the doubling, `\[` would pass through as `\\[`, where the
/// leading `\\` consumes itself and leaves the `[` live for link syntax.
/// `&` and `<` are entity-escaped so raw HTML/XML openers and character
/// references cannot smuggle markup.
fn sanitize_memory_inline(text: &str) -> String {
    let mut sanitized = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => sanitized.push_str("\\\\"),
            '&' => sanitized.push_str("&amp;"),
            '<' => sanitized.push_str("&lt;"),
            '[' => sanitized.push_str("\\["),
            ']' => sanitized.push_str("\\]"),
            _ => sanitized.push(character),
        }
    }
    sanitized
}

/// Neutralize untrusted memory content for markdown rendering.
///
/// `\n` is kept and `\r` becomes `\n`; every other control character becomes a
/// space. Every continuation line (`index > 0`) is prefixed with two spaces so
/// nothing - including plain paragraphs after blank lines, ordered lists, or
/// tilde/backtick fences - can break out to column 0 of the `# Memory` block.
/// Leading structural markdown tokens on continuation lines are also escaped
/// with a backslash so nested headings, lists, quotes, or fences cannot forge
/// prompt structure inside the list item. Inline links, raw HTML/XML openers,
/// character-reference smuggling, and backslashes that would disarm the
/// bracket escapes are neutralized on every line.
fn sanitize_memory_content(content: &str) -> String {
    let mut normalized = String::with_capacity(content.len());
    for ch in content.chars() {
        match ch {
            '\n' | '\r' => normalized.push('\n'),
            _ if ch.is_control() => normalized.push(' '),
            _ => normalized.push(ch),
        }
    }
    let mut sanitized = String::with_capacity(normalized.len());
    for (index, line) in normalized.split('\n').enumerate() {
        if index > 0 {
            sanitized.push_str("\n  ");
            if starts_structural_markdown(line) {
                let trimmed = line.trim_start();
                let indent_len = line.len() - trimmed.len();
                sanitized.push_str(&line[..indent_len]);
                sanitized.push('\\');
                sanitized.push_str(&sanitize_memory_inline(trimmed));
            } else {
                sanitized.push_str(&sanitize_memory_inline(line));
            }
        } else if starts_structural_markdown(line) {
            sanitized.push_str("  \\");
            sanitized.push_str(&sanitize_memory_inline(line.trim_start()));
        } else {
            sanitized.push_str(&sanitize_memory_inline(line));
        }
    }
    sanitized
}

fn approx_memory_bytes(entry: &MemoryEntry) -> usize {
    let tags_bytes: usize = entry
        .tags
        .iter()
        .map(String::len)
        .fold(0_usize, usize::saturating_add);
    entry
        .id
        .len()
        .saturating_add(entry.scope.as_str().len())
        .saturating_add(entry.key.len())
        .saturating_add(entry.content.len())
        .saturating_add(tags_bytes)
}

fn approx_message_bytes(message: &Message) -> usize {
    let tool_bytes: usize = message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    let image_bytes = message.images.iter().fold(0_usize, |total, image| {
        total
            .saturating_add(image.media_type.len())
            .saturating_add(image.data_base64.len())
            .saturating_add(image.detail.as_ref().map_or(0, String::len))
    });
    let audio_bytes = message.audio.iter().fold(0_usize, |total, audio| {
        total
            .saturating_add(audio.media_type.len())
            .saturating_add(audio.data_base64.len())
    });
    let display_metadata_bytes = message.display_metadata.as_ref().map_or(0, |metadata| {
        metadata.iter().fold(0_usize, |total, (key, value)| {
            total
                .saturating_add(key.len())
                .saturating_add(value.to_string().len())
        })
    });
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(message.uid.as_ref().map_or(0, String::len))
        .saturating_add(message.display_kind.as_ref().map_or(0, String::len))
        .saturating_add(display_metadata_bytes)
        .saturating_add(tool_bytes)
        .saturating_add(image_bytes)
        .saturating_add(audio_bytes)
}

fn compression_from_row(row: &Row<'_>) -> rusqlite::Result<CompressionRecord> {
    Ok(CompressionRecord {
        id: row.get(0)?,
        session_id: SessionId(row.get(1)?),
        before_count: column_usize(row, 2)?,
        after_count: column_usize(row, 3)?,
        summary_note: row.get(4)?,
        created_at: column_time(row, 5)?,
    })
}

fn memory_from_row(row: &Row<'_>) -> rusqlite::Result<MemoryEntry> {
    let raw_scope: String = row.get(1)?;
    let scope = MemoryScope::parse(&raw_scope).ok_or_else(|| {
        conversion_error(
            1,
            StorageErr::InvalidEnum {
                kind: "memory scope",
                value: raw_scope,
            },
        )
    })?;
    Ok(MemoryEntry {
        id: row.get(0)?,
        scope,
        key: row.get(2)?,
        content: row.get(3)?,
        tags: column_json(row, 4)?,
        updated_at: column_time(row, 5)?,
    })
}

fn cron_job_from_row(row: &Row<'_>) -> rusqlite::Result<CronJobRecord> {
    let enabled: i64 = row.get(6)?;
    Ok(CronJobRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        schedule: row.get(2)?,
        prompt: row.get(3)?,
        platform: row.get(4)?,
        target: row.get(5)?,
        enabled: enabled != 0,
        next_run_at: column_optional_time(row, 7)?,
        last_run_at: column_optional_time(row, 8)?,
        last_status: row.get(9)?,
        created_at: column_time(row, 10)?,
    })
}

fn cron_run_from_row(row: &Row<'_>) -> rusqlite::Result<CronRunRecord> {
    Ok(CronRunRecord {
        id: row.get(0)?,
        job_id: row.get(1)?,
        started_at: column_time(row, 2)?,
        finished_at: column_optional_time(row, 3)?,
        status: row.get(4)?,
        summary: row.get(5)?,
    })
}

fn cron_unreachable_retry_from_row(row: &Row<'_>) -> rusqlite::Result<CronUnreachableRetryRecord> {
    Ok(CronUnreachableRetryRecord {
        job_id: row.get(0)?,
        attempt: row.get(1)?,
        next_retry_at: column_optional_time(row, 2)?,
        natural_next_run_at: column_optional_time(row, 3)?,
        updated_at: column_time(row, 4)?,
    })
}

fn search_hit_from_row(row: &Row<'_>) -> rusqlite::Result<SearchHit> {
    let created_at = column_time(row, 4)?;
    Ok(SearchHit {
        message_id: row.get(0)?,
        session_id: SessionId(row.get(1)?),
        session_title: row.get(2)?,
        role: row.get(3)?,
        timestamp: Some(created_at.unix_timestamp()),
        snippet: row.get(5)?,
        rank: row.get(6)?,
    })
}

/// Session scope for a direct message-table search.
#[derive(Clone, Copy)]
enum SearchOwners<'a> {
    /// Root sessions only.
    Roots,
    /// The named sessions, in the caller's order.
    List(&'a [SessionId]),
}

/// One raw search candidate before logical-message deduplication.
struct RawSearchHit {
    hit: SearchHit,
    uid: Option<String>,
    content: String,
    tool_calls: String,
    tool_name: String,
    archived: bool,
}

fn bind_text(values: &mut Vec<SqlValue>, text: String) -> String {
    values.push(SqlValue::Text(text));
    format!("?{}", values.len())
}

fn bind_integer(values: &mut Vec<SqlValue>, value: i64) -> String {
    values.push(SqlValue::Integer(value));
    format!("?{}", values.len())
}

fn query_search_source(
    connection: &Connection,
    archived: bool,
    query: &str,
    owners: SearchOwners<'_>,
    role_filter: Option<&[String]>,
    scope: Option<&SenderScope>,
    relaxed: bool,
) -> HermesResult<Vec<RawSearchHit>> {
    if let SearchOwners::List(list) = owners
        && list.is_empty()
    {
        return Ok(Vec::new());
    }
    let mut values: Vec<SqlValue> = Vec::new();
    let mut where_parts: Vec<String> = Vec::new();
    match owners {
        SearchOwners::Roots => where_parts.push("+s.parent_session_id IS NULL".to_owned()),
        SearchOwners::List(list) => {
            let mut placeholders = Vec::with_capacity(list.len());
            for session_id in list {
                placeholders.push(bind_text(&mut values, session_id.as_str().to_owned()));
            }
            where_parts.push(format!("m.session_id IN ({})", placeholders.join(",")));
        }
    }
    if let Some(roles) = role_filter.filter(|roles| !roles.is_empty()) {
        let mut placeholders = Vec::with_capacity(roles.len());
        for role in roles {
            placeholders.push(bind_text(&mut values, role.clone()));
        }
        where_parts.push(format!("m.role IN ({})", placeholders.join(",")));
    }
    where_parts.push("COALESCE(m.display_kind, '') <> 'hidden'".to_owned());
    let (scope_sql, scope_params) =
        sender_scope_predicate(scope, "s", values.len().saturating_add(1));
    where_parts.push(scope_sql);
    values.extend(scope_params.into_iter().map(SqlValue::Text));

    let query_expression = if relaxed {
        relaxed_fts_query(query)
    } else {
        sanitize_fts_query(query)
    };
    let (fts_table, row_table, id_expr, fts_query) = if archived {
        (
            "messages_archive_fts",
            "messages_archive",
            "m.original_id",
            query_expression,
        )
    } else {
        ("messages_fts", "messages", "m.id", query_expression)
    };
    let snippet_source = if let Some(fts_query) = fts_query.as_deref() {
        let placeholder = bind_text(&mut values, fts_query.to_owned());
        where_parts.push(format!("{fts_table} MATCH {placeholder}"));
        format!(
            "substr(snippet({fts_table}, 1, '', '', '...', 16), 1, {})",
            MAX_LIKE_SNIPPET_CHARS.saturating_add(1)
        )
    } else {
        let pattern = format!("%{}%", escape_like(query));
        let placeholder = bind_text(&mut values, pattern);
        where_parts.push(format!("m.content LIKE {placeholder} ESCAPE '\\'"));
        format!(
            "substr(m.content, 1, {})",
            MAX_LIKE_SNIPPET_CHARS.saturating_add(1)
        )
    };
    let (from_sql, rank_expr) = if fts_query.is_some() {
        (
            format!(
                "{fts_table} JOIN {row_table} m ON m.{id_column} = {fts_table}.rowid \
                 JOIN sessions s ON s.id = m.session_id",
                id_column = if archived { "archive_id" } else { "id" }
            ),
            format!("bm25({fts_table})"),
        )
    } else {
        (
            format!("{row_table} m JOIN sessions s ON s.id = m.session_id"),
            "0.0".to_owned(),
        )
    };
    let limit_placeholder = bind_integer(
        &mut values,
        i64::try_from(MAX_SEARCH_SOURCE_ROWS).unwrap_or(i64::MAX),
    );
    let sql = format!(
        "SELECT {id_expr}, m.session_id, s.title, m.role, m.created_at, m.content,
                {snippet_source}, {rank_expr}, m.message_uid,
                COALESCE(m.tool_calls_json, ''), COALESCE(m.tool_name, ''),
                COALESCE(m.display_kind, '')
         FROM {from_sql}
         WHERE {}
         ORDER BY {rank_expr}, {id_expr}
         LIMIT {limit_placeholder}",
        where_parts.join(" AND ")
    );
    let mut statement = connection.prepare(&sql).storage()?;
    let rows = statement
        .query_map(params_from_iter(values.iter()), |row| {
            let created_at = column_time(row, 4)?;
            let role: String = row.get(3)?;
            Ok(RawSearchHit {
                hit: SearchHit {
                    message_id: row.get(0)?,
                    session_id: SessionId(row.get(1)?),
                    session_title: row.get(2)?,
                    role,
                    timestamp: Some(created_at.unix_timestamp()),
                    snippet: row.get(6)?,
                    rank: row.get(7)?,
                },
                uid: row.get(8)?,
                content: row.get(5)?,
                tool_calls: row.get(9)?,
                tool_name: row.get(10)?,
                archived,
            })
        })
        .storage()?;
    let mut out = Vec::new();
    let mut used_bytes = 0_usize;
    for row in rows {
        let hit = row.storage()?;
        let row_bytes = hit
            .content
            .len()
            .saturating_add(hit.tool_calls.len())
            .saturating_add(hit.tool_name.len());
        if !out.is_empty() && used_bytes.saturating_add(row_bytes) > MAX_SEARCH_SOURCE_BYTES {
            break;
        }
        used_bytes = used_bytes.saturating_add(row_bytes);
        out.push(hit);
    }
    Ok(out)
}

fn dedupe_raw_hits(hits: Vec<RawSearchHit>) -> Vec<RawSearchHit> {
    let mut kept: BTreeMap<(String, String, String, String, String), RawSearchHit> =
        BTreeMap::new();
    let mut anonymous = Vec::new();
    for candidate in hits {
        let Some(uid) = candidate
            .uid
            .as_deref()
            .filter(|uid| !uid.is_empty())
            .map(str::to_owned)
        else {
            anonymous.push(candidate);
            continue;
        };
        let key = (
            candidate.hit.session_id.as_str().to_owned(),
            uid,
            candidate.content.clone(),
            candidate.tool_calls.clone(),
            candidate.tool_name.clone(),
        );
        let replace = kept.get(&key).is_some_and(|existing| {
            (!candidate.archived && existing.archived)
                || (candidate.archived == existing.archived
                    && candidate.hit.message_id < existing.hit.message_id)
        });
        if replace || !kept.contains_key(&key) {
            kept.insert(key, candidate);
        }
    }
    anonymous.extend(kept.into_values());
    anonymous
}

fn sort_raw_hits(hits: &mut [RawSearchHit], sort: SearchSort) {
    match sort {
        SearchSort::Relevance => hits.sort_by(|left, right| {
            left.hit
                .rank
                .total_cmp(&right.hit.rank)
                .then_with(|| {
                    right
                        .hit
                        .timestamp
                        .unwrap_or(0)
                        .cmp(&left.hit.timestamp.unwrap_or(0))
                })
                .then_with(|| left.hit.message_id.cmp(&right.hit.message_id))
        }),
        SearchSort::Newest => hits.sort_by(|left, right| {
            right
                .hit
                .timestamp
                .unwrap_or(0)
                .cmp(&left.hit.timestamp.unwrap_or(0))
                .then_with(|| left.hit.rank.total_cmp(&right.hit.rank))
                .then_with(|| right.hit.message_id.cmp(&left.hit.message_id))
        }),
        SearchSort::Oldest => hits.sort_by(|left, right| {
            left.hit
                .timestamp
                .unwrap_or(0)
                .cmp(&right.hit.timestamp.unwrap_or(0))
                .then_with(|| left.hit.rank.total_cmp(&right.hit.rank))
                .then_with(|| left.hit.message_id.cmp(&right.hit.message_id))
        }),
    }
}

struct RecallRow {
    id: i64,
    session_id: SessionId,
    message: Message,
    visibility: RowVisibility,
    digest: DisplayDigest,
}

impl RecallRow {
    fn stored(&self) -> StoredMessage {
        StoredMessage {
            id: self.id,
            session_id: self.session_id.clone(),
            message: self.message.clone(),
            visibility: self.visibility,
        }
    }
}

/// Build one anchored view from already loaded recall rows.
fn anchored_view_from_rows(
    rows: &[RecallRow],
    anchor: i64,
    window: usize,
    bookend: usize,
    keep_roles: Option<&[String]>,
) -> AnchoredView {
    let Some(anchor_index) = rows.iter().position(|row| row.id == anchor) else {
        return AnchoredView::default();
    };
    let before_start = anchor_index.saturating_sub(window);
    let after_end = anchor_index
        .saturating_add(1)
        .saturating_add(window)
        .min(rows.len());
    let raw_window = &rows[before_start..after_end];
    let Some(first_id) = raw_window.first().map(|row| row.id) else {
        return AnchoredView::default();
    };
    let last_id = raw_window.last().map_or(first_id, |row| row.id);
    let role_kept = |row: &RecallRow| {
        keep_roles.is_none_or(|roles| {
            let role = role_to_str(row.message.role);
            roles.iter().any(|candidate| candidate.as_str() == role)
        })
    };
    let projected = raw_window
        .iter()
        .filter(|row| row.id == anchor || role_kept(row))
        .map(RecallRow::stored)
        .collect();
    let mut bookend_start = Vec::new();
    let mut bookend_end = Vec::new();
    if bookend > 0 {
        let eligible: Vec<&RecallRow> = rows
            .iter()
            .filter(|row| role_kept(row) && !row.message.content.is_empty())
            .collect();
        for row in eligible
            .iter()
            .copied()
            .filter(|row| row.id < first_id)
            .take(bookend)
        {
            bookend_start.push(row.stored());
        }
        let trailing: Vec<&RecallRow> = eligible
            .iter()
            .copied()
            .filter(|row| row.id > last_id)
            .collect();
        let start = trailing.len().saturating_sub(bookend);
        bookend_end.extend(trailing[start..].iter().map(|row| row.stored()));
    }
    AnchoredView {
        window: projected,
        before: anchor_index.saturating_sub(before_start),
        after: after_end.saturating_sub(anchor_index.saturating_add(1)),
        bookend_start,
        bookend_end,
    }
}

fn recall_row_from_row(row: &Row<'_>, session_id: &SessionId) -> rusqlite::Result<RecallRow> {
    let raw_role: String = row.get(0)?;
    let raw_tool_calls: Option<String> = row.get(3)?;
    let message = message_from_row(row)?;
    let id: i64 = row.get(10)?;
    let digest = DisplayDigest::text(
        raw_role,
        message.content.clone(),
        message.created_at.unix_timestamp(),
    )
    .with_tools(
        message.tool_call_id.clone(),
        message.name.clone(),
        raw_tool_calls.unwrap_or_default(),
    );
    Ok(RecallRow {
        id,
        session_id: session_id.clone(),
        message,
        visibility: RowVisibility::Active,
        digest,
    })
}

fn load_recall_rows_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<RecallRow>> {
    let mut rows = Vec::new();
    {
        let mut statement = connection
            .prepare(
                "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                        tool_name, message_uid, display_kind, display_metadata,
                        created_at, id
                 FROM messages WHERE session_id = ?1",
            )
            .storage()?;
        let mapped = statement
            .query_map(params![session_id.as_str()], |row| {
                recall_row_from_row(row, session_id)
            })
            .storage()?;
        for row in mapped {
            rows.push(row.storage()?);
        }
    }
    {
        let mut statement = connection
            .prepare(
                "SELECT role, content, reasoning, tool_calls_json, tool_call_id,
                        tool_name, message_uid, display_kind, display_metadata,
                        created_at, original_id
                 FROM messages_archive WHERE session_id = ?1",
            )
            .storage()?;
        let mapped = statement
            .query_map(params![session_id.as_str()], |row| {
                let mut row = recall_row_from_row(row, session_id)?;
                row.visibility = RowVisibility::CompactionArchived;
                Ok(row)
            })
            .storage()?;
        for row in mapped {
            rows.push(row.storage()?);
        }
    }
    rows.sort_by_key(|row| row.id);
    Ok(rows)
}

fn visible_recall_rows_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<Vec<RecallRow>> {
    let rows = load_recall_rows_on(connection, session_id)?;
    let mut copies: Vec<HistoryCopy> = Vec::with_capacity(rows.len());
    for row in &rows {
        let mut copy =
            HistoryCopy::display(row.id, session_id.as_str().to_owned(), row.digest.clone());
        if let Some(uid) = row.message.uid.as_deref().filter(|uid| !uid.is_empty()) {
            copy = copy.with_uid(uid.to_owned());
        }
        if is_hidden_display_kind(row.message.display_kind.as_deref()) {
            copy = copy.model_only();
        }
        copies.push(copy);
    }
    for ancestor in session_lineage_on(connection, session_id)? {
        append_removed_identity_copies(connection, &ancestor, ancestor.as_str(), &mut copies)?;
    }
    let visible: BTreeSet<i64> = resolve_history(&copies).visible_ids.into_iter().collect();
    Ok(rows
        .into_iter()
        .filter(|row| visible.contains(&row.id))
        .collect())
}

fn recall_visible_id_cached(
    connection: &Connection,
    session_id: &SessionId,
    cache: &mut BTreeMap<String, Arc<BTreeSet<i64>>>,
) -> HermesResult<Arc<BTreeSet<i64>>> {
    if let Some(visible) = cache.get(session_id.as_str()) {
        return Ok(Arc::clone(visible));
    }
    let visible = Arc::new(
        visible_recall_rows_on(connection, session_id)?
            .into_iter()
            .map(|row| row.id)
            .collect::<BTreeSet<i64>>(),
    );
    cache.insert(session_id.as_str().to_owned(), Arc::clone(&visible));
    Ok(visible)
}

fn steer_marker_text(text: &str) -> Option<String> {
    const LEAD: &str = "[OUT-OF-BAND USER MESSAGE";
    const CLOSE: &str = "[/OUT-OF-BAND USER MESSAGE]";
    let start = text.find(LEAD)?;
    let after_lead = start.saturating_add(LEAD.len());
    let body_start = text
        .get(after_lead..)
        .and_then(|rest| rest.find('\n'))
        .map_or(after_lead, |offset| {
            after_lead.saturating_add(offset).saturating_add(1)
        });
    let end = text
        .get(body_start..)?
        .find(CLOSE)
        .map(|offset| body_start.saturating_add(offset))?;
    let body = text.get(body_start..end)?.trim();
    (!body.is_empty()).then(|| body.to_owned())
}

fn describe_skill_invocation(content: &str, separator: &str) -> Option<String> {
    const PREFIX: &str = "[IMPORTANT: The user has invoked the ";
    const SINGLE_SKILL_MARKER: &str = "The full skill content is loaded below.]";
    const INSTRUCTION: &str =
        "The user has provided the following instruction alongside the skill invocation: ";
    const RUNTIME_NOTE: &str = "\n\n[Runtime note:";
    const BUNDLE_MARKER: &str = " skill bundle,";
    const BUNDLE_INSTRUCTION: &str = "\nUser instruction: ";
    const BUNDLE_FIRST_SKILL_BLOCK: &str = "\n\n[Loaded as part of the ";
    const EXCERPT_JOINT: char = '\x1e';

    let rest = content.strip_prefix(PREFIX)?;
    let name = rest
        .strip_prefix('"')
        .and_then(|quoted| quoted.find('"').and_then(|end| quoted.get(..end)))
        .unwrap_or_default()
        .trim();
    let cut_after = |marker: &str, stop_marker: &str, find: fn(&str, &str) -> Option<usize>| {
        let index = find(content, marker)?;
        let after = content.get(index + marker.len()..)?;
        let body = after.split(stop_marker).next().unwrap_or(after).trim();
        (!body.is_empty()).then(|| body.to_owned())
    };
    let instruction = if content.contains(BUNDLE_MARKER) {
        cut_after(
            BUNDLE_INSTRUCTION,
            BUNDLE_FIRST_SKILL_BLOCK,
            |text, marker| text.find(marker),
        )
    } else if content.contains(SINGLE_SKILL_MARKER) {
        cut_after(INSTRUCTION, RUNTIME_NOTE, |text, marker| text.rfind(marker))
    } else {
        None
    };
    if let Some(instruction) = instruction
        && instruction != content
    {
        let collapsed = instruction
            .split(EXCERPT_JOINT)
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !collapsed.is_empty() {
            return Some(if name.is_empty() {
                collapsed
            } else {
                format!("{}{separator}{collapsed}", skill_label(name))
            });
        }
    }
    (!name.is_empty()).then(|| skill_label(name))
}

fn skill_label(name: &str) -> String {
    if name.starts_with('/') {
        name.to_owned()
    } else {
        format!("/{name}")
    }
}

fn user_prompt_text(message: &Message) -> String {
    if message.role != Role::User {
        return String::new();
    }
    let kind = message.display_kind.as_deref();
    if is_hidden_display_kind(kind) || is_machinery_display_kind(kind) {
        return String::new();
    }
    if kind == Some(STEER_DISPLAY_KIND) {
        return steer_marker_text(&message.content)
            .unwrap_or_else(|| message.content.clone())
            .trim()
            .to_owned();
    }
    let input = UserRowInput::from_message(message);
    let verdict = classify_user_row_provenance(&input, false);
    if verdict.is_summary || verdict.is_synthetic {
        return String::new();
    }
    let text = if verdict.human_text.is_empty() {
        message.content.as_str()
    } else {
        verdict.human_text.as_str()
    };
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    describe_skill_invocation(text, " ").unwrap_or_else(|| text.to_owned())
}

fn column_u64(row: &Row<'_>, column: usize) -> rusqlite::Result<u64> {
    let value: i64 = row.get(column)?;
    u64::try_from(value).map_err(|_| {
        conversion_error(
            column,
            StorageErr::IntegerRange {
                column,
                value: value.to_string(),
            },
        )
    })
}

fn column_usize(row: &Row<'_>, column: usize) -> rusqlite::Result<usize> {
    let value = column_u64(row, column)?;
    usize::try_from(value).map_err(|_| {
        conversion_error(
            column,
            StorageErr::IntegerRange {
                column,
                value: value.to_string(),
            },
        )
    })
}

fn column_role(row: &Row<'_>, column: usize) -> rusqlite::Result<Role> {
    let raw: String = row.get(column)?;
    role_from_str(&raw).ok_or_else(|| {
        conversion_error(
            column,
            StorageErr::InvalidEnum {
                kind: "role",
                value: raw,
            },
        )
    })
}

fn column_json<T: DeserializeOwned>(row: &Row<'_>, column: usize) -> rusqlite::Result<T> {
    let raw: String = row.get(column)?;
    serde_json::from_str(&raw)
        .map_err(|source| conversion_error(column, StorageErr::Json { column, source }))
}

fn column_time(row: &Row<'_>, column: usize) -> rusqlite::Result<OffsetDateTime> {
    let raw: String = row.get(column)?;
    parse_time(column, &raw)
}

fn column_optional_time(row: &Row<'_>, column: usize) -> rusqlite::Result<Option<OffsetDateTime>> {
    let raw: Option<String> = row.get(column)?;
    raw.map_or(Ok(None), |value| parse_time(column, &value).map(Some))
}

fn column_epoch_seconds(row: &Row<'_>, index: usize) -> rusqlite::Result<Option<f64>> {
    let value: Option<f64> = row.get(index)?;
    match value {
        Some(value) if !value.is_finite() || value < 0.0 => {
            Err(rusqlite::Error::FromSqlConversionFailure(
                index,
                rusqlite::types::Type::Real,
                Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "turn_started_at is not a finite non-negative epoch",
                )),
            ))
        }
        _ => Ok(value),
    }
}

fn parse_time(column: usize, raw: &str) -> rusqlite::Result<OffsetDateTime> {
    OffsetDateTime::parse(raw, &Rfc3339)
        .map(|value| value.to_offset(UtcOffset::UTC))
        .map_err(|source| conversion_error(column, StorageErr::Timestamp { column, source }))
}

fn conversion_error(column: usize, source: StorageErr) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(column, Type::Text, Box::new(source))
}

fn role_to_str(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn role_from_str(raw: &str) -> Option<Role> {
    match raw {
        "system" => Some(Role::System),
        "user" => Some(Role::User),
        "assistant" => Some(Role::Assistant),
        "tool" => Some(Role::Tool),
        _ => None,
    }
}

fn encode_time(value: OffsetDateTime) -> String {
    let value = value.to_offset(UtcOffset::UTC);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:09}Z",
        value.year(),
        u8::from(value.month()),
        value.day(),
        value.hour(),
        value.minute(),
        value.second(),
        value.nanosecond()
    )
}

fn validate_webhook_platform(platform: &str) -> HermesResult<()> {
    if platform.trim().is_empty()
        || platform.len() > MAX_WEBHOOK_PLATFORM_BYTES
        || platform.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "webhook platform must be 1-64 non-whitespace bytes without control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_webhook_event_id(event_id: &str) -> HermesResult<()> {
    if event_id.trim().is_empty()
        || event_id.len() > MAX_WEBHOOK_EVENT_ID_BYTES
        || event_id.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "webhook event id must be 1-256 non-whitespace bytes without control characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_webhook_delivery_status(delivery_status: &str) -> HermesResult<()> {
    match delivery_status {
        "pending" | "persisted" | "sent" | "delivered" | "failed" | "legacy_unknown" => Ok(()),
        _ => Err(HermesError::Validation(
            "unsupported webhook delivery status".to_owned(),
        )),
    }
}

fn u64_to_i64(value: u64) -> HermesResult<i64> {
    i64::try_from(value).map_err(|_| HermesError::Storage(StorageErr::IntegerOverflow.to_string()))
}

/// Wall-clock Unix milliseconds for durable lease expiry columns.
fn wall_unix_millis(value: OffsetDateTime) -> HermesResult<i64> {
    let millis = value.unix_timestamp_nanos() / 1_000_000;
    i64::try_from(millis).map_err(|_| HermesError::Storage(StorageErr::IntegerOverflow.to_string()))
}

fn usize_to_i64(value: usize) -> HermesResult<i64> {
    let value = u64::try_from(value)
        .map_err(|_| HermesError::Storage(StorageErr::IntegerOverflow.to_string()))?;
    u64_to_i64(value)
}

fn bounded_list_limit(limit: usize) -> i64 {
    i64::try_from(limit.min(MAX_LIST_ROWS)).unwrap_or(i64::MAX)
}

fn count_to_usize(value: i64) -> HermesResult<usize> {
    usize::try_from(value).map_err(|_| {
        HermesError::Storage(
            StorageErr::IntegerRange {
                column: 0,
                value: value.to_string(),
            }
            .to_string(),
        )
    })
}

fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut clauses = Vec::new();
    for token in raw
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .take(16)
    {
        let escaped = token.replace('"', "\"\"");
        clauses.push(format!("\"{escaped}\""));
    }
    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" AND "))
    }
}

/// A relaxed any-word FTS query used only when an exact pass matched
/// nothing, as the per-session zero-result retry.
fn relaxed_fts_query(raw: &str) -> Option<String> {
    let mut clauses = Vec::new();
    for token in raw
        .split(|character: char| !character.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .take(16)
    {
        let escaped = token.replace('"', "\"\"");
        clauses.push(format!("\"{escaped}\""));
    }
    if clauses.len() < 2 {
        None
    } else {
        Some(clauses.join(" OR "))
    }
}

fn escape_like(raw: &str) -> String {
    let mut escaped = String::with_capacity(raw.len());
    for character in raw.chars() {
        if matches!(character, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}

/// Strip control, zero-width, and bidi characters from a title and collapse
/// whitespace runs. Returns `None` when nothing remains.
fn sanitize_session_title(title: &str) -> Option<String> {
    let filtered = title
        .chars()
        .filter(|character| !is_stripped_title_character(*character))
        .collect::<String>();
    let cleaned = filtered.split_whitespace().collect::<Vec<_>>().join(" ");
    (!cleaned.is_empty()).then_some(cleaned)
}

/// Whether a character is a control or invisible formatting character removed
/// from stored titles. Tabs, newlines, and carriage returns survive so the
/// following whitespace collapse turns them into a single separating space.
fn is_stripped_title_character(character: char) -> bool {
    (character.is_control() && !matches!(character, '\t' | '\n' | '\r'))
        || matches!(
            character,
            '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2069}'
                | '\u{FEFF}'
                | '\u{FFFC}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

/// Split a candidate title into its unnumbered base and optional ` #N` suffix.
fn split_numbered_title(title: &str) -> (&str, Option<u64>) {
    if let Some((base, suffix)) = title.rsplit_once(" #")
        && !base.is_empty()
        && !suffix.is_empty()
        && suffix.chars().all(|character| character.is_ascii_digit())
        && let Ok(number) = suffix.parse::<u64>()
    {
        return (base, Some(number));
    }
    (title, None)
}

/// Whether another session currently holds `title`.
fn title_held_by_other(
    connection: &Connection,
    session_id: &SessionId,
    title: &str,
) -> HermesResult<bool> {
    let held: Option<i64> = connection
        .query_row(
            "SELECT 1 FROM sessions WHERE title = ?1 AND id != ?2 LIMIT 1",
            params![title, session_id.as_str()],
            |row| row.get(0),
        )
        .optional()
        .storage()?;
    Ok(held.is_some())
}

/// Next unique `#N` title for `base_title` as seen through `connection`.
fn next_title_in_lineage_on(connection: &Connection, base_title: &str) -> HermesResult<String> {
    let (base, _) = split_numbered_title(base_title);
    let pattern = format!("{} #%", escape_like(base));
    let mut statement = connection
        .prepare("SELECT title FROM sessions WHERE title = ?1 OR title LIKE ?2 ESCAPE '\\'")
        .storage()?;
    let titles = statement
        .query_map(params![base, pattern], |row| row.get::<_, String>(0))
        .storage()?
        .collect::<rusqlite::Result<Vec<_>>>()
        .storage()?;
    if titles.is_empty() {
        return Ok(base.to_owned());
    }
    let mut highest = 1_u64;
    for title in &titles {
        if let (_, Some(number)) = split_numbered_title(title) {
            highest = highest.max(number);
        }
    }
    Ok(format!("{base} #{}", highest.saturating_add(1)))
}

/// Apply provenance ranking, unique-title numbering, and a compare-and-swap
/// update inside the caller's write transaction.
fn set_title_in_transaction(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    title: &str,
    source: TitleSource,
) -> HermesResult<Option<String>> {
    let current: Option<(String, Option<String>, i64)> = transaction
        .query_row(
            "SELECT title, title_source, hidden FROM sessions WHERE id = ?1",
            params![session_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .storage()?;
    let Some((current_title, current_source, hidden)) = current else {
        return Ok(None);
    };
    if reject_hidden_canonical_bot_chat_rename(&current_title, hidden != 0, title, source)? {
        return Ok(None);
    }
    let current_untitled = current_title.trim().is_empty();
    if matches!(source, TitleSource::Derived | TitleSource::Llm) && !current_untitled {
        let current_rank = current_source
            .as_deref()
            .and_then(TitleSource::parse)
            .map_or(TitleSource::User.rank(), TitleSource::rank);
        let allowed = match source {
            TitleSource::Derived => current_rank == TitleSource::Derived.rank(),
            TitleSource::Llm => current_rank < TitleSource::Llm.rank(),
            TitleSource::User => true,
        };
        if !allowed {
            return Ok(None);
        }
    }

    let mut candidate = title.to_owned();
    let mut attempts = 0_usize;
    while title_held_by_other(transaction, session_id, &candidate)? {
        attempts = attempts.saturating_add(1);
        if attempts > 1_000 {
            return Err(HermesError::Conflict(format!(
                "title '{title}' is already in use"
            )));
        }
        candidate = next_title_in_lineage_on(transaction, &candidate)?;
    }

    let updated_at = encode_time(OffsetDateTime::now_utc());
    let changed = transaction
        .execute(
            "UPDATE sessions SET title = ?1, title_source = ?2, updated_at = ?3 \
             WHERE id = ?4 AND title IS ?5 AND title_source IS ?6",
            params![
                candidate.as_str(),
                source.as_str(),
                updated_at,
                session_id.as_str(),
                current_title.as_str(),
                current_source.as_deref()
            ],
        )
        .storage()?;
    if changed == 1 {
        Ok(Some(candidate))
    } else {
        Ok(None)
    }
}

/// Refuse or skip moving a hidden canonical `Bot Chat` off its identity title.
///
/// Hidden is the discriminator (canonical chats are born hidden; a visible
/// session merely named `Bot Chat` stays renameable). The guard is
/// provenance-blind: it applies before any authority ranking, and only a write
/// that keeps the exact canonical title may land. User writes are refused with
/// a validation error; automatic writes return `Ok(true)` so the caller leaves
/// the row untouched.
fn reject_hidden_canonical_bot_chat_rename(
    current_title: &str,
    hidden: bool,
    next_title: &str,
    source: TitleSource,
) -> HermesResult<bool> {
    if !hidden
        || current_title != CANONICAL_BOT_CHAT_TITLE
        || next_title == CANONICAL_BOT_CHAT_TITLE
    {
        return Ok(false);
    }
    if source == TitleSource::User {
        return Err(HermesError::Validation(
            "This is the bot's canonical Bot Chat - its name is its identity, and renaming it would orphan the conversation. To start fresh, create a new bot instead."
                .to_owned(),
        ));
    }
    Ok(true)
}

/// Build the SQL predicate (and its bound parameters, in order) that keeps
/// only sessions `scope` admits, judged on the sessions row aliased `alias`
/// (same rule as [`SenderScope::admits`]).
///
/// `None` matches every row. A blank scope `user_id` matches nothing, and a row
/// with no stored `user_id` never equals one. The predicate binds exactly three
/// parameters (`start`, `start + 1`, `start + 2`), numbered to follow the
/// caller's own bindings.
fn sender_scope_predicate(
    scope: Option<&SenderScope>,
    alias: &str,
    start: usize,
) -> (String, Vec<String>) {
    let Some(scope) = scope else {
        return ("1=1".to_owned(), Vec::new());
    };
    if scope.user_id.is_empty() {
        return ("1=0".to_owned(), Vec::new());
    }
    let dm_clause = if scope.include_dms {
        format!(" OR {alias}.chat_type = 'dm'")
    } else {
        String::new()
    };
    (
        format!(
            "({alias}.platform = ?{start} AND {alias}.user_id = ?{next} \
             AND ({alias}.chat_id = ?{after}{dm_clause}))",
            next = start + 1,
            after = start + 2,
        ),
        vec![
            scope.source.clone(),
            scope.user_id.clone(),
            scope.chat_id.clone(),
        ],
    )
}

/// Normalize one origin column value: trimmed, empty becomes SQL `NULL`.
fn normalized_origin_value(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
}

fn insert_session_row(
    connection: &Connection,
    meta: &SessionMetadata,
    ignore_conflict: bool,
) -> HermesResult<bool> {
    insert_session_row_with_lineage_kind(connection, meta, ignore_conflict, None)
}

/// Insert one `sessions` row in ONE atomic `INSERT`, optionally carrying the
/// durable lineage kind.
///
/// When `lineage_kind` is `Some`, the kind is written as part of the same
/// `INSERT` that creates the row, so the row can never commit in a state
/// without its durable kind (no two-step write window). `None` stores SQL
/// `NULL`, leaving legacy and unmarked rows on the platform-label fallback
/// verdict. Returns whether the insert changed a row.
fn insert_session_row_with_lineage_kind(
    connection: &Connection,
    meta: &SessionMetadata,
    ignore_conflict: bool,
    lineage_kind: Option<&str>,
) -> HermesResult<bool> {
    if let Some(turn_started_at) = meta.turn_started_at {
        validate_turn_started_at(turn_started_at)?;
    }
    let input_tokens = u64_to_i64(meta.usage.input_tokens)?;
    let output_tokens = u64_to_i64(meta.usage.output_tokens)?;
    let cache_read_tokens = u64_to_i64(meta.usage.cache_read_tokens)?;
    let cache_write_tokens = u64_to_i64(meta.usage.cache_write_tokens)?;
    let reasoning_tokens = u64_to_i64(meta.usage.reasoning_tokens)?;
    let message_count = usize_to_i64(meta.message_count)?;
    let parent_session_id = meta.parent_session_id.as_ref().map(SessionId::as_str);
    let created_at = encode_time(meta.created_at);
    let updated_at = encode_time(meta.updated_at);
    let conflict_action = if ignore_conflict {
        "ON CONFLICT(id) DO NOTHING"
    } else {
        ""
    };
    let sql = format!(
        "INSERT INTO sessions (
            id, title, platform, provider, model, cwd, parent_session_id,
            input_tokens, output_tokens, cache_read_tokens, cache_write_tokens,
            reasoning_tokens, message_count, created_at, updated_at, turn_started_at,
            lineage_kind
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17
        ) {conflict_action}"
    );
    let changed = connection
        .execute(
            &sql,
            params![
                meta.id.as_str(),
                meta.title,
                meta.platform,
                meta.provider,
                meta.model,
                meta.cwd,
                parent_session_id,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                cache_write_tokens,
                reasoning_tokens,
                message_count,
                created_at,
                updated_at,
                meta.turn_started_at,
                lineage_kind,
            ],
        )
        .storage()?;
    Ok(changed > 0)
}

fn table_exists(connection: &Connection, table: &str) -> HermesResult<bool> {
    connection
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
            params![table],
            |row| row.get(0),
        )
        .storage()
}

fn is_session_stopped_by_compression_on(
    connection: &Connection,
    id: &SessionId,
) -> HermesResult<bool> {
    if !table_exists(connection, "session_stops")? {
        return Ok(false);
    }
    let reason: Option<String> = connection
        .query_row(
            "SELECT reason FROM session_stops WHERE session_id = ?1",
            params![id.as_str()],
            |row| row.get(0),
        )
        .optional()
        .storage()?;
    Ok(reason.as_deref().map(str::trim) == Some("compression"))
}

/// SQL `IN` list of platform labels marking a child row as an explicit
/// fork/branch/reset/delegate/tool child instead of a compression continuation.
///
/// Upstream rejects those children in `_is_explicit_fork_child_row` through the
/// `model_config` markers `_branched_from`, `_delegate_from`, and `_reset_from`
/// plus `source = 'tool'`. The durable `lineage_kind` column takes precedence
/// over this list: it is the child-side mark written at creation time, while
/// this list is only the legacy fallback for rows whose `lineage_kind` is
/// still NULL. For those legacy rows the stored creation label is the mark:
/// `tool` mirrors the upstream `source = 'tool'` check, `subagent` and
/// `delegate` the `_delegate_from` marker, `branch`, `reset`, and `fork` the
/// `_branched_from`/`_reset_from` markers, and `kanban`/`oneshot` the other
/// ephemeral surfaces already gated by
/// [`StateStore::compression_continuation_tip`].
const EXPLICIT_FORK_CHILD_PLATFORM_SQL: &str =
    "'tool', 'subagent', 'delegate', 'branch', 'reset', 'fork', 'kanban', 'oneshot'";

/// Whether SQLite reports a database too old to carry the lineage read: a
/// missing `session_stops` table or a missing `sessions.lineage_kind` column.
/// Only these missing-schema prepare errors fail the continuation verdict
/// closed; every other storage error propagates.
fn is_missing_legacy_lineage_schema(error: &rusqlite::Error) -> bool {
    let message = error.to_string();
    message.contains("no such table: session_stops")
        || (message.contains("no such column") && message.contains("lineage_kind"))
}

/// Resolve one session's compression-continuation status from its stored
/// parent link, durable lineage kind, and the parent's stop reason.
///
/// Exactly one SQL statement reads the child row, its parent row, and the
/// parent's stop marker together, so no writer can commit between the three
/// reads and no separate table-existence probe can race against the verdict.
/// Fail closed at every hop: a missing child row, a missing or blank parent
/// link, a self-parent cycle, a durable lineage kind other than `compression`,
/// an unmarked child whose platform is an explicit
/// fork/branch/reset/delegate/tool label, a missing parent row, or any stop
/// reason other than `compression` answers `false`. A database too old to
/// carry `session_stops` or `lineage_kind` also answers `false` instead of
/// surfacing a prepare error. The stop reason is trimmed before comparison,
/// mirroring [`is_session_stopped_by_compression_on`].
fn is_compression_continuation_child_on(
    connection: &Connection,
    session_id: &SessionId,
) -> HermesResult<bool> {
    let query = format!(
        "SELECT parent.id IS NOT NULL, stop.reason
         FROM sessions AS child
         LEFT JOIN sessions AS parent
           ON parent.id = TRIM(child.parent_session_id, ' ' || char(9) || char(10) || char(13))
         LEFT JOIN session_stops AS stop
           ON stop.session_id = parent.id
         WHERE child.id = ?1
           AND TRIM(COALESCE(child.parent_session_id, ''), ' ' || char(9) || char(10) || char(13)) != ''
           AND TRIM(child.parent_session_id, ' ' || char(9) || char(10) || char(13)) != child.id
           AND (
             CASE
               WHEN TRIM(COALESCE(child.lineage_kind, ''), ' ' || char(9) || char(10) || char(13)) != ''
                 THEN LOWER(TRIM(child.lineage_kind, ' ' || char(9) || char(10) || char(13))) = 'compression'
               ELSE LOWER(TRIM(COALESCE(child.platform, ''), ' ' || char(9) || char(10) || char(13)))
                 NOT IN ({EXPLICIT_FORK_CHILD_PLATFORM_SQL})
             END
           )"
    );
    let continuation: Option<(bool, Option<String>)> = match connection
        .query_row(&query, params![session_id.as_str()], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .optional()
    {
        Ok(continuation) => continuation,
        Err(error) if is_missing_legacy_lineage_schema(&error) => return Ok(false),
        Err(error) => return Err(HermesError::Storage(error.to_string())),
    };
    Ok(continuation.is_some_and(|(parent_exists, reason)| {
        parent_exists && reason.as_deref().map(str::trim) == Some("compression")
    }))
}

/// Read one session row and its compression-continuation verdict inside one
/// deferred read transaction on *connection*, so both halves describe the
/// same commit. A missing session row answers `None` without a verdict read.
fn session_with_continuation_on(
    connection: &mut Connection,
    id: &SessionId,
) -> HermesResult<Option<(SessionMetadata, bool)>> {
    let transaction = connection
        .transaction_with_behavior(TransactionBehavior::Deferred)
        .storage()?;
    let session = get_session_on(&transaction, id)?;
    let Some(session) = session else {
        transaction.commit().storage()?;
        return Ok(None);
    };
    let continued = is_compression_continuation_child_on(&transaction, id)?;
    transaction.commit().storage()?;
    Ok(Some((session, continued)))
}

fn ensure_not_compression_closed(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
) -> HermesResult<()> {
    if is_session_stopped_by_compression_on(transaction, session_id)? {
        return Err(HermesError::Conflict(format!(
            "session {session_id} is closed by compression"
        )));
    }
    Ok(())
}

fn insert_message_in_tx(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    msg: &Message,
) -> HermesResult<i64> {
    validate_message_for_storage(msg)?;
    let exists: bool = transaction
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sessions WHERE id = ?1)",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .storage()?;
    if !exists {
        return Err(HermesError::NotFound(format!("session {session_id}")));
    }
    ensure_not_compression_closed(transaction, session_id)?;
    let next_seq: i64 = transaction
        .query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE session_id = ?1",
            params![session_id.as_str()],
            |row| row.get(0),
        )
        .storage()?;
    insert_message_at_seq(transaction, session_id, msg, next_seq)?;
    let row_id = transaction.last_insert_rowid();
    let updated_at = encode_time(OffsetDateTime::now_utc());
    transaction
        .execute(
            "UPDATE sessions SET message_count = message_count + 1, updated_at = ?2 \
             WHERE id = ?1",
            params![session_id.as_str(), updated_at],
        )
        .storage()?;
    Ok(row_id)
}

/// Insert one message row at an exact transcript position. The caller owns the
/// seq assignment and the `message_count` bookkeeping.
fn insert_message_at_seq(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    msg: &Message,
    seq: i64,
) -> HermesResult<()> {
    let tool_calls_json = if msg.tool_calls.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&msg.tool_calls)?)
    };
    let created_at = encode_time(msg.created_at);
    let display_metadata = serialize_display_metadata(msg.display_metadata.as_ref())?;
    transaction
        .execute(
            "INSERT INTO messages (
                session_id, seq, role, content, reasoning, tool_calls_json,
                tool_call_id, tool_name, created_at, message_uid, display_kind,
                display_metadata
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
            params![
                session_id.as_str(),
                seq,
                role_to_str(msg.role),
                msg.content,
                msg.reasoning,
                tool_calls_json,
                msg.tool_call_id,
                msg.name,
                created_at,
                msg.uid,
                msg.display_kind,
                display_metadata,
            ],
        )
        .storage()?;
    Ok(())
}

/// The live rows one in-place compaction pass claims as its coverage.
///
/// The watermark form bounds coverage by a row id; the named form carries the
/// row identities a pass actually read, so a row that landed between the
/// history load and the early save of the input stays outside the archive.
enum InPlaceCoverage {
    /// Every live row with id at or below the bound; every later row is a
    /// concurrent append the pass never read and must keep.
    Through(i64),
    /// Exactly the named rows. Rows the pass never read survive as concurrent
    /// tail wherever they sit, and named rows that are not live are not
    /// covered.
    Rows(BTreeSet<i64>),
}

/// One live transcript row as an in-place compaction sees it.
#[derive(Debug, Clone)]
struct CompactionRow {
    /// SQLite row id; the watermark is compared against it.
    id: i64,
    /// Stored role discriminator.
    role: String,
    /// Stored text payload.
    content: String,
    /// Durable per-occurrence identity, when the row carries one.
    message_uid: Option<String>,
}

impl CompactionRow {
    fn from_row(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            id: row.get(0)?,
            role: row.get(1)?,
            content: row.get(2)?,
            message_uid: row.get(3)?,
        })
    }

    /// Whether the row carries a durable identity; an empty uid is none.
    fn has_durable_uid(&self) -> bool {
        self.message_uid
            .as_deref()
            .is_some_and(|uid| !uid.is_empty())
    }
}

/// Verify `lock_holder` still owns a live compression lease on this session,
/// refusing the in-place commit otherwise: an expired lease is lost, never
/// renewed, and a row a successor reclaimed by TTL names a different holder.
fn verify_compression_lease(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    lock_holder: &str,
) -> HermesResult<()> {
    let now_ms = wall_unix_millis(OffsetDateTime::now_utc())?;
    let lease: Option<(String, i64)> = transaction
        .query_row(
            "SELECT holder, expires_at FROM session_compression_locks WHERE session_id = ?1",
            params![session_id.as_str()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .storage()?;
    if !lease.is_some_and(|(holder, expires_at)| holder == lock_holder && expires_at > now_ms) {
        return Err(HermesError::Validation(format!(
            "in-place compaction requires a live compression lease for session {session_id}"
        )));
    }
    Ok(())
}

/// Load the session's live rows in transcript order as an in-place compaction
/// sees them.
fn load_compaction_rows(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
) -> HermesResult<Vec<CompactionRow>> {
    let mut statement = transaction
        .prepare(
            "SELECT id, role, content, message_uid FROM messages \
             WHERE session_id = ?1 ORDER BY seq, id",
        )
        .storage()?;
    let rows = statement
        .query_map(params![session_id.as_str()], CompactionRow::from_row)
        .storage()?
        .collect::<rusqlite::Result<Vec<_>>>()
        .storage()?;
    Ok(rows)
}

/// Resolve which covered row each retained message claims.
///
/// Durable identities are reserved first: a retained message carrying a
/// `message_uid` claims the covered row that still carries the same identity.
/// Only then may a message without one - an unpersisted turn prompt - claim an
/// uncovered row that replays its stored role and content. Reserved identities
/// therefore never lose their row to an anonymous lookalike.
///
/// Anonymous messages are paired with the first free matching occurrence in
/// covered order, one for one. Two equal prompts written in the same second are
/// still two messages, so equal counts pair positionally instead of claiming
/// nothing; unequal counts stay ambiguous and claim nothing. A uid-bearing row
/// is only ever claimed by its own identity, and rows appended after the
/// watermark are never candidates: they are concurrent appends outside the
/// compressor's coverage, and equal text is not the same occurrence.
fn resolve_retained_claims(covered: &[CompactionRow], retained: &[Message]) -> Vec<Option<i64>> {
    let mut claims = vec![None; retained.len()];
    let mut claimed: BTreeSet<i64> = BTreeSet::new();
    for (index, message) in retained.iter().enumerate() {
        let Some(uid) = message.uid.as_deref().filter(|uid| !uid.is_empty()) else {
            continue;
        };
        let row = covered
            .iter()
            .find(|row| row.message_uid.as_deref() == Some(uid) && !claimed.contains(&row.id));
        let Some(row) = row else {
            continue;
        };
        claims[index] = Some(row.id);
        claimed.insert(row.id);
    }

    let mut anonymous: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (index, message) in retained.iter().enumerate() {
        if claims[index].is_some() || message.uid.as_deref().is_some_and(|uid| !uid.is_empty()) {
            continue;
        }
        anonymous
            .entry((
                role_to_str(message.role).to_owned(),
                message.content.clone(),
            ))
            .or_default()
            .push(index);
    }
    for ((role, content), indices) in anonymous {
        let candidates: Vec<i64> = covered
            .iter()
            .filter(|row| {
                !row.has_durable_uid()
                    && !claimed.contains(&row.id)
                    && row.role == role
                    && row.content == content
            })
            .map(|row| row.id)
            .collect();
        if candidates.len() != indices.len() {
            continue;
        }
        for (index, row_id) in indices.into_iter().zip(candidates) {
            claims[index] = Some(row_id);
            claimed.insert(row_id);
        }
    }
    claims
}

/// Advance the compaction's transcript position, refusing to wrap.
fn bump_compaction_seq(next_seq: &mut i64) -> HermesResult<i64> {
    let value = next_seq
        .checked_add(1)
        .ok_or_else(|| HermesError::Validation("message sequence overflow".to_owned()))?;
    *next_seq = value;
    Ok(value)
}

/// Record the durable identities a compaction summary carrier absorbed.
///
/// Every covered row the compaction archived out of the live transcript had
/// its `message_uid` absorbed by each summary carrier's durable identity, so
/// a display read attaches the absorbed uids to the carrier and an absorbed
/// copy can revive under it. Rows a retained message claimed keep their own
/// identity live in the transcript, so they are not absorbed. The ledger is
/// pruned to the newest [`MAX_ABSORBED_IDENTITIES_PER_SESSION`] rows.
fn record_absorbed_identities(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    summary: &[Message],
    covered: &[CompactionRow],
    claimed: &[i64],
) -> HermesResult<()> {
    let carriers: Vec<&str> = summary
        .iter()
        .filter_map(|message| message.uid.as_deref().filter(|uid| !uid.is_empty()))
        .collect();
    if carriers.is_empty() {
        return Ok(());
    }
    let absorbed_at = wall_unix_millis(OffsetDateTime::now_utc())?;
    let archived_uids: Vec<&str> = covered
        .iter()
        .filter(|row| !claimed.contains(&row.id))
        .filter_map(|row| row.message_uid.as_deref().filter(|uid| !uid.is_empty()))
        .collect();
    if archived_uids.is_empty() {
        return Ok(());
    }
    for carrier in &carriers {
        for absorbed in &archived_uids {
            transaction
                .execute(
                    "INSERT OR IGNORE INTO message_absorbed_identities \
                        (session_id, carrier_uid, absorbed_uid, absorbed_at) \
                     VALUES (?1, ?2, ?3, ?4)",
                    params![session_id.as_str(), carrier, absorbed, absorbed_at],
                )
                .storage()?;
        }
    }
    let retained = i64::try_from(MAX_ABSORBED_IDENTITIES_PER_SESSION).unwrap_or(i64::MAX);
    transaction
        .execute(
            "DELETE FROM message_absorbed_identities WHERE session_id = ?1 AND absorbed_at < (\
                SELECT absorbed_at FROM message_absorbed_identities WHERE session_id = ?1 \
                ORDER BY absorbed_at DESC LIMIT 1 OFFSET ?2)",
            params![session_id.as_str(), retained.saturating_sub(1)],
        )
        .storage()?;
    Ok(())
}

/// Write the compacted transcript: summary and retained messages first - a
/// claimed row rewritten in place, an unclaimed message inserted fresh - then
/// the concurrent tail repositioned after them. Returns how many rows were
/// inserted.
fn write_compacted_transcript(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    summary: &[Message],
    retained: &[Message],
    claims: &[Option<i64>],
    tail: &[i64],
) -> HermesResult<usize> {
    let mut next_seq = 0_i64;
    let mut inserted = 0_usize;
    for message in summary {
        let seq = bump_compaction_seq(&mut next_seq)?;
        insert_message_at_seq(transaction, session_id, message, seq)?;
        inserted += 1;
    }
    for (index, message) in retained.iter().enumerate() {
        let seq = bump_compaction_seq(&mut next_seq)?;
        if let Some(row_id) = claims[index] {
            // A claimed row stands for its carried copy, repositioned to the
            // retained order. An unchanged copy is rewritten in place; when
            // compaction rewrites its body, the original is kept in the
            // recall archive under its original id first.
            rewrite_claimed_message_row(transaction, session_id, row_id, message, seq)?;
        } else {
            insert_message_at_seq(transaction, session_id, message, seq)?;
            inserted += 1;
        }
    }
    for row_id in tail {
        let seq = bump_compaction_seq(&mut next_seq)?;
        transaction
            .execute(
                "UPDATE messages SET seq = ?2 WHERE id = ?1",
                params![row_id, seq],
            )
            .storage()?;
    }
    Ok(inserted)
}

/// Archive every live row of one session before a transcript replacement
/// deletes them, preserving original row ids and full payloads for recall.
fn archive_session_live_rows(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
) -> HermesResult<()> {
    let row_ids: Vec<i64> = {
        let mut statement = transaction
            .prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY id ASC")
            .storage()?;
        let mapped = statement
            .query_map(params![session_id.as_str()], |row| row.get(0))
            .storage()?;
        let mut ids = Vec::new();
        for row_id in mapped {
            ids.push(row_id.storage()?);
        }
        ids
    };
    for row_id in row_ids {
        archive_live_message_row(transaction, row_id)?;
    }
    Ok(())
}

/// Archive one live message row before an in-place compaction retires or
/// rewrites it, preserving its original row id and full payload for recall.
fn archive_live_message_row(transaction: &Transaction<'_>, row_id: i64) -> HermesResult<()> {
    // The copy never passes through the Rust write gate, so the source row's
    // raw display metadata is measured in SQL under the same row predicate
    // and refused before the INSERT lands when it grew past the reader's byte
    // bound, instead of archiving a blob the read side would reject. The
    // cast to BLOB makes LENGTH report exact UTF-8 byte length on every
    // supported SQLite version.
    let source_metadata_len: i64 = transaction
        .query_row(
            "SELECT COALESCE(MAX(LENGTH(CAST(display_metadata AS BLOB))), 0) \
             FROM messages WHERE id = ?1",
            params![row_id],
            |row| row.get(0),
        )
        .storage()?;
    if usize::try_from(source_metadata_len).unwrap_or(usize::MAX) > MAX_DISPLAY_METADATA_BYTES {
        return Err(HermesError::Storage(
            StorageErr::Oversized {
                limit: MAX_DISPLAY_METADATA_BYTES,
            }
            .to_string(),
        ));
    }
    transaction
        .execute(
            "INSERT INTO messages_archive (
                original_id, session_id, seq, role, content, reasoning,
                tool_calls_json, tool_call_id, tool_name, created_at, message_uid,
                display_kind, display_metadata, archived_at
             )
             SELECT id, session_id, seq, role, content, reasoning,
                    tool_calls_json, tool_call_id, tool_name, created_at, message_uid,
                    display_kind, display_metadata, ?2
             FROM messages WHERE id = ?1",
            params![row_id, encode_time(OffsetDateTime::now_utc())],
        )
        .storage()?;
    Ok(())
}

/// Make a claimed row stand for a retained compression carry.
///
/// An unchanged carry keeps the same row id. When compaction rewrites the
/// message body (a demoted tool result, a rewritten assistant turn), the
/// original is archived under its original id and a fresh live row carries
/// the rewrite, so recall can still reach the original full text.
fn rewrite_claimed_message_row(
    transaction: &Transaction<'_>,
    session_id: &SessionId,
    row_id: i64,
    message: &Message,
    seq: i64,
) -> HermesResult<()> {
    type StoredClaim = (
        String,
        String,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    );
    let stored: Option<StoredClaim> = transaction
        .query_row(
            "SELECT role, content, reasoning, tool_calls_json, tool_call_id, \
                    tool_name, message_uid, display_kind FROM messages WHERE id = ?1",
            params![row_id],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                    row.get(5)?,
                    row.get(6)?,
                    row.get(7)?,
                ))
            },
        )
        .optional()
        .storage()?;
    let Some((
        role,
        content,
        reasoning,
        tool_calls_json,
        tool_call_id,
        tool_name,
        stored_uid,
        display_kind,
    )) = stored
    else {
        insert_message_at_seq(transaction, session_id, message, seq)?;
        return Ok(());
    };
    let next_tool_calls_json = if message.tool_calls.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&message.tool_calls)?)
    };
    let unchanged = role == role_to_str(message.role)
        && content == message.content
        && reasoning == message.reasoning
        && tool_calls_json == next_tool_calls_json
        && tool_call_id == message.tool_call_id
        && tool_name == message.name
        && display_kind == message.display_kind;
    if unchanged {
        return rewrite_message_row(transaction, row_id, message, seq);
    }
    archive_live_message_row(transaction, row_id)?;
    transaction
        .execute("DELETE FROM messages WHERE id = ?1", params![row_id])
        .storage()?;
    let mut replacement = message.clone();
    if replacement.uid.as_deref().is_none_or(str::is_empty) {
        replacement.uid = stored_uid.filter(|uid| !uid.is_empty());
    }
    insert_message_at_seq(transaction, session_id, &replacement, seq)?;
    Ok(())
}

/// Rewrite one message row in place so a retained compression carry stands in
/// for the occurrence it claimed, keeping the row id and durable `message_uid`
/// while the compressor's rewrite of the copy becomes the stored body. A
/// stored non-empty uid always survives the rewrite; the carry's uid only
/// fills a row that had none.
fn rewrite_message_row(
    transaction: &Transaction<'_>,
    row_id: i64,
    msg: &Message,
    seq: i64,
) -> HermesResult<()> {
    let tool_calls_json = if msg.tool_calls.is_empty() {
        None
    } else {
        Some(serde_json::to_string(&msg.tool_calls)?)
    };
    let created_at = encode_time(msg.created_at);
    let display_metadata = serialize_display_metadata(msg.display_metadata.as_ref())?;
    transaction
        .execute(
            "UPDATE messages SET seq = ?2, role = ?3, content = ?4, reasoning = ?5, \
             tool_calls_json = ?6, tool_call_id = ?7, tool_name = ?8, created_at = ?9, \
             message_uid = COALESCE(NULLIF(message_uid, ''), ?10), display_kind = ?11, \
             display_metadata = ?12 \
             WHERE id = ?1",
            params![
                row_id,
                seq,
                role_to_str(msg.role),
                msg.content,
                msg.reasoning,
                tool_calls_json,
                msg.tool_call_id,
                msg.name,
                created_at,
                msg.uid,
                msg.display_kind,
                display_metadata,
            ],
        )
        .storage()?;
    Ok(())
}

fn execute_upsert_cron_job(connection: &Connection, job: &CronJobRecord) -> HermesResult<()> {
    let next_run_at = job.next_run_at.map(encode_time);
    let last_run_at = job.last_run_at.map(encode_time);
    let created_at = encode_time(job.created_at);
    let enabled = i64::from(job.enabled);
    connection
        .execute(
            "INSERT INTO cron_jobs (
                id, name, schedule, prompt, platform, target, enabled,
                next_run_at, last_run_at, last_status, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                schedule = excluded.schedule,
                prompt = excluded.prompt,
                platform = excluded.platform,
                target = excluded.target,
                enabled = excluded.enabled,
                next_run_at = excluded.next_run_at,
                last_run_at = excluded.last_run_at,
                last_status = excluded.last_status,
                schedule_generation = cron_jobs.schedule_generation + 1",
            params![
                job.id,
                job.name,
                job.schedule,
                job.prompt,
                job.platform,
                job.target,
                enabled,
                next_run_at,
                last_run_at,
                job.last_status,
                created_at,
            ],
        )
        .storage()?;
    Ok(())
}

fn prune_cron_runs_for_job(
    transaction: &Transaction<'_>,
    job_id: &str,
    keep: usize,
) -> HermesResult<()> {
    let keep = usize_to_i64(keep)?;
    transaction
        .execute(
            "DELETE FROM cron_runs
             WHERE job_id = ?1
               AND id NOT IN (
                   SELECT id FROM cron_runs
                   WHERE job_id = ?1
                   ORDER BY started_at DESC, id DESC
                   LIMIT ?2
               )",
            params![job_id, keep],
        )
        .storage()?;
    Ok(())
}

fn truncate_snippet_in_place(snippet: &mut String, max_chars: usize) {
    if let Some((byte_idx, _)) = snippet.char_indices().nth(max_chars) {
        snippet.truncate(byte_idx);
        snippet.push_str("...");
    }
}

struct StagingDirGuard<'a>(&'a Path);

impl Drop for StagingDirGuard<'_> {
    fn drop(&mut self) {
        match fs::remove_dir_all(self.0) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                warn!(
                    path = %self.0.display(),
                    error = %error,
                    "failed to remove temporary backup staging directory"
                );
            }
        }
    }
}

fn reject_symlink_backup_dest(dest: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(dest) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink backup destination: {}",
            dest.display()
        ))),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(format!(
            "backup destination is a directory: {}",
            dest.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

/// Return the live `main` database file path, or `None` for in-memory stores.
fn live_database_path(connection: &Connection) -> HermesResult<Option<PathBuf>> {
    let (name, file): (String, Option<String>) = connection
        .query_row("PRAGMA database_list", [], |row| {
            Ok((row.get(1)?, row.get(2)?))
        })
        .storage()?;
    if name != "main" {
        return Err(HermesError::Storage(format!(
            "expected primary database `main`, found `{name}`"
        )));
    }
    Ok(file
        .filter(|file| !file.trim().is_empty())
        .map(PathBuf::from))
}

/// Resolve `path` to a comparable canonical form even when it does not exist
/// yet, by canonicalizing its parent directory and re-attaching the file name.
fn resolved_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = fs::canonicalize(path) {
        return Some(canonical);
    }
    let file_name = path.file_name()?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let canonical_parent = fs::canonicalize(parent).ok()?;
    Some(canonical_parent.join(file_name))
}

/// Reject backup destinations that would clobber the live database file or one
/// of its SQLite sidecars, comparing both resolved paths and Unix inode
/// identity so exact, redundant-relative, and hard-linked aliases all fail.
fn reject_live_database_backup_dest(dest: &Path, live_path: &Path) -> HermesResult<()> {
    let mut guarded_paths = vec![live_path.to_path_buf()];
    for suffix in SQLITE_SIDECARS {
        guarded_paths.push(sidecar_path(live_path, suffix));
    }
    if let Some(dest_resolved) = resolved_target_path(dest)
        && guarded_paths
            .iter()
            .filter_map(|guarded| resolved_target_path(guarded))
            .any(|guarded| guarded == dest_resolved)
    {
        return Err(HermesError::Validation(format!(
            "backup destination resolves to the live state database: {}",
            dest.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if let Ok(dest_metadata) = fs::metadata(dest) {
            let shared_identity = guarded_paths.iter().any(|guarded| {
                fs::metadata(guarded).is_ok_and(|metadata| {
                    metadata.is_file()
                        && metadata.dev() == dest_metadata.dev()
                        && metadata.ino() == dest_metadata.ino()
                })
            });
            if shared_identity {
                return Err(HermesError::Validation(format!(
                    "backup destination aliases the live state database: {}",
                    dest.display()
                )));
            }
        }
    }
    Ok(())
}

/// Return `true` only for [`HermesError::Storage`] messages that identify SQLite
/// database corruption.
///
/// Matching is ASCII case-insensitive and recognizes SQLite's malformed-image and
/// not-a-database text, its `SQLITE_CORRUPT` and `SQLITE_NOTADB` code names, and
/// the phrase `database corrupt`. Permission, symlink, and generic I/O errors do
/// not match.
fn is_sqlite_corruption_error(err: &HermesError) -> bool {
    const CORRUPTION_MARKERS: [&str; 5] = [
        "database disk image is malformed",
        "file is not a database",
        "sqlite_corrupt",
        "sqlite_notadb",
        "database corrupt",
    ];
    let HermesError::Storage(message) = err else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    CORRUPTION_MARKERS
        .iter()
        .any(|marker| message.contains(*marker))
}

/// Open the connection at `path` and initialize its schema, retrying bounded
/// transient SQLite open/migration races that concurrent opens of the same
/// on-disk database raise while FTS5 virtual tables and triggers are created.
///
/// Port of upstream's lock-patience loop: a schema race is contention on a
/// healthy store, not damage, so each attempt re-runs the idempotent schema
/// initialization on a fresh connection (the connection-local busy timeout is
/// installed before the journal-mode change and waits out simple lock
/// contention inside one attempt) until the sibling opener's DDL commits and
/// this one initializes cleanly. `SQLITE_BUSY`, `SQLITE_LOCKED`, and schema
/// races retry with a bounded, jittered backoff; non-transient errors are
/// returned unchanged after the first attempt.
fn open_connection_with_schema_race_retry(path: &Path) -> HermesResult<Connection> {
    let mut attempt = 0_u64;
    loop {
        let outcome = match Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        ) {
            Ok(mut connection) => schema::initialize(&mut connection).map(|()| connection),
            Err(error) => Err(HermesError::Storage(error.to_string())),
        };
        match outcome {
            Ok(connection) => return Ok(connection),
            Err(error) => {
                if !is_transient_schema_race(&error) {
                    return Err(error);
                }
                attempt += 1;
                if attempt > OPEN_RACE_RETRY_ATTEMPTS {
                    return Err(error);
                }
                let backoff = open_race_backoff(attempt);
                debug!(
                    attempt,
                    backoff = ?backoff,
                    error = %error,
                    "state database open hit a transient schema race; retrying"
                );
                thread::sleep(backoff);
            }
        }
    }
}

/// Bounded jittered backoff for one open-race retry.
fn open_race_backoff(attempt: u64) -> std::time::Duration {
    let base_ms = OPEN_RACE_BACKOFF_MS.saturating_mul(attempt);
    let jitter_bound_ms = (base_ms / 2).max(1);
    let jitter_ms = u64::from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.subsec_nanos()),
    ) % jitter_bound_ms;
    std::time::Duration::from_millis(base_ms.saturating_add(jitter_ms))
}

/// Whether an open/migration error is a bounded transient SQLite race that a
/// retry must wait out rather than report: lock contention
/// (`SQLITE_BUSY`/`SQLITE_LOCKED`), a schema change a sibling opener committed
/// mid-statement (`SQLITE_SCHEMA`, surfaced by FTS5's constructor as
/// `vtable constructor failed: messages_fts`), or a lost `CREATE` race
/// (`table ... already exists`).
///
/// Port of upstream's `is_sqlite_lock_error` for the boundary where the
/// SQLite result code is already folded into a [`HermesError::Storage`]
/// message: the phrases below are the texts SQLite emits for those codes, so
/// a healthy store's real errors (I/O, ownership, corruption) never match.
fn is_transient_schema_race(error: &HermesError) -> bool {
    const RACE_MARKERS: [&str; 6] = [
        "database is locked",          // SQLITE_BUSY
        "database is busy",            // SQLITE_BUSY variant
        "database table is locked",    // SQLITE_LOCKED
        "database schema has changed", // SQLITE_SCHEMA
        "vtable constructor failed",   // FTS5 xConnect schema race
        "already exists",              // lost CREATE race
    ];
    let HermesError::Storage(message) = error else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    RACE_MARKERS.iter().any(|marker| message.contains(*marker))
}

/// Build the FTS5 search query for [`StateStore::search_sessions_inner`].
///
/// The `snippet()` projection is truncated inside SQL with
/// `substr(..., 1, ?4)`, where `?4` is bound to one past
/// [`MAX_LIKE_SNIPPET_CHARS`]. FTS5 never truncates individual tokens, so a
/// match sitting next to a stored multi-megabyte token would otherwise be
/// materialized whole into a Rust `String` for every hit; the SQL bound caps
/// the row value at SQLite's boundary and the Rust-side
/// [`truncate_snippet_in_place`] only appends the trailing ellipsis.
fn fts_search_sql(scope_sql: &str) -> String {
    format!(
        "SELECT m.id, m.session_id, s.title, m.role, m.created_at,
                substr(snippet(messages_fts, 1, '', '', '...', 16), 1, ?4),
                bm25(messages_fts)
         FROM messages_fts
         JOIN messages m ON m.id = messages_fts.rowid
         JOIN sessions s ON s.id = m.session_id
         WHERE messages_fts MATCH ?1
           AND ((?2 IS NULL AND s.parent_session_id IS NULL)
                OR (?2 IS NOT NULL AND m.session_id = ?2))
           AND {scope_sql}
         ORDER BY bm25(messages_fts), m.id
         LIMIT ?3"
    )
}

/// Run one FTS search pass against `messages_fts`, returning the raw
/// `rusqlite` error so FTS-scoped corruption stays classifiable by SQLite
/// result code before it is converted into a [`HermesError`].
///
/// `snippet_probe_chars` bounds the snippet projection inside SQL (see
/// [`fts_search_sql`]).
fn fts_search_rows(
    connection: &Connection,
    sql: &str,
    fts_query: &str,
    scoped_id: Option<&str>,
    limit: i64,
    snippet_probe_chars: i64,
    scope_params: &[String],
) -> rusqlite::Result<Vec<SearchHit>> {
    let mut statement = connection.prepare(sql)?;
    let mut bound: Vec<&dyn rusqlite::ToSql> =
        vec![&fts_query, &scoped_id, &limit, &snippet_probe_chars];
    bound.extend(scope_params.iter().map(|p| p as &dyn rusqlite::ToSql));
    let rows = statement.query_map(bound.as_slice(), search_hit_from_row)?;
    rows.collect()
}

/// Whether SQLite attributed an error to the FTS index layer itself.
///
/// Port of upstream's `is_fts_scoped_corruption_error`: a known result code
/// outranks prose, and only `SQLITE_CORRUPT_VTAB` is scoped to the virtual
/// table by SQLite; bare `SQLITE_CORRUPT`/`SQLITE_NOTADB` carry no object
/// scope, and errors without a SQLite result code are never index
/// corruption, so both fail closed - the stored messages may be the damaged
/// part and must not be rebuilt past.
fn is_fts_scoped_corruption_error(error: &rusqlite::Error) -> bool {
    error.sqlite_extended_error_code() == Some(rusqlite::ffi::SQLITE_CORRUPT_VTAB)
}

/// Whether SQLite refused a read-only connection only because it could not
/// attach or initialize the WAL index (`-shm`) without write access.
///
/// These are the extended `SQLITE_READONLY_*` codes SQLite raises when a
/// read-only handle cannot open, lock, or recover the shared-memory index;
/// every other failure is a real error, never a reason to fall back.
fn is_read_only_wal_index_error(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_extended_error_code(),
        Some(
            rusqlite::ffi::SQLITE_READONLY_CANTINIT
                | rusqlite::ffi::SQLITE_READONLY_CANTLOCK
                | rusqlite::ffi::SQLITE_READONLY_RECOVERY
        )
    )
}

/// Whether a raw SQLite error is transient lock contention.
///
/// Checks the primary result code and, as a fallback, the extended result
/// code's low byte, so both `SQLITE_BUSY*` and `SQLITE_LOCKED*` variants are
/// recognized before the error is folded into a [`HermesError`].
fn sqlite_error_is_busy_or_locked(error: &rusqlite::Error) -> bool {
    matches!(
        error.sqlite_error_code(),
        Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
    ) || error.sqlite_extended_error_code().is_some_and(|code| {
        matches!(
            code & 0xff,
            rusqlite::ffi::SQLITE_BUSY | rusqlite::ffi::SQLITE_LOCKED
        )
    })
}

/// Whether a storage error was caused by transient lock contention.
///
/// [`HermesError::Storage`] carries only SQLite's rendered message, not its
/// result code, so this boundary recognizes the texts emitted for
/// `SQLITE_BUSY` and `SQLITE_LOCKED` (including their extended variants).
/// Used by tests to assert that a propagated lock error still reads as one;
/// production paths decide on raw result codes through [`FtsRepairError`].
#[cfg(test)]
fn is_sqlite_busy_or_locked_error(error: &HermesError) -> bool {
    const LOCK_MARKERS: [&str; 6] = [
        "database is locked",
        "database table is locked",
        "database schema is locked",
        "database is busy",
        "sqlite_busy",
        "sqlite_locked",
    ];
    let HermesError::Storage(message) = error else {
        return false;
    };
    let message = message.to_ascii_lowercase();
    LOCK_MARKERS.iter().any(|marker| message.contains(*marker))
}

/// Outcome of a full FTS index rebuild, kept typed so transient lock
/// contention stays distinguishable from every other failure.
///
/// [`HermesError::Storage`] keeps only SQLite's rendered message, so once an
/// error is folded into it a `COMMIT` that failed with `SQLITE_BUSY` under a
/// message without lock wording can no longer be told apart from permanent
/// damage. The rebuild therefore classifies its raw `rusqlite` errors first.
enum FtsRepairError {
    /// The rebuild failed on transient lock contention (`SQLITE_BUSY` or
    /// `SQLITE_LOCKED`, including their extended result codes).
    Busy(HermesError),
    /// The rebuild failed for any other reason.
    Other(HermesError),
}

impl FtsRepairError {
    /// Classify a raw `rusqlite` error by SQLite result code before it is
    /// folded into a [`HermesError`].
    #[allow(clippy::needless_pass_by_value)]
    fn from_rusqlite(error: rusqlite::Error) -> Self {
        let busy = sqlite_error_is_busy_or_locked(&error);
        let error = HermesError::Storage(error.to_string());
        if busy {
            Self::Busy(error)
        } else {
            Self::Other(error)
        }
    }

    /// Fold the classified failure back into the caller's error taxonomy.
    fn into_hermes_error(self) -> HermesError {
        match self {
            Self::Busy(error) | Self::Other(error) => error,
        }
    }
}

/// Begin an `IMMEDIATE` transaction on `connection` and run the full FTS
/// rebuild inside it, keeping transient lock contention distinguishable.
///
/// The transaction begin, every rebuild statement, and the commit all report
/// their raw SQLite result codes, so a busy or locked failure is classified
/// before its code is lost to a rendered message.
fn repair_fts_index_conn_raw(connection: &mut Connection) -> Result<(), FtsRepairError> {
    let transaction = connection
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(FtsRepairError::from_rusqlite)?;
    repair_fts_index_in_tx_raw(&transaction)?;
    transaction.commit().map_err(FtsRepairError::from_rusqlite)
}

/// Begin an `IMMEDIATE` transaction on `connection` and run the full FTS
/// rebuild inside it.
fn repair_fts_index_conn(connection: &mut Connection) -> HermesResult<()> {
    repair_fts_index_conn_raw(connection).map_err(FtsRepairError::into_hermes_error)
}

/// Whether `messages_fts` and its three sync triggers are present as this
/// store's own objects.
///
/// Used only to decide whether FTS5's `integrity-check` command can be run
/// before a rebuild. A missing or foreign object reports `false` so the full
/// repair admission either rebuilds the index or refuses the squatting
/// object.
fn fts_index_objects_are_intact(transaction: &Transaction<'_>) -> HermesResult<bool> {
    let virtual_table_sql: Option<String> = transaction
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
            [],
            |row| row.get(0),
        )
        .optional()
        .storage()?;
    if !virtual_table_sql
        .as_deref()
        .is_some_and(is_own_fts5_virtual_table)
    {
        return Ok(false);
    }
    for trigger in schema::FTS_TRIGGER_NAMES {
        let Some((object_type, tbl_name, Some(sql))) = sqlite_master_row(transaction, trigger)?
        else {
            return Ok(false);
        };
        if object_type != "trigger" || tbl_name != "messages" || !is_own_fts_trigger(trigger, &sql)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Rebuild `messages_fts` inside `transaction`, strictly from `messages`.
///
/// Non-distinguishing form for callers that only need the rebuild to succeed
/// or fail.
fn repair_fts_index_in_tx(transaction: &Transaction<'_>) -> HermesResult<()> {
    repair_fts_index_in_tx_raw(transaction).map_err(FtsRepairError::into_hermes_error)
}

/// Rebuild `messages_fts` inside `transaction`, strictly from `messages`,
/// keeping transient lock contention distinguishable.
///
/// The exact-object admission first refuses any `messages_fts` that is not
/// this schema's own FTS5 virtual table, so a colliding foreign table is
/// never deleted. All five shadow tables are then validated before a single
/// drop is queued, in both virtual-table states: while `messages_fts` exists,
/// its `DROP TABLE` removes the five shadow tables with it, so a foreign
/// table squatting on a shadow name would be destroyed by that very drop;
/// and once the virtual table is gone, the same names can only linger as
/// exact-name orphans. The three sync triggers are only dropped when each
/// exact-name trigger is this store's own `messages` trigger - any foreign
/// object squatting on one of those names refuses the whole repair
/// untouched. Every statement runs in the caller's transaction, so a failure
/// rolls back and leaves the store exactly as it was; every raw SQLite
/// result code is classified before it becomes a message.
fn repair_fts_index_in_tx_raw(transaction: &Transaction<'_>) -> Result<(), FtsRepairError> {
    let virtual_table_sql: Option<String> = transaction
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(FtsRepairError::from_rusqlite)?;
    if virtual_table_sql
        .as_deref()
        .is_some_and(|sql| !is_own_fts5_virtual_table(sql))
    {
        return Err(FtsRepairError::Other(HermesError::Storage(
            "refusing to rebuild the search index: messages_fts is not this store's FTS5 \
             virtual table"
                .to_owned(),
        )));
    }
    // Shadow-table admission runs in both virtual-table states, always
    // before any drop is queued: `DROP TABLE messages_fts` removes its five
    // shadow tables with it, so a foreign regular table squatting on a shadow
    // name while the virtual table still exists must be refused before that
    // drop is ever queued; once the virtual table is gone, the same names
    // can only linger as exact-name orphans. Anything squatting on one of
    // those five names - a foreign table, a view, or a different FTS5
    // shadow shape - refuses the repair before a single drop is queued.
    for shadow in schema::FTS5_SHADOW_TABLES {
        if let Some((object_type, _, sql)) = sqlite_master_row_raw(transaction, shadow)?
            && (object_type != "table"
                || !sql.is_some_and(|sql| is_own_fts5_shadow_table(shadow, &sql)))
        {
            return Err(FtsRepairError::Other(HermesError::Storage(format!(
                "refusing to rebuild the search index: {shadow} is not this \
                 store's FTS5 shadow table"
            ))));
        }
    }
    let mut teardown = String::new();
    if virtual_table_sql.is_some() {
        teardown.push_str("DROP TABLE messages_fts;");
    } else {
        // The virtual table is gone, so its shadow tables (which SQLite
        // drops together with it) can only linger as exact-name orphans.
        for shadow in schema::FTS5_SHADOW_TABLES {
            teardown.push_str("DROP TABLE IF EXISTS ");
            teardown.push_str(shadow);
            teardown.push(';');
        }
    }
    // The three sync triggers are dropped and recreated below; a trigger
    // squatting on one of their exact names must first prove it is this
    // store's own `messages` trigger.
    for trigger in schema::FTS_TRIGGER_NAMES {
        if let Some((object_type, tbl_name, sql)) = sqlite_master_row_raw(transaction, trigger)?
            && (object_type != "trigger"
                || tbl_name != "messages"
                || !sql.is_some_and(|sql| is_own_fts_trigger(trigger, &sql)))
        {
            return Err(FtsRepairError::Other(HermesError::Storage(format!(
                "refusing to rebuild the search index: trigger {trigger} is not this \
                 store's messages sync trigger"
            ))));
        }
        teardown.push_str("DROP TRIGGER IF EXISTS ");
        teardown.push_str(trigger);
        teardown.push(';');
    }
    transaction
        .execute_batch(&teardown)
        .map_err(FtsRepairError::from_rusqlite)?;
    transaction
        .execute_batch(schema::FTS_VIRTUAL_TABLE_SQL)
        .map_err(FtsRepairError::from_rusqlite)?;
    transaction
        .execute(
            "INSERT INTO messages_fts(rowid, session_id, content)
             SELECT id, session_id, content FROM messages",
            [],
        )
        .map_err(FtsRepairError::from_rusqlite)?;
    transaction
        .execute_batch(&schema::fts_triggers_sql())
        .map_err(FtsRepairError::from_rusqlite)?;
    // Verify the rebuilt index with FTS5's own consistency check and row
    // count parity before anything commits.
    transaction
        .execute(
            "INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')",
            [],
        )
        .map_err(FtsRepairError::from_rusqlite)?;
    let index_rows: i64 = transaction
        .query_row("SELECT COUNT(*) FROM messages_fts", [], |row| row.get(0))
        .map_err(FtsRepairError::from_rusqlite)?;
    let message_rows: i64 = transaction
        .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
        .map_err(FtsRepairError::from_rusqlite)?;
    if index_rows != message_rows {
        return Err(FtsRepairError::Other(HermesError::Storage(format!(
            "rebuilt search index holds {index_rows} rows for {message_rows} messages"
        ))));
    }
    Ok(())
}

/// The `type`, `tbl_name`, and `sql` of the `sqlite_master` row named
/// `name`, if one exists. A `NULL` sql stays `None` so hand-mangled rows
/// fail every admission check below.
fn sqlite_master_row(
    transaction: &Transaction<'_>,
    name: &str,
) -> HermesResult<Option<(String, String, Option<String>)>> {
    sqlite_master_row_raw(transaction, name).map_err(FtsRepairError::into_hermes_error)
}

/// Raw-result form of [`sqlite_master_row`] for the rebuild admission, so a
/// transient lock on the lookup stays classifiable by SQLite result code.
fn sqlite_master_row_raw(
    transaction: &Transaction<'_>,
    name: &str,
) -> Result<Option<(String, String, Option<String>)>, FtsRepairError> {
    transaction
        .query_row(
            "SELECT type, tbl_name, sql FROM sqlite_master WHERE name = ?1",
            [name],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            },
        )
        .optional()
        .map_err(FtsRepairError::from_rusqlite)
}

/// Split a DDL statement into comparison tokens: `(`, `)`, and `,` stand
/// alone, quoted strings (with `''`/`""` escapes) stay single tokens, and
/// every token is ASCII-uppercased - so any two spellings of one statement
/// that differ only in whitespace, line breaks, or keyword case compare
/// equal, while quoting, values, and structure stay significant.
fn ddl_comparison_tokens(sql: &str) -> Vec<String> {
    let sql = sql.trim().trim_end_matches(';');
    let mut tokens = Vec::new();
    let mut token = String::new();
    let upper = sql.to_ascii_uppercase();
    let mut characters = upper.chars().peekable();
    while let Some(&character) = characters.peek() {
        match character {
            '(' | ')' | ',' => {
                if !token.is_empty() {
                    tokens.push(std::mem::take(&mut token));
                }
                tokens.push(character.to_string());
                characters.next();
            }
            character if character.is_whitespace() => {
                if !token.is_empty() {
                    tokens.push(std::mem::take(&mut token));
                }
                characters.next();
            }
            quote @ ('\'' | '"') => {
                // A quoted string or quoted identifier is one token, so
                // whitespace and punctuation inside it stay significant.
                token.push(quote);
                characters.next();
                while let Some(next) = characters.next() {
                    token.push(next);
                    if next != quote {
                        continue;
                    }
                    // A doubled quote is an escape inside the literal.
                    if characters.peek() == Some(&quote) {
                        if let Some(escaped) = characters.next() {
                            token.push(escaped);
                        }
                    } else {
                        break;
                    }
                }
            }
            _ => {
                token.push(character);
                characters.next();
            }
        }
    }
    if !token.is_empty() {
        tokens.push(token);
    }
    tokens
}

/// Drop SQLite's `IF NOT EXISTS` qualifier from a `CREATE` statement's token
/// stream: `sqlite_master.sql` never stores it, while this schema's DDL
/// consts always spell it, so canonical and stored spellings need it removed
/// before comparing. `create_keyword_len` is the number of leading keyword
/// tokens before the qualifier (2 for `CREATE TABLE` and `CREATE TRIGGER`,
/// 3 for `CREATE VIRTUAL TABLE`).
fn without_if_not_exists(mut tokens: Vec<String>, create_keyword_len: usize) -> Vec<String> {
    const QUALIFIER: [&str; 3] = ["IF", "NOT", "EXISTS"];
    let start = create_keyword_len;
    if tokens.len() >= start + QUALIFIER.len()
        && tokens[start..start + QUALIFIER.len()]
            .iter()
            .map(String::as_str)
            .eq(QUALIFIER.iter().copied())
    {
        tokens.drain(start..start + QUALIFIER.len());
    }
    tokens
}

/// Whether `sql` is the `CREATE VIRTUAL TABLE` statement this schema issues
/// for `messages_fts`, so a same-named foreign table can be refused before
/// any repair touches it.
///
/// The comparison is token-exact against [`schema::FTS_VIRTUAL_TABLE_SQL`] -
/// this schema's own single source of truth - modulo only the spelling
/// differences SQLite preserves in `sqlite_master.sql`: whitespace runs,
/// keyword and identifier case, the `IF NOT EXISTS` qualifier (stored SQL
/// omits it), and the trailing statement semicolon. The module must be
/// `fts5` with exactly `session_id UNINDEXED`, `content`, and this schema's
/// tokenizer, so `fts5(payload)`, `fts5vocab(...)`, and any virtual table
/// with extra, missing, reordered, or differently-optioned columns is
/// refused.
fn is_own_fts5_virtual_table(sql: &str) -> bool {
    let candidate = without_if_not_exists(ddl_comparison_tokens(sql), 3);
    let canonical = without_if_not_exists(ddl_comparison_tokens(schema::FTS_VIRTUAL_TABLE_SQL), 3);
    candidate == canonical
}

/// SQLite FTS5's exact shadow-table DDL for this schema's `messages_fts`,
/// keyed by shadow-table name: the statements SQLite issues when it creates
/// the virtual table (and drops together with it). A same-named leftover
/// table is only admitted to the teardown when its stored DDL matches one
/// of these shapes.
fn expected_fts5_shadow_table_sql(shadow: &str) -> Option<&'static str> {
    match shadow {
        "messages_fts_data" => {
            Some("CREATE TABLE 'messages_fts_data'(id INTEGER PRIMARY KEY, block BLOB)")
        }
        "messages_fts_idx" => Some(
            "CREATE TABLE 'messages_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, term)) \
             WITHOUT ROWID",
        ),
        "messages_fts_content" => {
            Some("CREATE TABLE 'messages_fts_content'(id INTEGER PRIMARY KEY, c0, c1)")
        }
        "messages_fts_docsize" => {
            Some("CREATE TABLE 'messages_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)")
        }
        "messages_fts_config" => {
            Some("CREATE TABLE 'messages_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID")
        }
        _ => None,
    }
}

/// Whether `sql` is SQLite's own DDL for the `messages_fts` shadow table
/// named `shadow`: a `CREATE TABLE` whose header names exactly that table
/// (bare, quoted, or `main.`-qualified) and whose column definitions match
/// FTS5's shadow schema for it - so a foreign table squatting on the exact
/// name is refused instead of dropped.
fn is_own_fts5_shadow_table(shadow: &str, sql: &str) -> bool {
    let Some(expected) = expected_fts5_shadow_table_sql(shadow) else {
        return false;
    };
    let candidate = ddl_comparison_tokens(sql);
    let expected = ddl_comparison_tokens(expected);
    // Both streams are [CREATE, TABLE, <name>, (, <body...>].
    candidate.len() == expected.len()
        && candidate.len() > 3
        && candidate[0] == "CREATE"
        && candidate[1] == "TABLE"
        && ddl_table_header_names(shadow, &candidate[2])
        && candidate[3..] == expected[3..]
}

/// Whether a `CREATE TABLE` object-name token names `shadow`, ignoring the
/// spelling differences SQLite stores: an optional `main.` schema qualifier
/// and one pair of surrounding quote characters, as FTS5's own quoted
/// shadow-table names use.
fn ddl_table_header_names(shadow: &str, token: &str) -> bool {
    ddl_object_name(token) == shadow.to_ascii_uppercase()
}

/// A DDL object-name token with the spellings SQLite preserves verbatim in
/// `sqlite_master.sql` but this schema's DDL consts never issue stripped: an
/// optional `main.` schema qualifier and one pair of surrounding quote
/// characters, as FTS5's own quoted shadow-table names use.
fn ddl_object_name(token: &str) -> &str {
    let token = token.strip_prefix("MAIN.").unwrap_or(token);
    if token.len() < 2 {
        return token;
    }
    let first = token.as_bytes()[0];
    let last = token.as_bytes()[token.len() - 1];
    let quoted = (first == b'\'' && last == b'\'') || (first == b'"' && last == b'"');
    if quoted {
        &token[1..token.len() - 1]
    } else {
        token
    }
}

/// This schema's canonical DDL for the named FTS sync trigger: the same
/// single source of truth schema initialization creates the trigger from.
fn expected_fts_trigger_sql(trigger: &str) -> Option<&'static str> {
    match trigger {
        "messages_fts_after_insert" => Some(schema::FTS_TRIGGER_AFTER_INSERT_SQL),
        "messages_fts_after_delete" => Some(schema::FTS_TRIGGER_AFTER_DELETE_SQL),
        "messages_fts_after_update" => Some(schema::FTS_TRIGGER_AFTER_UPDATE_SQL),
        _ => None,
    }
}

/// Whether the `sqlite_master` DDL of the trigger named `trigger` is this
/// store's own `messages` sync trigger: a token-exact match of the schema's
/// canonical DDL for that name - the same single source of truth schema
/// initialization creates the trigger from. Merely referencing `messages_fts`
/// proves nothing: a foreign trigger squatting on the name with an unrelated
/// body is refused, however many index tokens its body mentions.
///
/// The comparison tolerates only the spelling differences SQLite preserves
/// in `sqlite_master.sql`: whitespace runs, keyword and identifier case, the
/// `IF NOT EXISTS` qualifier (stored SQL omits it), the trailing statement
/// semicolon, and object names carrying an optional `main.` schema qualifier
/// or one pair of surrounding quote characters ([`ddl_object_name`]). The
/// statement structure, body, and every literal must match the canonical
/// DDL exactly.
fn is_own_fts_trigger(trigger: &str, sql: &str) -> bool {
    let Some(canonical) = expected_fts_trigger_sql(trigger) else {
        return false;
    };
    let candidate = without_if_not_exists(ddl_comparison_tokens(sql), 2);
    let canonical = without_if_not_exists(ddl_comparison_tokens(canonical), 2);
    candidate.len() == canonical.len()
        && candidate
            .iter()
            .zip(&canonical)
            .all(|(found, wanted)| ddl_object_name(found) == wanted.as_str())
}

/// Maximum number of integrity-check findings [`collect_integrity_findings`]
/// reads before the list counts as truncated and untrustworthy. SQLite caps
/// `PRAGMA integrity_check` at 100 findings by default and stops checking
/// once the budget is spent, so a longer, explicit budget is requested here
/// and a list that still hits the cap is never trusted: findings truncated
/// at the cap could present mixed corruption as search-index-only damage.
const INTEGRITY_FINDING_CAP: usize = 1000;

/// Every problem a full `PRAGMA integrity_check` reports, read under an
/// explicit [`INTEGRITY_FINDING_CAP`] budget far above SQLite's own
/// 100-finding default: `["ok"]` for a sound database, one entry per problem
/// row otherwise. A caller must treat a list whose length hit the cap as
/// truncated - damage past SQLite's halt point goes unreported.
#[cfg(test)]
fn collect_integrity_findings(connection: &Connection) -> HermesResult<Vec<String>> {
    collect_integrity_findings_raw(connection).storage()
}

/// Raw-result form of [`collect_integrity_findings`] for callers that must
/// distinguish a transient lock from corruption by SQLite result code.
fn collect_integrity_findings_raw(connection: &Connection) -> rusqlite::Result<Vec<String>> {
    let mut statement =
        connection.prepare(&format!("PRAGMA integrity_check({INTEGRITY_FINDING_CAP})"))?;
    let rows = statement.query_map([], |row| row.get::<_, String>(0))?;
    let mut findings = Vec::new();
    for row in rows {
        findings.push(row?);
    }
    Ok(findings)
}

/// Whether an integrity-check finding reports damage to this store's own
/// `messages_fts` search index.
///
/// Port of upstream's `fts_index_in_finding`: the finding must be exactly one
/// of the two texts SQLite 3.44+ emits for a damaged FTS5 index - FTS5's
/// verdict on the inverted index (`malformed inverted index for FTS5 table
/// main.messages_fts`) or its blob-reading diagnostic naming the table
/// (`fts5: corruption found reading blob N from table "messages_fts"`) - so
/// any other damage reads as what it is and no prefix collision can make
/// unrelated findings look like index damage. The schema qualifier is
/// restricted to this store's own `main` database (or an unqualified table
/// name in the blob diagnostic): an attached `aux.` or `temp.` table named
/// `messages_fts` is foreign and never index damage this store may repair.
fn is_fts_index_finding(finding: &str) -> bool {
    const VERDICT_PREFIX: &str = "malformed inverted index for FTS5 table ";
    const TABLE: &str = "messages_fts";
    if let Some(rest) = finding.strip_prefix(VERDICT_PREFIX) {
        // "<schema>.messages_fts" - only the main database's table.
        let Some((schema, table)) = rest.split_once('.') else {
            return false;
        };
        return table == TABLE && schema.eq_ignore_ascii_case("main");
    }
    if let Some(rest) = finding.strip_prefix("fts5: ") {
        let quoted_table = format!(" table \"{TABLE}\"");
        if let Some(prefix) = rest.strip_suffix(&quoted_table) {
            return !prefix.contains('"');
        }
    }
    false
}

fn sidecar_path(db_path: &Path, suffix: &str) -> PathBuf {
    let mut os = db_path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Return whether an existing regular WAL sidecar would resolve a foreign
/// page size into this database.
///
/// SQLite's WAL header stores the page size as a big-endian `u32` at offset 8,
/// and every frame from that WAL is interpreted with it. A WAL whose page size
/// differs from the main database header can leave SQLite resolving stale
/// schema pages while `quick_check` still reports the database healthy, so the
/// mismatch is treated as WAL corruption rather than left to chance. Both
/// headers are read through descriptors opened without following symbolic
/// links; missing, non-regular, short, or non-WAL-magic files are not evidence
/// of this specific corruption and return `false`.
///
/// The inspection mirrors SQLite WAL recovery exactly, because only frames
/// recovery would resolve can corrupt anything. Recovery first verifies the
/// 32-byte header checksum and rejects the whole WAL when it fails; it then
/// walks frames sequentially, stopping at the first frame whose salts do not
/// match the header's or whose cumulative checksum does not chain - trailing
/// frames left by a recycled or truncated WAL are invisible to every reader.
/// Finally only frames inside a committed transaction count: recovery stops at
/// the last commit frame (`db_size` > 0 in the frame header), so a page-1
/// frame with a foreign page size that no commit frame closes is never
/// resolved and must not quarantine a healthy WAL.
#[allow(clippy::too_many_lines)]
fn wal_sidecar_has_foreign_page_size(db_path: &Path) -> bool {
    use std::io::{Seek, SeekFrom};

    const DATABASE_HEADER_BYTES: usize = 18;
    const WAL_HEADER_BYTES: usize = 32;
    const WAL_FRAME_HEADER_BYTES: usize = 24;
    const WAL_MAGIC_LITTLE_ENDIAN: u32 = 0x377f_0682;
    const WAL_MAGIC_BIG_ENDIAN: u32 = 0x377f_0683;
    const MAX_PAGE_SIZE: u32 = 65_536;
    const MAX_WAL_FRAMES_TO_INSPECT: usize = 4_096;

    let Some(database_header) = read_regular_file_prefix(db_path, DATABASE_HEADER_BYTES) else {
        return false;
    };
    if database_header.len() < DATABASE_HEADER_BYTES {
        return false;
    }
    if !database_header.starts_with(b"SQLite format 3\0") {
        return false;
    }
    let database_page_size = match u16::from_be_bytes([database_header[16], database_header[17]]) {
        1 => MAX_PAGE_SIZE,
        page_size => u32::from(page_size),
    };
    if !(512..=MAX_PAGE_SIZE).contains(&database_page_size) || !database_page_size.is_power_of_two()
    {
        return false;
    }

    let Some(mut wal_file) = open_regular_file_nofollow(&sidecar_path(db_path, "-wal")) else {
        return false;
    };
    let Some(wal_header) = read_exact_prefix(&mut wal_file, WAL_HEADER_BYTES) else {
        return false;
    };
    if wal_header.len() < WAL_HEADER_BYTES {
        return false;
    }
    let magic = u32::from_be_bytes([wal_header[0], wal_header[1], wal_header[2], wal_header[3]]);
    let big_endian = match magic {
        WAL_MAGIC_LITTLE_ENDIAN => false,
        WAL_MAGIC_BIG_ENDIAN => true,
        _ => return false,
    };
    // Recovery verifies the header checksum before trusting anything else; a
    // WAL that fails it resolves no frames at all.
    let (header_checksum_one, header_checksum_two) =
        sqlite_wal_checksum(&wal_header[..24], 0, 0, big_endian);
    if header_checksum_one
        != u32::from_be_bytes([
            wal_header[24],
            wal_header[25],
            wal_header[26],
            wal_header[27],
        ])
        || header_checksum_two
            != u32::from_be_bytes([
                wal_header[28],
                wal_header[29],
                wal_header[30],
                wal_header[31],
            ])
    {
        return false;
    }
    let wal_page_size =
        u32::from_be_bytes([wal_header[8], wal_header[9], wal_header[10], wal_header[11]]);
    if !(512..=MAX_PAGE_SIZE).contains(&wal_page_size) || !wal_page_size.is_power_of_two() {
        return false;
    }
    // A live WAL written for a different page size corrupts this database as
    // soon as any of its frames is recovered, whether or not a page-1 frame
    // appears before the first commit.
    let header_page_size_is_foreign = wal_page_size != database_page_size;
    let header_salt_one = u32::from_be_bytes([
        wal_header[16],
        wal_header[17],
        wal_header[18],
        wal_header[19],
    ]);
    let header_salt_two = u32::from_be_bytes([
        wal_header[20],
        wal_header[21],
        wal_header[22],
        wal_header[23],
    ]);

    let frame_stride = u64::from(wal_page_size).saturating_add(WAL_FRAME_HEADER_BYTES as u64);
    let wal_page_size_usize = usize::try_from(wal_page_size).unwrap_or(usize::MAX);
    let mut checksum_one = header_checksum_one;
    let mut checksum_two = header_checksum_two;
    // A page-1 frame with a foreign page size inside the transaction that is
    // still uncommitted is invisible to readers; only a commit frame closes
    // the transaction and makes its pages resolvable.
    let mut transaction_has_foreign_page_one = false;
    for frame_index in 0..MAX_WAL_FRAMES_TO_INSPECT {
        let Some(frame_offset) = (WAL_HEADER_BYTES as u64).checked_add(
            u64::try_from(frame_index)
                .ok()
                .and_then(|index| index.checked_mul(frame_stride))
                .unwrap_or(u64::MAX),
        ) else {
            break;
        };
        if wal_file.seek(SeekFrom::Start(frame_offset)).is_err() {
            break;
        }
        let Some(frame_header) = read_exact_prefix(&mut wal_file, WAL_FRAME_HEADER_BYTES) else {
            break;
        };
        if frame_header.len() < WAL_FRAME_HEADER_BYTES {
            break;
        }
        // Trailing frames from an older WAL generation carry stale salts or a
        // broken cumulative checksum; recovery stops at the first one, so
        // nothing from here on is ever resolved and none of it is evidence.
        if u32::from_be_bytes([
            frame_header[8],
            frame_header[9],
            frame_header[10],
            frame_header[11],
        ]) != header_salt_one
            || u32::from_be_bytes([
                frame_header[12],
                frame_header[13],
                frame_header[14],
                frame_header[15],
            ]) != header_salt_two
        {
            break;
        }
        let Some(page) = read_exact_prefix(&mut wal_file, wal_page_size_usize) else {
            break;
        };
        if page.len() < wal_page_size_usize {
            break;
        }
        let (next_one, next_two) =
            sqlite_wal_checksum(&frame_header[..8], checksum_one, checksum_two, big_endian);
        let (next_one, next_two) = sqlite_wal_checksum(&page, next_one, next_two, big_endian);
        if next_one
            != u32::from_be_bytes([
                frame_header[16],
                frame_header[17],
                frame_header[18],
                frame_header[19],
            ])
            || next_two
                != u32::from_be_bytes([
                    frame_header[20],
                    frame_header[21],
                    frame_header[22],
                    frame_header[23],
                ])
        {
            break;
        }
        checksum_one = next_one;
        checksum_two = next_two;
        let page_number = u32::from_be_bytes([
            frame_header[0],
            frame_header[1],
            frame_header[2],
            frame_header[3],
        ]);
        if page_number == 1 && page.starts_with(b"SQLite format 3\0") {
            let frame_page_size = match u16::from_be_bytes([page[16], page[17]]) {
                1 => MAX_PAGE_SIZE,
                page_size => u32::from(page_size),
            };
            if frame_page_size != database_page_size {
                transaction_has_foreign_page_one = true;
            }
        }
        // A commit frame closes the transaction: every page it covered is now
        // resolvable by readers, so a foreign page size inside it quarantines.
        let database_size_pages = u32::from_be_bytes([
            frame_header[4],
            frame_header[5],
            frame_header[6],
            frame_header[7],
        ]);
        if database_size_pages > 0 {
            if transaction_has_foreign_page_one || header_page_size_is_foreign {
                return true;
            }
            transaction_has_foreign_page_one = false;
        }
    }
    false
}

/// Open an existing regular file without following symbolic links.
fn open_regular_file_nofollow(path: &Path) -> Option<fs::File> {
    let metadata = fs::symlink_metadata(path).ok()?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return None;
    }
    let file = open_read_nofollow(path).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }
    Some(file)
}

/// Read up to `length` bytes from an open file descriptor, retrying `EINTR`.
fn read_exact_prefix(file: &mut fs::File, length: usize) -> Option<Vec<u8>> {
    let mut prefix = vec![0_u8; length];
    let mut filled = 0;
    while filled < prefix.len() {
        match file.read(&mut prefix[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    prefix.truncate(filled);
    Some(prefix)
}

/// Read at most `length` leading bytes from a regular file without following
/// symbolic links.
///
/// Returns `None` for a missing or non-regular path, a symbolic link (checked
/// before opening and enforced by `O_NOFOLLOW` on Unix), a short read failure,
/// or any other inspection error. Callers use this only for best-effort header
/// inspection before opening the store normally.
fn read_regular_file_prefix(path: &Path, length: usize) -> Option<Vec<u8>> {
    let mut file = open_regular_file_nofollow(path)?;
    read_exact_prefix(&mut file, length)
}

#[cfg(unix)]
fn open_read_nofollow(path: &Path) -> std::io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;

    fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_read_nofollow(path: &Path) -> std::io::Result<fs::File> {
    fs::OpenOptions::new().read(true).open(path)
}

/// Open and exclusively lock the reusable quarantine lock file.
///
/// The lock serializes hard-link creation, identity checks, and WAL removal
/// across processes. It contains no data, so the same file is reused
/// indefinitely and the operating system releases the lock on drop.
#[cfg(unix)]
fn acquire_quarantine_lock(path: &Path) -> HermesResult<fs::File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
        .map_err(|error| map_nofollow_open_error(path, error))?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.nlink() > 1 {
        return Err(HermesError::Security(format!(
            "refusing unsafe WAL quarantine lock: {}",
            path.display()
        )));
    }
    if metadata.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.lock()?;
    Ok(file)
}

/// Open and exclusively lock the reusable quarantine lock file.
#[cfg(not(unix))]
fn acquire_quarantine_lock(path: &Path) -> HermesResult<fs::File> {
    if fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink()) {
        return Err(HermesError::Security(format!(
            "refusing symlink WAL quarantine lock: {}",
            path.display()
        )));
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular WAL quarantine lock: {}",
            path.display()
        )));
    }
    file.lock()?;
    Ok(file)
}

fn quarantine_wal_sidecar_at(db_path: &Path, unix_ts: i64) -> HermesResult<Option<PathBuf>> {
    let wal_path = sidecar_path(db_path, "-wal");
    let shm_path = sidecar_path(db_path, "-shm");

    reject_symlink_path(db_path, "state database")?;
    reject_symlink_path(&wal_path, "WAL sidecar")?;
    reject_symlink_path(&shm_path, "SHM sidecar")?;

    // Serialize the whole quarantine transaction across processes. A one-second
    // timestamp is not an identity: without this lock two recoveries in the
    // same second can both observe the WAL, and the loser would fail with a
    // conflict after the winner removes it. The lock file never contains data
    // and stays reusable across runs.
    let lock_path = sidecar_path(&wal_path, ".quarantine.lock");
    let _lock = acquire_quarantine_lock(&lock_path)?;

    let Some(wal_file) = open_wal_sidecar_for_quarantine(&wal_path)? else {
        return Ok(None);
    };
    // Keep the opened file alive so its inode identity cannot be recycled during checks.
    let wal_metadata = wal_file.metadata()?;
    // A second hard link to the WAL inode would survive the quarantine below and
    // keep the quarantined bytes reachable and writable elsewhere, so re-verify
    // through the open descriptor immediately before linking (the link itself
    // legitimately raises `nlink` to 2 right after).
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if wal_file.metadata()?.nlink() != 1 {
            return Err(HermesError::Security(format!(
                "refusing hard-linked WAL sidecar: {}",
                wal_path.display()
            )));
        }
    }
    let quarantined_path = sidecar_path(&wal_path, &format!(".corrupt.{unix_ts}"));
    // `hard_link` is atomic and never replaces an existing destination, so a
    // timestamp already claimed by an earlier quarantine or backup fails
    // closed instead of overwriting it or inventing a second name.
    match fs::hard_link(&wal_path, &quarantined_path) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            return Err(HermesError::Conflict(format!(
                "WAL quarantine destination already exists: {}",
                quarantined_path.display()
            )));
        }
        Err(error) => return Err(error.into()),
    }

    let quarantined_metadata = fs::symlink_metadata(&quarantined_path)?;
    if !wal_sidecar_identity_matches(&quarantined_metadata, &wal_metadata) {
        // The hard link succeeded, so `quarantined_path` was created by us and can be
        // removed safely; never touch `wal_path` when the linked inode is unexpected.
        match fs::remove_file(&quarantined_path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                warn!(
                    path = %quarantined_path.display(),
                    error = %error,
                    "failed to remove mismatched WAL quarantine link"
                );
            }
        }
        return Err(HermesError::Security(format!(
            "quarantined WAL link does not match opened sidecar: {}",
            quarantined_path.display()
        )));
    }

    let wal_path_metadata = fs::symlink_metadata(&wal_path)?;
    if !wal_sidecar_identity_matches(&wal_path_metadata, &wal_metadata) {
        return Err(HermesError::Security(format!(
            "WAL sidecar changed during quarantine: {}",
            wal_path.display()
        )));
    }
    fs::remove_file(&wal_path)?;

    match fs::symlink_metadata(&shm_path) {
        Ok(metadata) if metadata.is_file() => match fs::remove_file(&shm_path) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        },
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink SHM sidecar: {}",
                shm_path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    debug!(
        db = %db_path.display(),
        wal = %quarantined_path.display(),
        "quarantined WAL sidecar"
    );
    Ok(Some(quarantined_path))
}

#[cfg(unix)]
fn open_wal_sidecar_for_quarantine(path: &Path) -> HermesResult<Option<fs::File>> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(map_nofollow_open_error(path, error)),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular WAL sidecar: {}",
            path.display()
        )));
    }
    if metadata.nlink() > 1 {
        return Err(HermesError::Security(format!(
            "refusing hard-linked WAL sidecar: {}",
            path.display()
        )));
    }
    if metadata.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(Some(file))
}

#[cfg(not(unix))]
fn open_wal_sidecar_for_quarantine(path: &Path) -> HermesResult<Option<fs::File>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink WAL sidecar: {}",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let file = match fs::OpenOptions::new().read(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular WAL sidecar: {}",
            path.display()
        )));
    }
    Ok(Some(file))
}

#[cfg(unix)]
fn wal_sidecar_identity_matches(metadata: &fs::Metadata, opened: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;

    metadata.is_file() && metadata.dev() == opened.dev() && metadata.ino() == opened.ino()
}

#[cfg(not(unix))]
fn wal_sidecar_identity_matches(metadata: &fs::Metadata, opened: &fs::Metadata) -> bool {
    let _ = opened;
    metadata.is_file()
}

fn reject_symlink_path(path: &Path, description: &str) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink {description}: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn reject_symlink_sidecar(db_path: &Path, suffix: &str) -> HermesResult<()> {
    let path = sidecar_path(db_path, suffix);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink database sidecar: {}",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn harden_sqlite_sidecars(db_path: &Path) -> HermesResult<()> {
    for suffix in SQLITE_SIDECARS {
        reject_symlink_sidecar(db_path, suffix)?;
        tighten_existing_file_mode(&sidecar_path(db_path, suffix), false)?;
    }
    Ok(())
}

fn prepare_private_wal_sidecars(db_path: &Path) -> HermesResult<()> {
    for suffix in ["-wal", "-shm"] {
        let path = sidecar_path(db_path, suffix);
        reject_symlink_path(&path, "database sidecar")?;
        prepare_private_database_file(&path)?;
    }
    Ok(())
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

    FLAGS
}

#[cfg(unix)]
fn is_nofollow_errno(code: Option<i32>) -> bool {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "dragonfly",
        target_os = "openbsd",
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(target_os = "freebsd")]
    const CODES: &[i32] = &[62, 31]; // ELOOP, EMLINK

    #[cfg(target_os = "netbsd")]
    const CODES: &[i32] = &[62, 79]; // ELOOP, EFTYPE

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const CODES: &[i32] = &[90]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    const CODES: &[i32] = &[40]; // ELOOP

    code.is_some_and(|raw| CODES.contains(&raw))
}

#[cfg(unix)]
fn map_nofollow_open_error(path: &Path, error: std::io::Error) -> HermesError {
    if is_nofollow_errno(error.raw_os_error())
        || fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
    {
        return HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        ));
    }
    error.into()
}

#[cfg(unix)]
fn create_private_staging_dir(path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::DirBuilderExt;

    fs::DirBuilder::new().mode(0o700).create(path)?;
    Ok(())
}

#[cfg(not(unix))]
fn create_private_staging_dir(path: &Path) -> HermesResult<()> {
    fs::create_dir(path)?;
    Ok(())
}

/// Create or harden an owner-only database file and return the identity read
/// from the hardened descriptor.
#[cfg(unix)]
fn prepare_private_database_file(path: &Path) -> HermesResult<DatabaseFileIdentity> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    let flags = unix_nofollow_nonblock_flags();
    match fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .custom_flags(flags)
        .open(path)
    {
        Ok(file) => {
            let metadata = file.metadata()?;
            if metadata.nlink() > 1 {
                return Err(HermesError::Security(format!(
                    "refusing hard-linked state database: {}",
                    path.display()
                )));
            }
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
            Ok(DatabaseFileIdentity::of(&metadata))
        }
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            let file = open_nofollow_for_read(path)
                .map_err(|open_error| map_nofollow_open_error(path, open_error))?;
            tighten_open_private_file(&file, path)
        }
        Err(error) => Err(map_nofollow_open_error(path, error)),
    }
}

/// Create or check a database file and return its identity.
#[cfg(not(unix))]
fn prepare_private_database_file(path: &Path) -> HermesResult<DatabaseFileIdentity> {
    if let Ok(metadata) = fs::symlink_metadata(path)
        && metadata.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        )));
    }
    match fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)
    {
        Ok(file) => Ok(DatabaseFileIdentity::of(&file.metadata()?)),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            tighten_existing_file_mode(path, true)?;
            Ok(DatabaseFileIdentity::of(&fs::symlink_metadata(path)?))
        }
        Err(error) => Err(error.into()),
    }
}

/// Error for a database path that no longer names the writer's file.
fn replaced_state_database_error(path: &Path) -> HermesError {
    HermesError::Security(format!(
        "refusing state database path that no longer names the writer's file: {}",
        path.display()
    ))
}

/// Verify, without opening a descriptor, that `path` still names the
/// writer's hardened database file and that its sidecars stay hardened.
///
/// Applies the checks of [`tighten_existing_file_mode`] read-only to `lstat`
/// metadata - no symbolic link, a regular file owned by the current user
/// with a single link - and requires mode `0600` instead of repairing it.
/// The database must also carry the writer's `(dev, ino)`, so a renamed,
/// replaced, or removed path fails closed with [`HermesError::Security`].
#[cfg(unix)]
fn verify_snapshot_database_file(path: &Path, expected: DatabaseFileIdentity) -> HermesResult<()> {
    let Some(metadata) = verified_snapshot_file_metadata(path)? else {
        return Err(replaced_state_database_error(path));
    };
    if DatabaseFileIdentity::of(&metadata) != expected {
        return Err(replaced_state_database_error(path));
    }
    for suffix in SQLITE_SIDECARS {
        verified_snapshot_file_metadata(&sidecar_path(path, suffix))?;
    }
    Ok(())
}

/// Check one database file or sidecar for [`verify_snapshot_database_file`],
/// returning `None` when nothing exists at `path`.
#[cfg(unix)]
fn verified_snapshot_file_metadata(path: &Path) -> HermesResult<Option<fs::Metadata>> {
    use std::os::unix::fs::PermissionsExt;

    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        )));
    }
    verify_private_file_metadata(&metadata, path)?;
    if metadata.permissions().mode() & 0o777 != 0o600 {
        return Err(HermesError::Security(format!(
            "refusing state database that is not owner-only: {}",
            path.display()
        )));
    }
    Ok(Some(metadata))
}

/// Verify that `path` still names the writer's database file and that the
/// database and its sidecars pass the store's symlink and regular-file checks.
#[cfg(not(unix))]
fn verify_snapshot_database_file(path: &Path, expected: DatabaseFileIdentity) -> HermesResult<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Err(replaced_state_database_error(path));
        }
        Err(error) => return Err(error.into()),
    };
    if DatabaseFileIdentity::of(&metadata) != expected {
        return Err(replaced_state_database_error(path));
    }
    tighten_existing_file_mode(path, true)?;
    harden_sqlite_sidecars(path)
}

/// Refuse a state database file owned by anyone other than the current
/// effective user.
///
/// The effective UID comes from [`hermes_core::paths::current_effective_uid`],
/// which uses a cross-platform `geteuid(2)` binding on every Unix target.
/// macOS and the BSDs therefore enforce the same owner check as Linux, and an
/// unavailable effective UID fails closed instead of skipping ownership.
#[cfg(unix)]
fn verify_current_file_owner(metadata: &fs::Metadata, path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::MetadataExt;

    let Some(effective_uid) = hermes_core::paths::current_effective_uid() else {
        return Err(HermesError::Security(
            "could not determine the current effective user ID".to_owned(),
        ));
    };
    if metadata.uid() != effective_uid {
        return Err(HermesError::Security(format!(
            "refusing state database file owned by another user: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn open_nofollow_for_read(path: &Path) -> std::io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;

    fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(unix)]
fn tighten_existing_file_mode(path: &Path, must_exist: bool) -> HermesResult<()> {
    match open_nofollow_for_read(path) {
        Ok(file) => tighten_open_private_file(&file, path).map(|_| ()),
        Err(error) if !must_exist && error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(map_nofollow_open_error(path, error)),
    }
}

/// Verify a descriptor opened without following symlinks, tighten it to
/// `0600`, and return the identity of the file it refers to.
#[cfg(unix)]
fn tighten_open_private_file(file: &fs::File, path: &Path) -> HermesResult<DatabaseFileIdentity> {
    use std::os::unix::fs::PermissionsExt;

    let metadata = file.metadata()?;
    verify_private_file_metadata(&metadata, path)?;
    if metadata.permissions().mode() & 0o777 != 0o600 {
        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(DatabaseFileIdentity::of(&metadata))
}

/// Refuse a state database file that is not a regular file owned by the
/// current user with exactly one link.
#[cfg(unix)]
fn verify_private_file_metadata(metadata: &fs::Metadata, path: &Path) -> HermesResult<()> {
    use std::os::unix::fs::MetadataExt;

    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular state database: {}",
            path.display()
        )));
    }
    verify_current_file_owner(metadata, path)?;
    if metadata.nlink() > 1 {
        return Err(HermesError::Security(format!(
            "refusing hard-linked state database: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(not(unix))]
fn tighten_existing_file_mode(path: &Path, must_exist: bool) -> HermesResult<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if !must_exist && error.kind() == ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink state database: {}",
            path.display()
        )));
    }
    if !metadata.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular state database: {}",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use hermes_core::{INTERNAL_NOTIFICATION_DISPLAY_KIND, STEER_DISPLAY_KIND};

    use super::isolation_bounds_tests::session;
    use super::*;

    #[test]
    fn recall_visibility_cache_reuses_shared_sets_without_cloning() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let id = SessionId("recall-cache-arc".to_owned());
        store.create_session(&session(&id.0, None))?;
        store.append_message(&id, &Message::user("hello"))?;
        let connection = store.lock()?;
        let mut cache = BTreeMap::new();
        let first = recall_visible_id_cached(&connection, &id, &mut cache)?;
        let second = recall_visible_id_cached(&connection, &id, &mut cache)?;
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.len(), 1);
        Ok(())
    }

    #[test]
    fn usage_anchor_round_trip_preserves_route_for_repricing_and_clearing() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let id = SessionId("usage-anchor-roundtrip".to_owned());
        store.create_session(&session(&id.0, None))?;
        let fresh = serde_json::json!({"prompt_tokens": 120, "base_count": 1});
        store.persist_usage_anchor(&id, Some(&fresh), Some(("provider-a", "model-a")))?;

        assert_eq!(store.session_usage_anchor(&id)?, Some(fresh));
        let repriced = serde_json::json!({"prompt_tokens": 80, "base_count": 1});
        store.persist_usage_anchor(&id, Some(&repriced), None)?;
        let metadata = store
            .get_session(&id)?
            .ok_or_else(|| HermesError::NotFound(id.0.clone()))?;
        assert_eq!(metadata.provider, "provider-a");
        assert_eq!(metadata.model, "model-a");
        assert_eq!(store.session_usage_anchor(&id)?, Some(repriced));

        store.persist_usage_anchor(
            &id,
            Some(&serde_json::json!({"prompt_tokens": 40})),
            Some(("provider-b", "model-b")),
        )?;
        let metadata = store
            .get_session(&id)?
            .ok_or_else(|| HermesError::NotFound(id.0.clone()))?;
        assert_eq!(metadata.provider, "provider-b");
        assert_eq!(metadata.model, "model-b");
        store.persist_usage_anchor(&id, None, None)?;
        let metadata = store
            .get_session(&id)?
            .ok_or_else(|| HermesError::NotFound(id.0.clone()))?;
        assert_eq!(metadata.provider, "provider-b");
        assert_eq!(metadata.model, "model-b");
        assert_eq!(store.session_usage_anchor(&id)?, None);
        Ok(())
    }

    #[test]
    fn malformed_usage_anchor_json_is_a_storage_error() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let id = SessionId("usage-anchor-malformed".to_owned());
        store.create_session(&session(&id.0, None))?;
        store
            .with_writer_locked_for_test(|connection| {
                connection.execute(
                    "UPDATE sessions SET usage_anchor = ?2 WHERE id = ?1",
                    params![id.as_str(), "{not-json"],
                )
            })?
            .storage()?;

        assert!(matches!(
            store.session_usage_anchor(&id),
            Err(HermesError::Storage(message)) if message.contains("malformed JSON")
        ));
        Ok(())
    }

    #[test]
    fn compression_cas_ignores_transient_display_kind() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-cas-display-kind".to_owned());
        let timestamp = OffsetDateTime::UNIX_EPOCH;
        let session = SessionMetadata {
            id: session_id.clone(),
            title: "Compression CAS".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: timestamp,
            updated_at: timestamp,
            turn_started_at: None,
        };
        store.create_session(&session)?;
        store.append_message(&session_id, &Message::user("prompt"))?;
        store.append_message(&session_id, &Message::assistant("reply", None, Vec::new()))?;
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored.len(), 2);

        let mut tagged = stored.clone();
        tagged[0].display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        let replacement = vec![Message::user("summary")];

        let mut content_mismatch = tagged.clone();
        content_mismatch[0].content.push_str(" changed");
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &content_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        let mut role_mismatch = tagged.clone();
        role_mismatch[0].role = Role::Assistant;
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &role_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        let mut timestamp_mismatch = tagged.clone();
        timestamp_mismatch[0].created_at += TimeDuration::NANOSECOND;
        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &timestamp_mismatch,
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        assert!(!store.replace_messages_compressed_if_unchanged(
            &session_id,
            &tagged[..1],
            &replacement,
            "summary",
        )?);
        assert_eq!(store.load_messages(&session_id)?, stored);

        assert!(store.replace_messages_compressed_if_unchanged(
            &session_id,
            &tagged,
            &replacement,
            "summary",
        )?);
        Ok(())
    }

    /// Backdate this session's compression lock row past its expiry, the state
    /// a refresher that died without releasing leaves behind.
    #[allow(clippy::expect_used)]
    fn expire_compression_lock(store: &StateStore, session_id: &SessionId) {
        let connection = store.lock().expect("test store lock");
        connection
            .execute(
                "UPDATE session_compression_locks SET expires_at = 0 WHERE session_id = ?1",
                params![session_id.as_str()],
            )
            .expect("backdate compression lock");
    }

    /// Live transcript bodies as `(role, content)` pairs in transcript order.
    #[allow(clippy::expect_used)]
    fn live_bodies(store: &StateStore, session_id: &SessionId) -> Vec<(String, String)> {
        let connection = store.lock().expect("test store lock");
        let mut statement = connection
            .prepare("SELECT role, content FROM messages WHERE session_id = ?1 ORDER BY seq, id")
            .expect("prepare live transcript query");
        let rows = statement
            .query_map(params![session_id.as_str()], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .expect("query live transcript");
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .expect("live transcript rows")
    }

    #[test]
    fn compression_lock_acquire_read_refresh_release_lifecycle() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lock-lifecycle".to_owned());
        store.create_session(&session("compression-lock-lifecycle", None))?;
        assert_eq!(store.compression_lock_holder(&session_id)?, None);
        assert!(store.try_acquire_compression_lock(
            &session_id,
            "attempt-a",
            DEFAULT_COMPRESSION_LOCK_TTL_SECS,
        )?);
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-a")
        );
        // A second attempt cannot take a live lease, and the read keeps
        // naming the owner.
        assert!(!store.try_acquire_compression_lock(&session_id, "attempt-b", 60)?);
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-a")
        );
        store.refresh_compression_lock(&session_id, "attempt-a", 60)?;
        // A stranger cannot extend the owner's live lease.
        assert!(matches!(
            store.refresh_compression_lock(&session_id, "attempt-b", 60),
            Err(HermesError::Conflict(_))
        ));
        // Only the owner releases; a stranger's release changes nothing.
        assert!(!store.release_compression_lock(&session_id, "attempt-b")?);
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-a")
        );
        assert!(store.release_compression_lock(&session_id, "attempt-a")?);
        assert_eq!(store.compression_lock_holder(&session_id)?, None);
        assert!(matches!(
            store.refresh_compression_lock(&session_id, "attempt-a", 60),
            Err(HermesError::Conflict(_))
        ));
        assert!(matches!(
            store.refresh_compression_lock(&session_id, "", 60),
            Err(HermesError::Validation(_))
        ));
        Ok(())
    }

    #[test]
    fn expired_compression_lock_reads_clear_and_is_reclaimed_by_ttl() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lock-expiry".to_owned());
        store.create_session(&session("compression-lock-expiry", None))?;
        assert!(store.try_acquire_compression_lock(&session_id, "attempt-a", 60)?);
        // A refresher that died without releasing leaves the row expired.
        expire_compression_lock(&store, &session_id);
        assert_eq!(store.compression_lock_holder(&session_id)?, None);
        // The expired row is a stale lease a successor reclaims by TTL.
        assert!(store.try_acquire_compression_lock(&session_id, "attempt-b", 60)?);
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-b")
        );
        // The displaced holder can neither refresh its lost row back nor
        // release the successor's.
        assert!(matches!(
            store.refresh_compression_lock(&session_id, "attempt-a", 60),
            Err(HermesError::Conflict(_))
        ));
        assert!(!store.release_compression_lock(&session_id, "attempt-a")?);
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-b")
        );
        Ok(())
    }

    #[test]
    fn expired_compression_lease_is_never_revived_by_refresh_or_commit() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lock-no-revival".to_owned());
        store.create_session(&session("compression-lock-no-revival", None))?;
        store.append_message(&session_id, &Message::user("m0"))?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "stalled-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);

        // The refresher stalls past its TTL before any successor reclaims the
        // row, and readers already observe the session as clear.
        expire_compression_lock(&store, &session_id);
        assert_eq!(store.compression_lock_holder(&session_id)?, None);

        // The stalled holder's refresh is refused and leaves the row expired.
        assert!(matches!(
            store.refresh_compression_lock(&session_id, holder, 60),
            Err(HermesError::Conflict(_))
        ));
        let expires_at: i64 = {
            let connection = store.lock()?;
            connection
                .query_row(
                    "SELECT expires_at FROM session_compression_locks WHERE session_id = ?1",
                    params![session_id.as_str()],
                    |row| row.get(0),
                )
                .storage()?
        };
        assert_eq!(expires_at, 0);
        assert_eq!(store.compression_lock_holder(&session_id)?, None);

        // Its commit is refused too, so the transcript readers loaded stands.
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(
            live_bodies(&store, &session_id),
            vec![("user".to_owned(), "m0".to_owned())]
        );
        assert_eq!(store.list_compressions(&session_id)?.len(), 0);

        // A fresh attempt reclaims the expired row; only it may now commit.
        assert!(store.try_acquire_compression_lock(&session_id, "successor", 60)?);
        store.refresh_compression_lock(&session_id, "successor", 60)?;
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[],
            watermark,
            "successor",
            "committed",
        )?;
        assert_eq!(outcome.archived_rows, 1);
        assert_eq!(store.list_compressions(&session_id)?.len(), 1);
        Ok(())
    }

    #[test]
    fn compression_lock_rejects_empty_and_oversized_holders() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lock-validation".to_owned());
        store.create_session(&session("compression-lock-validation", None))?;
        assert!(!store.try_acquire_compression_lock(&session_id, "", 60)?);
        assert!(matches!(
            store.try_acquire_compression_lock(
                &session_id,
                &"h".repeat(MAX_COMPRESSION_LOCK_HOLDER_BYTES + 1),
                60
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.compression_lock_holder(&session_id)?, None);
        Ok(())
    }

    #[test]
    fn compression_lock_rejects_zero_ttl_without_inserting_an_expired_row() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lock-zero-ttl".to_owned());
        store.create_session(&session("compression-lock-zero-ttl", None))?;
        // A zero TTL acquires nothing: an already-expired row that reports
        // success would hold no fence and mislead the holder.
        assert!(!store.try_acquire_compression_lock(&session_id, "attempt-a", 0)?);
        assert_eq!(store.compression_lock_holder(&session_id)?, None);
        // A live lease is refused a zero-TTL refresh without being touched.
        assert!(store.try_acquire_compression_lock(&session_id, "attempt-a", 60)?);
        assert!(matches!(
            store.refresh_compression_lock(&session_id, "attempt-a", 0),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(
            store.compression_lock_holder(&session_id)?.as_deref(),
            Some("attempt-a")
        );
        // The untouched lease still refreshes and commits normally.
        store.refresh_compression_lock(&session_id, "attempt-a", 60)?;
        Ok(())
    }

    #[test]
    fn compression_lease_verification_requires_a_live_expiry() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("compression-lease-liveness".to_owned());
        store.create_session(&session("compression-lease-liveness", None))?;
        assert!(store.try_acquire_compression_lock(&session_id, "attempt-a", 60)?);
        let mut connection = store.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .storage()?;
        // A live lease owned by the verifying holder passes.
        assert!(verify_compression_lease(&transaction, &session_id, "attempt-a").is_ok());
        // A foreign holder is refused even while the lease is live.
        assert!(verify_compression_lease(&transaction, &session_id, "attempt-b").is_err());
        // An expired row is refused even for its own holder: the pre-commit
        // re-verification fails closed for a transaction that outlived its
        // lease.
        transaction
            .execute(
                "UPDATE session_compression_locks SET expires_at = 0 WHERE session_id = ?1",
                params![session_id.as_str()],
            )
            .storage()?;
        assert!(verify_compression_lease(&transaction, &session_id, "attempt-a").is_err());
        transaction.commit().storage()?;
        Ok(())
    }

    #[test]
    fn leased_replace_fails_closed_when_the_lease_is_lost() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("leased-cas-fail-closed".to_owned());
        store.create_session(&session("leased-cas-fail-closed", None))?;
        store.append_message(&session_id, &Message::user("m0"))?;
        let snapshot = store.load_messages(&session_id)?;
        let replacement = vec![Message::assistant("summary", None, Vec::new())];

        // No lease at all: the leased commit refuses and changes nothing.
        assert!(!store.replace_messages_compressed_if_unchanged_leased(
            &session_id,
            &snapshot,
            &replacement,
            "summary",
            "attempt-a",
        )?);
        assert_eq!(store.load_messages(&session_id)?, snapshot);
        assert_eq!(store.list_compressions(&session_id)?.len(), 0);

        // A live lease owned by the committing attempt commits.
        assert!(store.try_acquire_compression_lock(&session_id, "attempt-a", 60)?);
        assert!(store.replace_messages_compressed_if_unchanged_leased(
            &session_id,
            &snapshot,
            &replacement,
            "summary",
            "attempt-a",
        )?);
        assert_eq!(store.load_messages(&session_id)?, replacement);
        assert_eq!(store.list_compressions(&session_id)?.len(), 1);

        // An expired lease is refused even when the transcript still matches:
        // the transaction rolls back instead of committing stale history.
        store.append_message(&session_id, &Message::user("m1"))?;
        let snapshot = store.load_messages(&session_id)?;
        let replacement = vec![Message::assistant("summary-2", None, Vec::new())];
        expire_compression_lock(&store, &session_id);
        assert!(!store.replace_messages_compressed_if_unchanged_leased(
            &session_id,
            &snapshot,
            &replacement,
            "summary-2",
            "attempt-a",
        )?);
        assert_eq!(store.load_messages(&session_id)?, snapshot);
        assert_eq!(store.list_compressions(&session_id)?.len(), 1);
        Ok(())
    }

    #[test]
    fn in_place_compaction_keeps_matching_concurrent_appends_outside_coverage() -> HermesResult<()>
    {
        for retained_carries_prompt in [true, false] {
            let store = StateStore::open_in_memory()?;
            let session_id = SessionId("in-place-concurrent-append".to_owned());
            store.create_session(&session("in-place-concurrent-append", None))?;
            for index in 0..20 {
                let message = if index % 2 == 0 {
                    Message::user(format!("m{index}"))
                } else {
                    Message::assistant(format!("m{index}"), None, Vec::new())
                };
                store.append_message(&session_id, &message)?;
            }
            let watermark = store.active_transcript_watermark(&session_id)?;
            // The compressor loads the transcript and this turn's own prompt
            // joins it unpersisted; another surface appends the same text
            // while the summary runs, after the watermark was captured.
            let prompt = "please continue";
            store.append_message(&session_id, &Message::user(prompt))?;
            let appended_row_id = store.active_transcript_watermark(&session_id)?;

            // The compressor's carried tail may or may not hold this turn's
            // own prompt; the concurrent append must survive either way.
            let retained: Vec<Message> = if retained_carries_prompt {
                vec![Message::user(prompt)]
            } else {
                Vec::new()
            };
            let summary = vec![Message::assistant("summary", None, Vec::new())];

            let holder = "in-place-attempt";
            assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
            let outcome = store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &retained,
                watermark,
                holder,
                "in-place summary",
            )?;

            let live = live_bodies(&store, &session_id);
            // The concurrent append stays live as the transcript's tail no
            // matter what the retained carry holds: equal text is not the
            // same occurrence, so the carry never claims it.
            let prompt_rows = live
                .iter()
                .filter(|(role, content)| *role == "user" && content == prompt)
                .count();
            assert_eq!(prompt_rows, if retained_carries_prompt { 2 } else { 1 });
            assert_eq!(outcome.concurrent_tail_rows, 1);
            assert_eq!(
                live.first().map(|(role, _)| role.as_str()),
                Some("assistant")
            );
            // The appended row is untouched, not cloned or replaced.
            let connection = store.lock()?;
            let appended: (i64, String) = connection
                .query_row(
                    "SELECT id, content FROM messages WHERE id = ?1",
                    params![appended_row_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .storage()?;
            drop(connection);
            assert_eq!(appended, (appended_row_id, prompt.to_owned()));
        }
        Ok(())
    }

    #[test]
    fn in_place_compaction_claims_covered_rows_and_archives_the_rest() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-claims".to_owned());
        store.create_session(&session("in-place-claims", None))?;
        let mut persisted_tail = Vec::new();
        // The first row was persisted without a durable identity, the way a
        // legacy import preserves a source row verbatim.
        let mut first = Message::user("m0");
        first.uid = None;
        store.append_imported_messages(
            &session_id,
            std::slice::from_ref(&first),
            OffsetDateTime::now_utc(),
        )?;
        persisted_tail.push(first);
        for index in 1..6 {
            let mut message = if index % 2 == 0 {
                Message::user(format!("m{index}"))
            } else {
                Message::assistant(format!("m{index}"), None, Vec::new())
            };
            message.uid = Some(format!("uid-{index}"));
            store.append_message(&session_id, &message)?;
            persisted_tail.push(message);
        }
        let watermark = store.active_transcript_watermark(&session_id)?;

        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        // The last two persisted occurrences are kept as the retained tail;
        // the compressor rewrote the final one, and an unpersisted prompt
        // repeats the text of the uid-less first row exactly once.
        let mut rewritten = persisted_tail[5].clone();
        rewritten.content = "m5 rewritten".to_owned();
        let mut unpersisted = Message::user("m0");
        unpersisted.uid = None;
        let retained = vec![persisted_tail[4].clone(), rewritten, unpersisted];
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &retained,
            watermark,
            holder,
            "in-place summary",
        )?;
        assert_eq!(outcome.claimed_rows, 3);
        assert_eq!(outcome.archived_rows, 3);
        assert_eq!(outcome.inserted_rows, 1);
        assert_eq!(outcome.concurrent_tail_rows, 0);
        assert_eq!(
            live_bodies(&store, &session_id),
            vec![
                ("assistant".to_owned(), "summary".to_owned()),
                ("user".to_owned(), "m4".to_owned()),
                ("assistant".to_owned(), "m5 rewritten".to_owned()),
                ("user".to_owned(), "m0".to_owned()),
            ]
        );
        // The claimed rows keep their durable identities.
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored[1].uid.as_deref(), Some("uid-4"));
        assert_eq!(stored[2].uid.as_deref(), Some("uid-5"));
        assert_eq!(
            store.list_compressions(&session_id)?.len(),
            1,
            "the in-place commit records one audit row"
        );
        Ok(())
    }

    #[test]
    fn ambiguous_unpersisted_carry_claims_nothing() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-ambiguous".to_owned());
        store.create_session(&session("in-place-ambiguous", None))?;
        store.append_message(&session_id, &Message::user("same text"))?;
        store.append_message(&session_id, &Message::assistant("reply", None, Vec::new()))?;
        store.append_message(&session_id, &Message::user("same text"))?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let mut carry = Message::user("same text");
        carry.uid = None;
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[carry],
            watermark,
            holder,
            "in-place summary",
        )?;
        // Two covered rows replay the carry's text, so none is claimed and
        // the copy is inserted instead of guessing an occurrence.
        assert_eq!(outcome.claimed_rows, 0);
        assert_eq!(outcome.inserted_rows, 2);
        assert_eq!(outcome.archived_rows, 3);
        assert_eq!(live_bodies(&store, &session_id).len(), 2);
        assert_eq!(
            store
                .load_messages(&session_id)?
                .iter()
                .filter(|message| message.content == "same text")
                .count(),
            1
        );
        Ok(())
    }

    #[test]
    fn in_place_compaction_writes_the_prompt_in_its_own_transaction() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-prompt-transaction".to_owned());
        store.create_session(&session("in-place-prompt-transaction", None))?;
        store.append_message(&session_id, &Message::system("OLD"))?;
        store.append_message(&session_id, &Message::user("old question"))?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let summary = vec![
            Message::system("NEW"),
            Message::assistant("summary", None, Vec::new()),
        ];
        expire_compression_lock(&store, &session_id);
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "in-place summary",
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.load_messages(&session_id)?[0].content, "OLD");

        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[],
            watermark,
            holder,
            "in-place summary",
        )?;
        assert_eq!(store.load_messages(&session_id)?[0].content, "NEW");
        Ok(())
    }

    #[test]
    fn equal_anonymous_same_second_prompts_pair_in_first_free_order() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-equal-same-second".to_owned());
        store.create_session(&session("in-place-equal-same-second", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_000_000);
        let mut first = Message::user("same question");
        first.created_at = stamp;
        let mut second = Message::user("same question");
        second.created_at = stamp;
        // The two equal prompts are anonymous legacy rows, the way an import
        // preserves them verbatim.
        store.append_imported_messages(&session_id, &[first, second], OffsetDateTime::now_utc())?;
        let original_ids: Vec<i64> = {
            let connection = store.lock()?;
            let mut statement = connection
                .prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY seq, id")
                .storage()?;
            statement
                .query_map(params![session_id.as_str()], |row| row.get::<_, i64>(0))
                .storage()?
                .collect::<rusqlite::Result<Vec<_>>>()
                .storage()?
        };
        let watermark = store.active_transcript_watermark(&session_id)?;
        let mut retained_first = Message::user("same question");
        retained_first.created_at = stamp;
        let mut retained_second = Message::user("same question");
        retained_second.created_at = stamp;
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[retained_first, retained_second],
            watermark,
            holder,
            "in-place summary",
        )?;
        assert_eq!(outcome.claimed_rows, 2);
        assert_eq!(outcome.archived_rows, 0);
        assert_eq!(outcome.inserted_rows, 1);
        let stored: Vec<(i64, String)> = {
            let connection = store.lock()?;
            let mut statement = connection
                .prepare("SELECT id, content FROM messages WHERE session_id = ?1 ORDER BY seq, id")
                .storage()?;
            statement
                .query_map(params![session_id.as_str()], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })
                .storage()?
                .collect::<rusqlite::Result<Vec<_>>>()
                .storage()?
        };
        assert_eq!(stored.len(), 3);
        assert_eq!(stored[0].1, "summary");
        assert_eq!(stored[1], (original_ids[0], "same question".to_owned()));
        assert_eq!(stored[2], (original_ids[1], "same question".to_owned()));
        Ok(())
    }

    #[test]
    fn a_uid_carry_is_reserved_before_an_anonymous_lookalike() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-carried-priority".to_owned());
        store.create_session(&session("in-place-carried-priority", None))?;
        let legacy_row_id = store.append_message(&session_id, &Message::user("same"))?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE messages SET message_uid = NULL WHERE id = ?1",
                    params![legacy_row_id],
                )
                .storage()?;
        }
        let mut carried = Message::user("same");
        carried.uid = Some("carried".to_owned());
        store.append_message(&session_id, &carried)?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let anonymous = Message::user("same");
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[anonymous, carried],
            watermark,
            holder,
            "in-place summary",
        )?;
        assert_eq!(outcome.claimed_rows, 2);
        assert_eq!(outcome.archived_rows, 0);
        assert_eq!(outcome.inserted_rows, 1);
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored.len(), 3);
        assert_eq!(stored[2].uid.as_deref(), Some("carried"));
        Ok(())
    }

    #[test]
    fn retry_after_a_compaction_never_brings_the_old_question_back() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-after-compaction".to_owned());
        store.create_session(&session("retry-after-compaction", None))?;
        store.append_message(&session_id, &Message::user("old question"))?;
        store.append_message(
            &session_id,
            &Message::assistant("old answer", None, Vec::new()),
        )?;
        store.replace_messages_compressed(
            &session_id,
            &[
                Message::assistant("summary of the older exchange", None, Vec::new()),
                Message::user("recent question"),
                Message::assistant("recent answer", None, Vec::new()),
            ],
            "replaced the older exchange",
        )?;
        store.append_message(&session_id, &Message::user("current question"))?;
        store.append_message(
            &session_id,
            &Message::assistant("current answer", None, Vec::new()),
        )?;

        let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
            return Err(HermesError::Storage(
                "retry target was not found".to_owned(),
            ));
        };
        assert_eq!(takeback.prompt, "current question");
        assert_eq!(takeback.removed_rows, 2);
        let stored = store.load_messages(&session_id)?;
        assert!(
            stored
                .iter()
                .all(|message| message.content != "old question"),
            "a compaction-replaced question stays archived, never visible again"
        );
        assert!(
            stored
                .iter()
                .all(|message| message.content != "current question")
        );
        assert!(
            stored
                .iter()
                .any(|message| message.content == "recent question")
        );
        Ok(())
    }

    #[test]
    fn retry_keeps_the_first_of_two_equal_same_second_prompts() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-same-second".to_owned());
        store.create_session(&session("retry-same-second", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_000_000);
        let mut first = Message::user("same question");
        first.created_at = stamp;
        first.uid = Some("first".to_owned());
        store.append_message(&session_id, &first)?;
        store.append_message(
            &session_id,
            &Message::assistant("first answer", None, Vec::new()),
        )?;
        let mut second = Message::user("same question");
        second.created_at = stamp;
        second.uid = Some("second".to_owned());
        store.append_message(&session_id, &second)?;
        store.append_message(
            &session_id,
            &Message::assistant("second answer", None, Vec::new()),
        )?;

        let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
            return Err(HermesError::Storage(
                "retry target was not found".to_owned(),
            ));
        };
        assert_eq!(takeback.prompt, "same question");
        assert_eq!(takeback.prompt_uid.as_deref(), Some("second"));
        let stored = store.load_messages(&session_id)?;
        assert_eq!(
            stored
                .iter()
                .filter(|message| message.content == "same question")
                .count(),
            1
        );
        assert_eq!(stored[0].uid.as_deref(), Some("first"));
        assert!(
            stored
                .iter()
                .any(|message| message.content == "first answer")
        );
        assert!(
            stored
                .iter()
                .all(|message| message.content != "second answer")
        );
        Ok(())
    }

    #[test]
    fn retry_ignores_a_trailing_steering_correction() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-steer-target".to_owned());
        store.create_session(&session("retry-steer-target", None))?;
        store.append_message(&session_id, &Message::user("real question"))?;
        store.append_message(&session_id, &Message::assistant("answer", None, Vec::new()))?;
        let mut steer = Message::user("correction");
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        store.append_message(&session_id, &steer)?;

        let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
            return Err(HermesError::Storage(
                "retry target was not found".to_owned(),
            ));
        };
        assert_eq!(takeback.prompt, "real question");
        assert_eq!(store.load_messages(&session_id)?.len(), 0);
        Ok(())
    }

    #[test]
    fn retry_scan_bounds_are_enforced_without_removing_anything() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-scan-bounds".to_owned());
        store.create_session(&session("retry-scan-bounds", None))?;
        store.append_message(&session_id, &Message::user("first question"))?;
        store.append_message(
            &session_id,
            &Message::assistant("first answer", None, Vec::new()),
        )?;
        store.append_message(&session_id, &Message::user("target question"))?;
        for index in 0..3 {
            store.append_message(
                &session_id,
                &Message::assistant(format!("trailing row {index}"), None, Vec::new()),
            )?;
        }

        // A scan budget smaller than the non-retryable rows burying the
        // target refuses the takeback instead of walking the whole
        // transcript, and nothing is removed by the refusal.
        assert!(matches!(
            store.retry_last_user_turn_bounded(&session_id, 2),
            Err(HermesError::Storage(_))
        ));
        assert_eq!(store.load_messages(&session_id)?.len(), 6);

        // A budget that covers the reverse scan finds the newest retryable
        // row and removes exactly the rows at or after it.
        let Some(takeback) = store.retry_last_user_turn_bounded(&session_id, 16)? else {
            return Err(HermesError::Storage(
                "retry target was not found".to_owned(),
            ));
        };
        assert_eq!(takeback.prompt, "target question");
        assert_eq!(takeback.removed_rows, 4);
        assert_eq!(takeback.keep_through_seq, 2);
        let stored = store.load_messages(&session_id)?;
        let contents: Vec<&str> = stored
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, vec!["first question", "first answer"]);
        Ok(())
    }

    #[test]
    fn display_history_hides_removed_lookalikes_and_machinery() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-removed".to_owned());
        store.create_session(&session("display-removed", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_000_000);
        let mut question = Message::user("tell me the answer");
        question.created_at = stamp;
        question.uid = Some("question-uid".to_owned());
        store.append_message(&session_id, &question)?;
        let mut notice = Message::assistant("process finished", None, Vec::new());
        notice.display_kind = Some(INTERNAL_NOTIFICATION_DISPLAY_KIND.to_owned());
        store.append_message(&session_id, &notice)?;
        store.append_message(&session_id, &Message::assistant("answer", None, Vec::new()))?;

        // The takeback removes the exchange and tombstones its identities.
        let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
            return Err(HermesError::Storage(
                "retry target was not found".to_owned(),
            ));
        };
        assert_eq!(takeback.prompt, "tell me the answer");

        // A re-send under the taken-back identity is the newest copy, so it
        // shows; machinery rows never take a display slot.
        let mut resend = Message::user("tell me the answer");
        resend.created_at = stamp;
        resend.uid = takeback.prompt_uid.clone();
        store.append_message(&session_id, &resend)?;
        store.append_message(
            &session_id,
            &Message::assistant("fresh answer", None, Vec::new()),
        )?;

        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["tell me the answer", "fresh answer"],
            "the re-sent prompt shows, while machinery and taken-back rows stay hidden"
        );
        assert!(!page.has_more);
        Ok(())
    }

    #[test]
    fn display_history_hides_rows_marked_model_only_in_display_metadata() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-model-only-metadata".to_owned());
        store.create_session(&session("display-model-only-metadata", None))?;
        store.append_message(&session_id, &Message::user("tell me the plan"))?;
        store.append_message(
            &session_id,
            &Message::assistant("here is the plan", None, Vec::new()),
        )?;
        // A restatement row marks itself model-only through its display
        // metadata, the same way the compaction restatement writes it.
        let mut restatement = Message::user("restated in-flight ask");
        restatement.display_metadata = Some(serde_json::Map::from_iter([(
            "model_only".to_owned(),
            serde_json::Value::Bool(true),
        )]));
        store.append_message(&session_id, &restatement)?;

        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["tell me the plan", "here is the plan"],
            "a row whose display metadata marks it model-only never takes a display slot"
        );
        assert!(!page.has_more);
        Ok(())
    }

    #[test]
    fn oversized_display_metadata_is_refused_before_deserialization() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("oversized-metadata".to_owned());
        store.create_session(&session("oversized-metadata", None))?;
        // Every public write path now refuses a serialization beyond this
        // gate before its row lands, so an oversized blob can only reach the
        // database by bypassing those paths entirely. The fixture inserts it
        // directly, the way a corrupted or hostile legacy row would.
        let oversized_metadata = format!(
            "{{\"payload\":\"{}\"}}",
            "x".repeat(MAX_DISPLAY_METADATA_BYTES + 1)
        );
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "INSERT INTO messages(
                        session_id, seq, role, content, created_at, display_metadata
                    ) VALUES (?1, 1, 'user', 'oversized metadata', ?2, ?3)",
                    params![
                        session_id.as_str(),
                        encode_time(OffsetDateTime::now_utc()),
                        oversized_metadata,
                    ],
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }

        assert!(matches!(
            store.load_display_history_page_bounded(
                &session_id,
                None,
                0,
                16,
                8 * 1024 * 1024
            ),
            Err(HermesError::Storage(message))
                if message.contains("exceeds the maximum supported length")
        ));

        // A bounded metadata value on another row still loads.
        let bounded_session = SessionId("bounded-metadata".to_owned());
        store.create_session(&session("bounded-metadata", None))?;
        let mut bounded = Message::user("bounded metadata");
        bounded.display_metadata = Some(serde_json::Map::from_iter([(
            "payload".to_owned(),
            serde_json::Value::String("x".repeat(1024)),
        )]));
        store.append_message(&bounded_session, &bounded)?;
        let page =
            store.load_display_history_page_bounded(&bounded_session, None, 0, 16, 1024 * 1024)?;
        assert_eq!(page.messages.len(), 1);
        assert_eq!(page.messages[0].content, "bounded metadata");
        Ok(())
    }

    #[test]
    fn display_metadata_writes_refuse_serializations_the_reader_would_reject() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("metadata-write-gate".to_owned());
        store.create_session(&session("metadata-write-gate", None))?;

        // Valid bounded metadata round-trips through the public write path
        // and comes back unchanged.
        let mut valid = Message::user("bounded metadata");
        valid.display_metadata = Some(serde_json::Map::from_iter([(
            "payload".to_owned(),
            serde_json::Value::String("x".repeat(1024)),
        )]));
        store.append_message(&session_id, &valid)?;

        // Every raw key byte becomes two serialized bytes, so a quote-heavy
        // key of half the reader limit plus a margin crosses the gate once
        // escaped, while its raw length stays far inside the approximate
        // message budget that counts unescaped lengths. The write must be
        // refused with the reader's own error class.
        let mut escaped = Message::user("escaped metadata key");
        let mut quote_metadata = serde_json::Map::new();
        quote_metadata.insert(
            "\"".repeat((MAX_DISPLAY_METADATA_BYTES / 2) + 200_000),
            serde_json::Value::Bool(true),
        );
        escaped.display_metadata = Some(quote_metadata);
        let refused = store.append_message(&session_id, &escaped);
        assert!(
            matches!(&refused, Err(HermesError::Storage(message))
                if message.contains("exceeds the maximum supported length")),
            "the exact serialized limit must refuse the write, got {refused:?}"
        );

        // The per-entry JSON structure adds bytes the approximate count never
        // sees, so enough small entries cross the serialized limit while
        // their raw key and value lengths stay inside the approximate message
        // budget.
        let mut many = Message::user("many metadata entries");
        let mut many_entries = serde_json::Map::new();
        let many_value = serde_json::Value::String("v".repeat(100));
        for index in 0..307_000 {
            many_entries.insert(format!("k{index:06}"), many_value.clone());
        }
        many.display_metadata = Some(many_entries);
        let refused = store.append_message(&session_id, &many);
        assert!(
            matches!(&refused, Err(HermesError::Storage(message))
                if message.contains("exceeds the maximum supported length")),
            "the many-entry serialization must be refused too, got {refused:?}"
        );

        // Neither refusal left a row behind: the session still reads back
        // through the reader gate, which would itself fail on any stranded
        // oversized blob, and the one accepted row round-trips cleanly.
        let messages = store.load_messages(&session_id)?;
        assert_eq!(messages.len(), 1, "no refused write may leave a row behind");
        assert_eq!(messages[0].content, "bounded metadata");
        assert_eq!(messages[0].display_metadata, valid.display_metadata);
        Ok(())
    }

    #[test]
    fn bounded_absorbed_uids_dedupes_and_drops_empty_and_oversized_entries() {
        let oversized = "x".repeat(MAX_ABSORBED_MESSAGE_UID_BYTES + 1);
        let bounded = bounded_absorbed_uids(vec![
            "first".to_owned(),
            String::new(),
            "first".to_owned(),
            oversized,
            "second".to_owned(),
        ]);
        assert_eq!(
            bounded,
            vec!["first".to_owned(), "second".to_owned()],
            "first-seen order is preserved, duplicates, empty, and oversized entries drop"
        );
    }

    #[test]
    fn bounded_absorbed_uids_caps_the_list_at_the_per_row_maximum() {
        let many: Vec<String> = (0..MAX_ABSORBED_MESSAGE_UIDS_PER_ROW + 256)
            .map(|index| format!("uid-{index:05}"))
            .collect();
        let bounded = bounded_absorbed_uids(many);
        assert_eq!(bounded.len(), MAX_ABSORBED_MESSAGE_UIDS_PER_ROW);
        assert_eq!(bounded.first().map(String::as_str), Some("uid-00000"));
        let last_uid = format!("uid-{:05}", MAX_ABSORBED_MESSAGE_UIDS_PER_ROW - 1);
        assert_eq!(
            bounded.last().map(String::as_str),
            Some(last_uid.as_str()),
            "entries beyond the per-row cap are dropped"
        );
    }

    /// Build a session whose display read resolves a taken-back victim
    /// identity against a carrier row: the victim and a filler row are live,
    /// a tombstone ordered after the victim tombstones its uid, and the
    /// carrier carries the given display metadata. The carrier only revives
    /// the victim when its absorbed-uid claim is honored.
    fn absorbed_carrier_session(
        store: &StateStore,
        name: &str,
        carrier_metadata: serde_json::Map<String, serde_json::Value>,
    ) -> HermesResult<SessionId> {
        let session_id = SessionId(name.to_owned());
        store.create_session(&session(name, None))?;
        let mut victim = Message::user("victim part");
        victim.uid = Some("victim-uid".to_owned());
        store.append_message(&session_id, &victim)?;
        let mut filler = Message::assistant("filler", None, Vec::new());
        filler.uid = Some("filler-uid".to_owned());
        store.append_message(&session_id, &filler)?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "INSERT INTO removed_message_identities (
                        session_id, identity, row_id, message_uid, takeback_seq, role,
                        content_sha256, tool_call_id, tool_name, tool_calls_sha256,
                        created_at, removed_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, 'user', NULL, NULL, NULL, NULL, NULL, ?6)",
                    params![
                        session_id.as_str(),
                        "tombstone-victim",
                        2_i64,
                        "victim-uid",
                        1_i64,
                        1_000_i64,
                    ],
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        let mut carrier = Message::user("merged carrier");
        carrier.uid = Some("carrier-uid".to_owned());
        carrier.display_metadata = Some(carrier_metadata);
        store.append_message(&session_id, &carrier)?;
        Ok(session_id)
    }

    fn summary_carrier_metadata(
        absorbed: Vec<serde_json::Value>,
    ) -> serde_json::Map<String, serde_json::Value> {
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            hermes_core::COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
            serde_json::Value::Bool(true),
        );
        metadata.insert(
            "_absorbed_message_uids".to_owned(),
            serde_json::Value::Array(absorbed),
        );
        metadata
    }

    #[test]
    fn display_history_honors_absorbed_uids_on_summary_carriers() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let metadata =
            summary_carrier_metadata(vec![serde_json::Value::String("victim-uid".to_owned())]);
        let session_id = absorbed_carrier_session(&store, "absorbed-honored", metadata)?;
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["victim part", "filler", "merged carrier"],
            "the summary carrier's absorbed claim revives the victim copy"
        );
        Ok(())
    }

    #[test]
    fn display_history_ignores_absorbed_uids_on_non_summary_rows() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            "_absorbed_message_uids".to_owned(),
            serde_json::Value::Array(vec![serde_json::Value::String("victim-uid".to_owned())]),
        );
        let session_id = absorbed_carrier_session(&store, "absorbed-non-summary", metadata)?;
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["filler", "merged carrier"],
            "a row without the compressed-summary marker never speaks for absorbed identities"
        );
        Ok(())
    }

    #[test]
    fn display_history_ignores_absorbed_uids_on_rows_without_a_uid() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let metadata =
            summary_carrier_metadata(vec![serde_json::Value::String("victim-uid".to_owned())]);
        let session_id = SessionId("absorbed-no-uid".to_owned());
        store.create_session(&session("absorbed-no-uid", None))?;
        {
            // Fixture rows before the carrier: the victim, a filler row, and
            // the victim's removal tombstone.
            let mut victim = Message::user("victim part");
            victim.uid = Some("victim-uid".to_owned());
            store.append_message(&session_id, &victim)?;
            let mut filler = Message::assistant("filler", None, Vec::new());
            filler.uid = Some("filler-uid".to_owned());
            store.append_message(&session_id, &filler)?;
            let connection = store.lock()?;
            connection
                .execute(
                    "INSERT INTO removed_message_identities (
                        session_id, identity, row_id, message_uid, takeback_seq, role,
                        content_sha256, tool_call_id, tool_name, tool_calls_sha256,
                        created_at, removed_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, 'user', NULL, NULL, NULL, NULL, NULL, ?6)",
                    params![
                        session_id.as_str(),
                        "tombstone-victim",
                        2_i64,
                        "victim-uid",
                        1_i64,
                        1_000_i64,
                    ],
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        // A summary marker without a durable uid carries no absorbed claim.
        let mut carrier = Message::user("merged carrier");
        carrier.uid = Some(String::new());
        carrier.display_metadata = Some(metadata);
        store.append_message(&session_id, &carrier)?;

        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["filler", "merged carrier"],
            "a summary row without a durable uid never speaks for absorbed identities"
        );
        Ok(())
    }

    #[test]
    fn display_history_caps_excessive_absorbed_uids_per_row() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        // The filler entries push "victim-uid" past the per-row cap.
        let absorbed: Vec<serde_json::Value> = (0..MAX_ABSORBED_MESSAGE_UIDS_PER_ROW)
            .map(|index| serde_json::Value::String(format!("filler-{index:05}")))
            .chain([serde_json::Value::String("victim-uid".to_owned())])
            .collect();
        let metadata = summary_carrier_metadata(absorbed);
        let session_id = absorbed_carrier_session(&store, "absorbed-capped", metadata)?;
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["filler", "merged carrier"],
            "the absorbed uid past the per-row cap is never honored"
        );
        Ok(())
    }

    #[test]
    fn display_history_keeps_a_later_resend_after_takeback_visible() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-anonymous".to_owned());
        store.create_session(&session("display-anonymous", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_100_000);
        let mut first = Message::user("same question");
        first.created_at = stamp;
        store.append_message(&session_id, &first)?;
        store.append_message(&session_id, &Message::assistant("answer", None, Vec::new()))?;

        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        // The removed prompt was given a durable occurrence identity by the
        // append, so its tombstone is scoped to that occurrence.
        assert!(takeback.prompt_uid.is_some());

        // A genuine later resend is a NEW occurrence with its own durable
        // identity: it never pairs with the removed occurrence's digest
        // tombstone, so it stays visible instead of being suppressed.
        let mut resend = Message::user("same question");
        resend.created_at = stamp;
        store.append_message(&session_id, &resend)?;
        store.append_message(
            &session_id,
            &Message::assistant("retry answer", None, Vec::new()),
        )?;

        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["same question", "retry answer"],
            "a genuine later resend after a takeback stays visible"
        );
        Ok(())
    }

    #[test]
    fn display_history_hides_a_parents_taken_back_identity_in_the_child() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let parent_id = SessionId("display-parent".to_owned());
        store.create_session(&session("display-parent", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_300_000);
        let mut carried = Message::user("carried question");
        carried.created_at = stamp;

        // The parent's tail is anonymous legacy data, the way a rotation or
        // fork carried a transcript forward without durable identities; the
        // import path preserves those rows exactly as they were.
        store.append_imported_messages(&parent_id, &[carried], OffsetDateTime::now_utc())?;

        // The child holds a copy of the parent's tail under the same anonymous
        // payload and second.
        let child_id = SessionId("display-child".to_owned());
        store.create_session(&session("display-child", Some(&parent_id)))?;
        let mut carried_copy = Message::user("carried question");
        carried_copy.created_at = stamp;
        store.append_imported_messages(&child_id, &[carried_copy], OffsetDateTime::now_utc())?;
        store.append_message(
            &child_id,
            &Message::assistant("child answer", None, Vec::new()),
        )?;

        let before =
            store.load_display_history_page_bounded(&child_id, None, 0, 16, 1024 * 1024)?;
        assert_eq!(before.messages.len(), 2);

        // The parent takes its copy back: the child's carried lookalike shares
        // the removed identity, so the child's display hides it too.
        let takeback = store
            .retry_last_user_turn(&parent_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.prompt, "carried question");
        let after = store.load_display_history_page_bounded(&child_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = after
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, vec!["child answer"]);
        Ok(())
    }

    #[test]
    fn display_history_hides_a_grandparents_taken_back_identity_in_the_grandchild()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_400_000);

        // A three-generation lineage of anonymous carried copies: the
        // grandparent's original, the parent's carried copy, and the child's
        // carried copy of the same second.
        let grandparent_id = SessionId("display-grandparent".to_owned());
        store.create_session(&session("display-grandparent", None))?;
        let mut original = Message::user("deep question");
        original.created_at = stamp;
        store.append_imported_messages(&grandparent_id, &[original], OffsetDateTime::now_utc())?;

        let parent_id = SessionId("display-parent-2g".to_owned());
        store.create_session(&session("display-parent-2g", Some(&grandparent_id)))?;
        let mut parent_copy = Message::user("deep question");
        parent_copy.created_at = stamp;
        store.append_imported_messages(&parent_id, &[parent_copy], OffsetDateTime::now_utc())?;

        let child_id = SessionId("display-child-2g".to_owned());
        store.create_session(&session("display-child-2g", Some(&parent_id)))?;
        let mut child_copy = Message::user("deep question");
        child_copy.created_at = stamp;
        store.append_imported_messages(&child_id, &[child_copy], OffsetDateTime::now_utc())?;
        store.append_message(
            &child_id,
            &Message::assistant("child answer", None, Vec::new()),
        )?;

        let before =
            store.load_display_history_page_bounded(&child_id, None, 0, 16, 1024 * 1024)?;
        assert_eq!(before.messages.len(), 2);

        // The grandparent takes its copy back: the tombstone lives two
        // generations up, so only a complete ancestor-chain resolution hides
        // the grandchild's carried copy.
        let takeback = store
            .retry_last_user_turn(&grandparent_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.prompt, "deep question");
        let after = store.load_display_history_page_bounded(&child_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = after
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["child answer"],
            "a grandparent's takeback hides the grandchild's carried copy"
        );
        Ok(())
    }

    #[test]
    fn fork_session_does_not_resurrect_a_removed_message() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_500_000);

        // The parent holds an anonymous original; the child holds a carried
        // anonymous copy the parent's later takeback hides in display.
        let parent_id = SessionId("fork-display-parent".to_owned());
        store.create_session(&session("fork-display-parent", None))?;
        let mut original = Message::user("resurrecting question");
        original.created_at = stamp;
        store.append_imported_messages(&parent_id, &[original], OffsetDateTime::now_utc())?;

        let child_id = SessionId("fork-display-child".to_owned());
        store.create_session(&session("fork-display-child", Some(&parent_id)))?;
        let mut carried = Message::user("resurrecting question");
        carried.created_at = stamp;
        store.append_imported_messages(&child_id, &[carried], OffsetDateTime::now_utc())?;
        store.append_message(
            &child_id,
            &Message::assistant("kept answer", None, Vec::new()),
        )?;

        let takeback = store
            .retry_last_user_turn(&parent_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.prompt, "resurrecting question");
        let hidden =
            store.load_display_history_page_bounded(&child_id, None, 0, 16, 1024 * 1024)?;
        assert_eq!(
            hidden.messages.len(),
            1,
            "the carried copy is display-hidden"
        );

        // The fork filters the copied transcript through display visibility,
        // so the hidden row never resurrects in the fork.
        let forked = store.fork_session(&child_id, None)?;
        let fork_rows = store.load_messages(&forked.id)?;
        let contents: Vec<&str> = fork_rows
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["kept answer"],
            "a taken-back message must not resurrect in a fork"
        );
        assert_eq!(forked.message_count, 1);
        let fork_display =
            store.load_display_history_page_bounded(&forked.id, None, 0, 16, 1024 * 1024)?;
        assert_eq!(fork_display.messages.len(), 1);
        Ok(())
    }

    #[test]
    fn a_failed_retry_restores_the_original_exchange_intact() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-restore".to_owned());
        store.create_session(&session("retry-restore", None))?;
        store.append_message(&session_id, &Message::user("question to keep"))?;
        store.append_message(
            &session_id,
            &Message::assistant("answer to keep", None, Vec::new()),
        )?;
        let before = store.load_messages(&session_id)?;

        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.removed_rows, 2);
        assert_eq!(
            store.load_messages(&session_id)?.len(),
            0,
            "the takeback removed the exchange"
        );

        // The replacement turn fails after appending its own rows: the re-run
        // prompt and a partial trailing row.
        store.append_message(&session_id, &Message::user("question to keep"))?;
        store.append_message(
            &session_id,
            &Message::assistant("partial replacement output", None, Vec::new()),
        )?;

        // The failed retry restores the exact removed rows and rolls its
        // tombstones back in one transaction.
        store.restore_retry_takeback(&session_id, &takeback)?;
        let after = store.load_messages(&session_id)?;
        assert_eq!(
            after, before,
            "a failed retry restores the original exchange exactly"
        );
        assert_eq!(
            store
                .get_session(&session_id)?
                .map(|meta| meta.message_count),
            Some(before.len())
        );

        // The restored exchange is visible in display history again: this
        // takeback's tombstones rolled back.
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, vec!["question to keep", "answer to keep"]);
        let tombstones = removed_identity_count(&store, &session_id)?;
        assert_eq!(
            tombstones, 0,
            "the failed retry's tombstones rolled back with the exchange"
        );
        Ok(())
    }

    #[test]
    fn retry_restore_refuses_mutated_oversized_snapshot_metadata() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-restore-oversized".to_owned());
        store.create_session(&session("retry-restore-oversized", None))?;
        store.append_message(&session_id, &Message::user("question to keep"))?;
        store.append_message(
            &session_id,
            &Message::assistant("answer to keep", None, Vec::new()),
        )?;
        let before = store.load_messages(&session_id)?;

        let mut takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        let original_metadata = takeback.snapshot[0].display_metadata.clone();
        // The snapshot is caller-held between take and restore, so a mutated
        // row can carry a raw blob beyond the reader's byte bound.
        takeback.snapshot[0].display_metadata = Some(format!(
            "{{\"payload\":\"{}\"}}",
            "x".repeat(MAX_DISPLAY_METADATA_BYTES + 1)
        ));

        let refused = store.restore_retry_takeback(&session_id, &takeback);
        assert!(
            matches!(&refused, Err(HermesError::Storage(message))
                if message.contains("exceeds the maximum supported length")),
            "the oversized snapshot metadata must be refused, got {refused:?}"
        );
        // The refused restore changed nothing: the session still reads and
        // the takeback's tombstones are intact.
        assert!(store.load_messages(&session_id).is_ok());
        assert!(
            removed_identity_count(&store, &session_id)? > 0,
            "the refused restore rolled back without touching the tombstones"
        );

        // With the metadata back inside the bound, the same restore succeeds
        // and the exchange reads back exactly.
        takeback.snapshot[0].display_metadata = original_metadata;
        store.restore_retry_takeback(&session_id, &takeback)?;
        assert_eq!(store.load_messages(&session_id)?, before);
        assert_eq!(removed_identity_count(&store, &session_id)?, 0);
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, vec!["question to keep", "answer to keep"]);
        Ok(())
    }

    #[test]
    fn retry_restore_refuses_oversized_archived_snapshot_metadata() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-restore-oversized-archive".to_owned());
        store.create_session(&session("retry-restore-oversized-archive", None))?;
        store.append_message(&session_id, &Message::user("question to keep"))?;
        store.append_message(
            &session_id,
            &Message::assistant("answer to keep", None, Vec::new()),
        )?;
        let before = store.load_messages(&session_id)?;
        // A fixture archive row matching the live prompt the way a prior
        // compaction would have left one. The original row id, the durable
        // uid, and the creation stamp all agree, so each takeback matches the
        // archived copy even after a restore gives the live row a fresh id.
        let (live_row_id, live_message_uid, live_created_at): (i64, Option<String>, String) = {
            let connection = store.lock()?;
            connection
                .query_row(
                    "SELECT id, message_uid, created_at FROM messages \
                     WHERE session_id = ?1 ORDER BY seq ASC, id ASC LIMIT 1",
                    params![session_id.as_str()],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?
        };
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "INSERT INTO messages_archive (
                        original_id, session_id, seq, role, content, created_at,
                        message_uid, display_metadata, archived_at
                    ) VALUES (?1, ?2, 1, 'user', 'question to keep', ?3, ?4, ?5, ?6)",
                    params![
                        live_row_id,
                        session_id.as_str(),
                        live_created_at,
                        live_message_uid,
                        "{\"payload\":\"bounded\"}",
                        encode_time(OffsetDateTime::UNIX_EPOCH),
                    ],
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }

        // A bounded archived copy restores cleanly with the exchange.
        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        store.restore_retry_takeback(&session_id, &takeback)?;
        assert_eq!(store.load_messages(&session_id)?, before);
        assert_eq!(
            archived_message_count(&store, &session_id)?,
            1,
            "the bounded archived copy restored with the exchange"
        );

        // A hostile archive row beyond the reader's byte bound is snapshotted
        // by the next takeback, and the restore refuses it before any write.
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE messages_archive SET display_metadata = ?2 WHERE session_id = ?1",
                    params![
                        session_id.as_str(),
                        format!(
                            "{{\"payload\":\"{}\"}}",
                            "x".repeat(MAX_DISPLAY_METADATA_BYTES + 1)
                        ),
                    ],
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert!(
            !takeback.archived_snapshot.is_empty(),
            "the second takeback must snapshot the matching archived row"
        );
        let refused = store.restore_retry_takeback(&session_id, &takeback);
        assert!(
            matches!(&refused, Err(HermesError::Storage(message))
                if message.contains("exceeds the maximum supported length")),
            "the oversized archived metadata must be refused, got {refused:?}"
        );
        // The refused restore wrote nothing: the session still reads and the
        // refused archived row did not return to the archive table.
        assert!(store.load_messages(&session_id).is_ok());
        assert_eq!(archived_message_count(&store, &session_id)?, 0);
        Ok(())
    }

    #[test]
    fn a_large_takeback_preserves_every_compact_tombstone() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-many-tombstones".to_owned());
        store.create_session(&session("retry-many-tombstones", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_600_000);
        let mut question = Message::user("question with a long tail");
        question.created_at = stamp;
        store.append_message(&session_id, &question)?;
        for index in 0..100 {
            let mut trailing =
                Message::assistant(format!("trailing row {index}"), None, Vec::new());
            trailing.created_at = stamp;
            store.append_message(&session_id, &trailing)?;
        }

        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.removed_rows, 101);

        // A 101-row exchange keeps all 101 compact tombstones: the retention
        // bound orders whole takebacks, so the boundary never drops part of
        // one.
        let tombstones = removed_identity_count(&store, &session_id)?;
        assert_eq!(
            tombstones, 101,
            "a takeback larger than the old 64-entry cap preserves every tombstone"
        );

        // The ledger holds only compact digests and identity metadata: the
        // deleted plaintext payload columns are gone, and every retained
        // content entry is a 64-character hex digest.
        let connection = store.lock()?;
        let columns = table_columns(&connection, "removed_message_identities")?;
        assert!(!columns.contains(&"content".to_owned()));
        assert!(!columns.contains(&"tool_calls_json".to_owned()));
        assert!(columns.contains(&"content_sha256".to_owned()));
        let malformed: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM removed_message_identities \
                 WHERE LENGTH(content_sha256) IS NOT 64",
                [],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        assert_eq!(
            malformed, 0,
            "every tombstone stores a compact SHA-256 digest"
        );
        Ok(())
    }

    #[test]
    fn tombstone_cap_evicts_older_whole_takebacks_without_splitting_a_survivor() -> HermesResult<()>
    {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("retry-tombstone-cap".to_owned());
        store.create_session(&session("retry-tombstone-cap", None))?;

        // Seed two older takebacks' compact tombstones directly, so the
        // ledger crosses the retention cap without appending thousands of
        // transcript rows: 100 entries from the first takeback and 4096
        // from the second.
        {
            let connection = store.lock()?;
            let mut insert = connection
                .prepare(
                    "INSERT INTO removed_message_identities (
                        session_id, identity, row_id, message_uid, takeback_seq, role,
                        content_sha256, tool_call_id, tool_name, tool_calls_sha256,
                        created_at, removed_at
                    ) VALUES (?1, ?2, ?3, NULL, ?4, 'user', ?5, NULL, NULL, NULL, NULL, ?6)",
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
            for (takeback_seq, count, removed_at) in
                [(1_i64, 100_i64, 1_000_i64), (2_i64, 4096_i64, 2_000_i64)]
            {
                for index in 0..count {
                    insert
                        .execute(params![
                            session_id.as_str(),
                            format!("synthetic-{takeback_seq}-{index}"),
                            index,
                            takeback_seq,
                            format!("{index:064x}"),
                            removed_at + index,
                        ])
                        .map_err(|error| HermesError::Storage(error.to_string()))?;
                }
            }
        }

        // The live takeback (takeback_seq 3) removes a two-row exchange, so
        // the ledger holds 4198 entries across three takebacks and the
        // retention prune must run.
        store.append_message(&session_id, &Message::user("cap question"))?;
        store.append_message(
            &session_id,
            &Message::assistant("cap answer", None, Vec::new()),
        )?;
        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(takeback.removed_rows, 2);
        assert_eq!(takeback.takeback_seq, 3);

        // The prune orders whole takebacks: the boundary lands on the
        // second takeback, so the first is evicted cleanly while both
        // survivors stay whole even though the ledger exceeds the cap.
        assert_eq!(
            removed_identity_count_for_seq(&store, &session_id, 1)?,
            0,
            "the oldest whole takeback is evicted"
        );
        assert_eq!(
            removed_identity_count_for_seq(&store, &session_id, 2)?,
            4096,
            "the boundary takeback is never split"
        );
        assert_eq!(
            removed_identity_count_for_seq(&store, &session_id, 3)?,
            2,
            "the newest takeback keeps every entry"
        );
        assert_eq!(
            removed_identity_count(&store, &session_id)?,
            4098,
            "the ledger keeps whole takebacks even past the entry cap"
        );
        Ok(())
    }

    /// Count the session's retained removed-identity tombstones.
    fn removed_identity_count(store: &StateStore, session_id: &SessionId) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM removed_message_identities WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    /// Count the session's retained tombstones belonging to one takeback.
    fn removed_identity_count_for_seq(
        store: &StateStore,
        session_id: &SessionId,
        takeback_seq: i64,
    ) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM removed_message_identities \
                 WHERE session_id = ?1 AND takeback_seq = ?2",
                params![session_id.as_str(), takeback_seq],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    /// Count the session's retained archived rows.
    fn archived_message_count(store: &StateStore, session_id: &SessionId) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM messages_archive WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    /// The column names of one table, for schema-shape assertions.
    fn table_columns(connection: &Connection, table: &str) -> HermesResult<Vec<String>> {
        let mut statement = connection
            .prepare("SELECT name FROM pragma_table_info(?1)")
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        let rows = statement
            .query_map(params![table], |row| row.get::<_, String>(0))
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        let mut columns = Vec::new();
        for row in rows {
            columns.push(row.map_err(|error| HermesError::Storage(error.to_string()))?);
        }
        Ok(columns)
    }

    #[test]
    fn visible_detached_completions_stay_visible_and_internal_notices_stay_hidden()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-detached".to_owned());
        store.create_session(&session("display-detached", None))?;
        store.append_message(&session_id, &Message::user("run the build"))?;
        let mut process_notice = Message::assistant("process finished", None, Vec::new());
        process_notice.display_kind = Some("process_complete".to_owned());
        store.append_message(&session_id, &process_notice)?;
        let mut delegation_notice = Message::assistant("delegation finished", None, Vec::new());
        delegation_notice.display_kind = Some("async_delegation_complete".to_owned());
        store.append_message(&session_id, &delegation_notice)?;
        let mut internal = Message::assistant("internal note", None, Vec::new());
        internal.display_kind = Some(INTERNAL_NOTIFICATION_DISPLAY_KIND.to_owned());
        store.append_message(&session_id, &internal)?;
        let mut hidden_marker = Message::assistant("hidden marker", None, Vec::new());
        hidden_marker.display_kind = Some("hidden".to_owned());
        store.append_message(&session_id, &hidden_marker)?;
        store.append_message(
            &session_id,
            &Message::assistant("final answer", None, Vec::new()),
        )?;

        // Visible detached completion notices stay in display history; only
        // genuinely internal bookkeeping (internal notifications and hidden
        // detached markers) never takes a display slot.
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        let contents: Vec<&str> = page
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec![
                "run the build",
                "process finished",
                "delegation finished",
                "final answer"
            ],
            "visible detached completions stay visible while internal rows stay hidden"
        );
        Ok(())
    }

    #[test]
    fn prompt_repair_prepends_atomically_and_never_wipes_a_concurrent_append() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("prompt-repair".to_owned());
        store.create_session(&session("prompt-repair", None))?;
        store.append_message(&session_id, &Message::user("question"))?;
        store.append_message(&session_id, &Message::assistant("answer", None, Vec::new()))?;

        // The repair loads the transcript and finds no system prompt; while
        // it prepares the repair, a concurrent writer appends. The atomic
        // prepend shifts that append instead of wiping it, where the old
        // load-and-replace repair would have deleted it.
        let observed = store.load_messages(&session_id)?;
        assert!(
            !observed
                .first()
                .is_some_and(|message| message.role == Role::System)
        );
        store.append_message(
            &session_id,
            &Message::assistant("concurrent append", None, Vec::new()),
        )?;
        let mut prompt = Message::system("You are the assistant.".to_owned());
        prompt.ensure_uid();
        let inserted = store.prepend_system_prompt_if_missing(
            &session_id,
            &prompt,
            "restored the session prompt after a transcript-only compaction",
        )?;
        assert!(inserted);

        let stored = store.load_messages(&session_id)?;
        let contents: Vec<&str> = stored
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec![
                "You are the assistant.",
                "question",
                "answer",
                "concurrent append"
            ],
            "the concurrent append is shifted, never wiped, by the repair"
        );
        assert_eq!(stored[0].role, Role::System);

        // A transcript that already opens with a system prompt is left
        // untouched.
        let mut later_prompt = Message::system("replacement".to_owned());
        later_prompt.ensure_uid();
        let repaired_again = store.prepend_system_prompt_if_missing(
            &session_id,
            &later_prompt,
            "restored the session prompt after a transcript-only compaction",
        )?;
        assert!(!repaired_again, "an existing prompt is never duplicated");
        assert_eq!(store.load_messages(&session_id)?.len(), 4);
        Ok(())
    }

    #[test]
    fn durable_lost_turn_admissions_survive_a_store_reopen() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("lost-turn-admissions.db");
        let session_id = SessionId("lost-turn-durable".to_owned());
        {
            let store = StateStore::open(&database)?;
            store.create_session(&session("lost-turn-durable", None))?;
            let first = store.record_lost_turn_admission(&session_id, "first message")?;
            let second = store.record_lost_turn_admission(&session_id, "second message")?;
            assert!(!first.is_empty() && !second.is_empty() && first != second);
            assert!(store.mark_lost_turn_admission(
                &session_id,
                &first,
                LostTurnAdmissionState::Running
            )?);
            let unsettled = store.list_unsettled_lost_turn_admissions()?;
            assert_eq!(unsettled.len(), 2);
            assert_eq!(unsettled[0].text, "first message");
            assert_eq!(unsettled[0].state, LostTurnAdmissionState::Running);
            assert_eq!(unsettled[1].state, LostTurnAdmissionState::Queued);

            // A settled admission is deleted from the durable queue.
            assert!(store.mark_lost_turn_admission(
                &session_id,
                &second,
                LostTurnAdmissionState::Settled
            )?);
            assert!(store.delete_lost_turn_admission(&session_id, &second)?);
        }

        // A reopened store keeps the queued payloads and their states: a
        // fresh registry constructed against it rehydrates the queue, with
        // the row claimed before the restart readable as an interrupted
        // execution.
        let store = StateStore::open(&database)?;
        let unsettled = store.list_unsettled_lost_turn_admissions()?;
        assert_eq!(
            unsettled.len(),
            1,
            "queued lost-turn admissions survive the reopen"
        );
        assert_eq!(unsettled[0].text, "first message");
        assert_eq!(unsettled[0].state, LostTurnAdmissionState::Running);
        assert_eq!(unsettled[0].session_id, session_id);
        Ok(())
    }

    #[test]
    fn in_place_compaction_persists_absorbed_identities_durably() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("absorbed-identities.db");
        let session_id = SessionId("absorbed-compaction".to_owned());
        {
            let store = StateStore::open(&database)?;
            store.create_session(&session("absorbed-compaction", None))?;
            let mut covered_one = Message::user("first part");
            covered_one.uid = Some("covered-one".to_owned());
            let mut covered_two = Message::user("second part");
            covered_two.uid = Some("covered-two".to_owned());
            store.append_message(&session_id, &covered_one)?;
            store.append_message(&session_id, &covered_two)?;

            // A summary carrier absorbs both covered identities when the
            // in-place compaction archives them.
            let mut summary = Message::assistant("summary of both parts", None, Vec::new());
            summary.ensure_uid();
            let holder = "compaction-holder";
            assert!(store.try_acquire_compression_lock(
                &session_id,
                holder,
                DEFAULT_COMPRESSION_LOCK_TTL_SECS
            )?);
            let watermark = latest_message_row_id(&store, &session_id)?;
            store.replace_messages_in_place_compressed(
                &session_id,
                &[summary],
                &[],
                watermark,
                holder,
                "absorbing compaction",
            )?;
            store.release_compression_lock(&session_id, holder)?;
        }

        // The absorption map survives a reopen and display reads still show
        // the carrier.
        let store = StateStore::open(&database)?;
        let absorbed = store.session_absorbed_identities(&session_id)?;
        assert_eq!(absorbed.len(), 1, "one carrier holds the absorbed uids");
        let (carrier, uids) = absorbed
            .iter()
            .next()
            .ok_or_else(|| HermesError::Storage("absorption map was empty".to_owned()))?;
        assert!(
            uids.contains(&"covered-one".to_owned()) && uids.contains(&"covered-two".to_owned()),
            "the carrier absorbed both covered identities: {uids:?}"
        );
        let page =
            store.load_display_history_page_bounded(&session_id, None, 0, 16, 1024 * 1024)?;
        assert_eq!(page.messages.len(), 1);
        assert_eq!(page.messages[0].uid.as_deref(), Some(carrier.as_str()));
        Ok(())
    }

    /// The newest message row id of a session, as an in-place compaction's
    /// watermark.
    fn latest_message_row_id(store: &StateStore, session_id: &SessionId) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    #[test]
    fn display_history_pages_past_fully_hidden_windows() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-paging".to_owned());
        store.create_session(&session("display-paging", None))?;
        let stamp = OffsetDateTime::UNIX_EPOCH + TimeDuration::seconds(1_780_200_000);
        for index in 0..3 {
            let mut notice = Message::assistant(format!("notice {index}"), None, Vec::new());
            notice.display_kind = Some(INTERNAL_NOTIFICATION_DISPLAY_KIND.to_owned());
            notice.created_at = stamp;
            store.append_message(&session_id, &notice)?;
        }
        let mut question = Message::user("visible question");
        question.created_at = stamp;
        store.append_message(&session_id, &question)?;

        let first =
            store.load_display_history_page_bounded(&session_id, None, 0, 3, 1024 * 1024)?;
        assert_eq!(first.messages, Vec::<hermes_core::Message>::new());
        assert!(first.has_more, "a fully hidden window still reports more");
        let Some(cursor) = first.next_after_seq else {
            return Err(HermesError::Storage(
                "hidden rows must still advance the cursor".to_owned(),
            ));
        };
        let second = store.load_display_history_page_bounded(
            &session_id,
            Some(cursor),
            0,
            3,
            1024 * 1024,
        )?;
        let contents: Vec<&str> = second
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect();
        assert_eq!(contents, vec!["visible question"]);
        assert!(!second.has_more);
        Ok(())
    }

    #[test]
    fn uid_less_carry_never_claims_or_erases_a_durable_uid() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-durable-uid".to_owned());
        store.create_session(&session("in-place-durable-uid", None))?;
        let mut durable_only = Message::user("same");
        durable_only.uid = Some("uid-same".to_owned());
        store.append_message(&session_id, &durable_only)?;
        let mut durable_reply = Message::assistant("reply", None, Vec::new());
        durable_reply.uid = Some("uid-reply".to_owned());
        store.append_message(&session_id, &durable_reply)?;
        let legacy_prompt_id = store.append_message(&session_id, &Message::user("prompt"))?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE messages SET message_uid = NULL WHERE id = ?1",
                    params![legacy_prompt_id],
                )
                .storage()?;
        }
        let watermark = store.active_transcript_watermark(&session_id)?;
        let row_ids: Vec<i64> = {
            let connection = store.lock()?;
            let mut statement = connection
                .prepare("SELECT id FROM messages WHERE session_id = ?1 ORDER BY seq, id")
                .storage()?;
            statement
                .query_map(params![session_id.as_str()], |row| row.get::<_, i64>(0))
                .storage()?
                .collect::<rusqlite::Result<Vec<_>>>()
                .storage()?
        };
        assert_eq!(row_ids.len(), 3);

        // Anonymous carries replay the text of both uid-bearing rows, one of
        // them ahead of its own uid-bearing copy; only the uid-less prompt row
        // may be claimed by text.
        let retained = vec![
            Message::user("same"),
            Message::assistant("reply", None, Vec::new()),
            durable_reply,
            Message::user("prompt"),
        ];
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &retained,
            watermark,
            holder,
            "in-place summary",
        )?;
        assert_eq!(outcome.claimed_rows, 2);
        assert_eq!(outcome.archived_rows, 1);
        assert_eq!(outcome.inserted_rows, 3);

        let live: Vec<(i64, String, Option<String>)> = {
            let connection = store.lock()?;
            let mut statement = connection
                .prepare(
                    "SELECT id, content, message_uid FROM messages \
                     WHERE session_id = ?1 ORDER BY seq, id",
                )
                .storage()?;
            statement
                .query_map(params![session_id.as_str()], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                    ))
                })
                .storage()?
                .collect::<rusqlite::Result<Vec<_>>>()
                .storage()?
        };
        let bodies: Vec<&str> = live
            .iter()
            .map(|(_, content, _)| content.as_str())
            .collect();
        assert_eq!(bodies, vec!["summary", "same", "reply", "reply", "prompt"]);
        // The uid-bearing reply row is still the same row under its own
        // durable identity, claimed only by its uid-bearing copy.
        assert_eq!(
            live[3],
            (row_ids[1], "reply".to_owned(), Some("uid-reply".to_owned()))
        );
        // The uid-less prompt row is claimed in place by its carry.
        assert_eq!(live[4], (row_ids[2], "prompt".to_owned(), None));
        // The anonymous carries are fresh rows: neither took a uid-bearing
        // row, and the unclaimed uid-bearing row was archived, never
        // rewritten without its identity.
        assert_eq!(live[1].2, None);
        assert_eq!(live[2].2, None);
        assert_eq!(
            live.iter().filter(|(id, _, _)| *id == row_ids[0]).count(),
            0
        );
        assert_eq!(
            live.iter()
                .filter(|(_, _, uid)| uid.as_deref() == Some("uid-reply"))
                .count(),
            1
        );
        Ok(())
    }

    #[test]
    fn in_place_compaction_requires_the_live_lease_holder() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-lease".to_owned());
        store.create_session(&session("in-place-lease", None))?;
        store.append_message(&session_id, &Message::user("m0"))?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";
        let other = "other-attempt";

        // No lease at all, another attempt's lease, and a released lease each
        // refuse the commit without touching the transcript.
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert!(store.try_acquire_compression_lock(&session_id, other, 60)?);
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert!(store.release_compression_lock(&session_id, other)?);
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(live_bodies(&store, &session_id).len(), 1);
        assert_eq!(store.list_compressions(&session_id)?.len(), 0);

        // An expired lease the holder never released is lost, never renewed.
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        expire_compression_lock(&store, &session_id);
        assert!(matches!(
            store.replace_messages_in_place_compressed(
                &session_id,
                &summary,
                &[],
                watermark,
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(live_bodies(&store, &session_id).len(), 1);
        Ok(())
    }

    #[test]
    fn adopted_wire_uid_stays_reserved_across_a_lost_ack_retry() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("adopted-wire-uid".to_owned());
        store.create_session(&session("adopted-wire-uid", None))?;
        let mut prompt = Message::user("background checks finished");
        prompt.display_kind = Some("process_complete".to_owned());
        prompt.uid = Some("wire-turn-lost-ack".to_owned());
        let first = store.append_message_once(&session_id, &prompt)?;
        assert!(first.inserted);

        // The first insert committed but its acknowledgement was lost. The retry
        // owns the adopted UID just like a minted one, even after its provider
        // input gained context, so it settles the existing prompt row in place.
        let mut retry = prompt.clone();
        retry
            .content
            .push_str("\n\nprovider-only follow-up context");
        let settled = store.append_message_once(&session_id, &retry)?;
        assert!(!settled.inserted);
        assert_eq!(settled.row_id, first.row_id);
        let rows = store.load_messages(&session_id)?;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].uid.as_deref(), Some("wire-turn-lost-ack"));
        assert_eq!(rows[0].display_kind.as_deref(), Some("process_complete"));
        Ok(())
    }

    #[test]
    fn append_once_settles_a_resave_on_the_row_the_session_already_holds() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("append-once-settles".to_owned());
        store.create_session(&session("append-once-settles", None))?;
        let mut input = Message::user("please continue");
        input.uid = Some("uid-input".to_owned());
        let first = store.append_message_once(&session_id, &input)?;
        assert!(first.inserted);
        // A later turn joined the transcript before the failed save was retried.
        store.append_message(
            &session_id,
            &Message::assistant("later turn", None, Vec::new()),
        )?;
        // The retry carries injected context by now, so its body no longer
        // matches the stored row: only identity can stop the second insert.
        let mut retry = input.clone();
        retry.content.push_str(" with injected context");
        let settled = store.append_message_once(&session_id, &retry)?;
        assert!(!settled.inserted);
        assert_eq!(settled.row_id, first.row_id);
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored.len(), 2);
        assert_eq!(stored[0].content, retry.content);
        assert_eq!(stored[0].uid.as_deref(), Some("uid-input"));
        assert_eq!(stored[0].created_at, retry.created_at);
        assert_eq!(stored[1].content, "later turn");
        // The adoption rewrote a row the session already counted: no second
        // row, and the adopted copy keeps its transcript position.
        assert_eq!(
            store
                .get_session(&session_id)?
                .map_or(0, |meta| meta.message_count),
            2
        );
        Ok(())
    }

    #[test]
    fn append_once_adoption_keeps_full_text_search_in_step() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("append-once-fts".to_owned());
        store.create_session(&session("append-once-fts", None))?;
        let mut input = Message::user("zebrau original body");
        input.uid = Some("uid-fts".to_owned());
        assert!(store.append_message_once(&session_id, &input)?.inserted);
        let mut retry = input.clone();
        retry.content = "quokka rewritten body".to_owned();
        assert!(!store.append_message_once(&session_id, &retry)?.inserted);
        // The adopted row's FTS entry follows the rewrite: the new tokens
        // match and the old ones stop matching.
        let rewritten: Vec<SessionId> = store
            .search_sessions("quokka", 10)?
            .into_iter()
            .map(|hit| hit.session_id)
            .collect();
        assert_eq!(rewritten, vec![session_id]);
        assert_eq!(store.search_sessions("zebrau", 10)?.len(), 0);
        Ok(())
    }

    #[test]
    fn append_once_writes_the_same_uid_in_another_session_and_writes_uid_less_copies()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let first_id = SessionId("append-once-first".to_owned());
        let second_id = SessionId("append-once-second".to_owned());
        store.create_session(&session("append-once-first", None))?;
        store.create_session(&session("append-once-second", None))?;
        let mut input = Message::user("shared identity");
        input.uid = Some("uid-shared".to_owned());
        assert!(store.append_message_once(&first_id, &input)?.inserted);
        // Identity stops the resave only in the session that holds the row: a
        // flush to another session still writes its copy.
        assert!(store.append_message_once(&second_id, &input)?.inserted);
        // Two identical prompts without a uid stay two rows.
        let anonymous = Message::user("same text");
        assert!(store.append_message_once(&first_id, &anonymous)?.inserted);
        assert!(store.append_message_once(&first_id, &anonymous)?.inserted);
        assert_eq!(store.load_messages(&first_id)?.len(), 3);
        assert_eq!(store.load_messages(&second_id)?.len(), 1);
        // A missing session is still not found through the settling path.
        let missing = SessionId("append-once-missing".to_owned());
        assert!(matches!(
            store.append_message_once(&missing, &input),
            Err(HermesError::NotFound(_))
        ));
        Ok(())
    }

    #[test]
    fn in_place_covering_keeps_an_unread_delivery_between_read_rows() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-covered-ids".to_owned());
        store.create_session(&session("in-place-covered-ids", None))?;
        // The turn's history load read exactly these rows.
        let mut read_ask = Message::user("history ask");
        read_ask.uid = Some("uid-read-ask".to_owned());
        let mut read_reply = Message::assistant("history reply", None, Vec::new());
        read_reply.uid = Some("uid-read-reply".to_owned());
        let read_ask_row = store.append_message_once(&session_id, &read_ask)?.row_id;
        let read_reply_row = store.append_message_once(&session_id, &read_reply)?.row_id;
        // A mirrored delivery lands between the history load and the early
        // save of the input: no request of this turn ever read it.
        let delivery_row =
            store.append_message(&session_id, &Message::user("mirrored delivery"))?;
        // The turn saves its input early under a durable identity.
        let mut input = Message::user("live ask");
        input.uid = Some("uid-input".to_owned());
        let input_row = store.append_message_once(&session_id, &input)?.row_id;

        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let retained = vec![input.clone()];
        let holder = "in-place-attempt";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed_covering(
            &session_id,
            &summary,
            &retained,
            &[read_ask_row, read_reply_row, input_row],
            holder,
            "in-place summary",
        )?;
        // Exactly the named rows are coverage: the read rows the retained
        // tail does not carry are archived, and the input carry claims the
        // saved input row by identity.
        assert_eq!(outcome.claimed_rows, 1);
        assert_eq!(outcome.archived_rows, 2);
        // The unread delivery was never named, so it survives as concurrent
        // tail, repositioned after the compacted transcript.
        assert_eq!(outcome.concurrent_tail_rows, 1);
        assert_eq!(
            live_bodies(&store, &session_id),
            vec![
                ("assistant".to_owned(), "summary".to_owned()),
                ("user".to_owned(), "live ask".to_owned()),
                ("user".to_owned(), "mirrored delivery".to_owned()),
            ]
        );
        // The delivery row itself is untouched, not cloned or replaced.
        let connection = store.lock()?;
        let kept: (i64, String) = connection
            .query_row(
                "SELECT id, content FROM messages WHERE id = ?1",
                params![delivery_row],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .storage()?;
        drop(connection);
        assert_eq!(kept, (delivery_row, "mirrored delivery".to_owned()));
        // The retained carry kept the input's durable identity on its row.
        let stored = store.load_messages(&session_id)?;
        assert_eq!(stored[1].uid.as_deref(), Some("uid-input"));
        assert_eq!(store.list_compressions(&session_id)?.len(), 1);
        Ok(())
    }

    #[test]
    fn in_place_covering_ignores_rows_it_cannot_name_and_rejects_empty_coverage() -> HermesResult<()>
    {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-covered-foreign".to_owned());
        let other_id = SessionId("in-place-covered-other".to_owned());
        store.create_session(&session("in-place-covered-foreign", None))?;
        store.create_session(&session("in-place-covered-other", None))?;
        let mut read_ask = Message::user("history ask");
        read_ask.uid = Some("uid-foreign-ask".to_owned());
        let read_ask_row = store.append_message_once(&session_id, &read_ask)?.row_id;
        let mut input = Message::user("live ask");
        input.uid = Some("uid-foreign-input".to_owned());
        let input_row = store.append_message_once(&session_id, &input)?.row_id;
        // Another session's row id names a live row this transcript never held.
        let other_row = store.append_message(&other_id, &Message::user("other session row"))?;
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let holder = "in-place-attempt";

        // Empty coverage is rejected before any change, without a lease.
        assert!(matches!(
            store.replace_messages_in_place_compressed_covering(
                &session_id,
                &summary,
                std::slice::from_ref(&input),
                &[],
                holder,
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));

        // A named row that is not this session's is simply not covered.
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let outcome = store.replace_messages_in_place_compressed_covering(
            &session_id,
            &summary,
            std::slice::from_ref(&input),
            &[read_ask_row, input_row, other_row],
            holder,
            "in-place summary",
        )?;
        assert_eq!(outcome.claimed_rows, 1);
        assert_eq!(outcome.archived_rows, 1);
        assert_eq!(outcome.concurrent_tail_rows, 0);
        assert_eq!(
            live_bodies(&store, &session_id),
            vec![
                ("assistant".to_owned(), "summary".to_owned()),
                ("user".to_owned(), "live ask".to_owned()),
            ]
        );
        // The other session's transcript is untouched by the commit.
        assert_eq!(
            live_bodies(&store, &other_id),
            vec![("user".to_owned(), "other session row".to_owned())]
        );
        assert_eq!(store.list_compressions(&session_id)?.len(), 1);
        Ok(())
    }

    #[test]
    fn in_place_covering_requires_the_live_lease_holder() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("in-place-covered-lease".to_owned());
        store.create_session(&session("in-place-covered-lease", None))?;
        let mut input = Message::user("live ask");
        input.uid = Some("uid-covered-lease".to_owned());
        let input_row = store.append_message_once(&session_id, &input)?.row_id;
        let summary = vec![Message::assistant("summary", None, Vec::new())];

        // Without a lease the named-coverage commit refuses without touching
        // the transcript or recording an audit row.
        assert!(matches!(
            store.replace_messages_in_place_compressed_covering(
                &session_id,
                &summary,
                std::slice::from_ref(&input),
                &[input_row],
                "in-place-attempt",
                "refused"
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(live_bodies(&store, &session_id).len(), 1);
        assert_eq!(store.list_compressions(&session_id)?.len(), 0);
        Ok(())
    }

    #[test]
    #[allow(clippy::expect_used)]
    fn append_message_fails_closed_on_video_attachments() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("video-attachment-fail-closed".to_owned());
        let timestamp = OffsetDateTime::UNIX_EPOCH;
        store.create_session(&SessionMetadata {
            id: session_id.clone(),
            title: "Video attachments".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: timestamp,
            updated_at: timestamp,
            turn_started_at: None,
        })?;
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )?;
        let message = Message::with_videos("describe", vec![video]);
        let error = store
            .append_message(&session_id, &message)
            .expect_err("video-bearing messages must not persist");
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "validation error: persisting raw video attachments in session history is not supported"
        );
        // The fail-closed check leaves the session history untouched.
        assert_eq!(store.load_messages(&session_id)?.len(), 0);
        Ok(())
    }

    #[test]
    fn append_message_fails_closed_on_audio_attachments() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("audio-attachment-fail-closed".to_owned());
        let timestamp = OffsetDateTime::UNIX_EPOCH;
        store.create_session(&SessionMetadata {
            id: session_id.clone(),
            title: "Audio attachments".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: timestamp,
            updated_at: timestamp,
            turn_started_at: None,
        })?;
        let audio =
            hermes_core::AudioInput::from_bytes("audio/wav", b"RIFF\x24\x00\x00\x00WAVEfmt ")?;
        let Err(error) =
            store.append_message(&session_id, &Message::with_audio("listen", vec![audio]))
        else {
            panic!("audio-bearing messages must not persist");
        };
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(
            error.to_string(),
            "validation error: persisting raw audio attachments in session history is not supported"
        );
        assert_eq!(store.load_messages(&session_id)?.len(), 0);
        Ok(())
    }

    /// A root session for the FTS self-repair tests.
    fn fts_repair_test_session(id: &str) -> SessionMetadata {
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

    /// A root session plus `rows` searchable messages, seeded one transaction
    /// per message so the FTS5 index flushes a segment on every commit.
    fn fts_repair_seed(database: &Path, session_id: &str, rows: usize) -> HermesResult<()> {
        let store = StateStore::open(database)?;
        store.create_session(&fts_repair_test_session(session_id))?;
        for index in 0..rows {
            store.append_message(
                &SessionId(session_id.to_owned()),
                &Message::user(format!("note {index} about the zebra deploy")),
            )?;
        }
        Ok(())
    }

    /// Overwrite the `messages_fts` shadow b-tree blocks: FTS5 raises
    /// `SQLITE_CORRUPT_VTAB` on the next MATCH while every canonical row
    /// stays intact (upstream's `_stomp_fts_shadow`).
    fn stomp_fts_shadow_blocks(database: &Path) -> HermesResult<()> {
        let connection = Connection::open(database).storage()?;
        connection
            .execute(
                "UPDATE messages_fts_data SET block = X'DEADBEEFDEADBEEFDEADBEEFDEADBEEF'",
                [],
            )
            .storage()?;
        Ok(())
    }

    /// Zero one index leaf blob past the structure record (upstream's
    /// `damage_index_blob`): the integrity check reports damage only the
    /// search index owns.
    fn zero_one_fts_leaf_blob(database: &Path) -> HermesResult<()> {
        let connection = Connection::open(database).storage()?;
        connection
            .execute(
                "UPDATE messages_fts_data SET block = zeroblob(length(block)) \
                 WHERE id = (SELECT min(id) FROM messages_fts_data WHERE id > 10)",
                [],
            )
            .storage()?;
        Ok(())
    }

    #[test]
    fn corrupted_fts_index_is_detected_and_repaired_so_search_succeeds_without_losing_messages()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-corrupt.db");
        let session_id = SessionId("fts-corrupt".to_owned());
        fts_repair_seed(&database, "fts-corrupt", 30)?;

        stomp_fts_shadow_blocks(&database)?;

        let store = StateStore::open(&database)?;
        // The damage is detected by the integrity check...
        assert!(!store.quick_check()?, "corrupted index must be detected");
        // ...and the search rebuilds the index in place and answers from it.
        let hits = store.search_sessions("zebra", 100)?;
        assert_eq!(hits.len(), 30);
        assert_eq!(hits[0].session_id, session_id);
        assert!(hits[0].snippet.to_lowercase().contains("zebra"));
        // No message row was lost or rewritten by the repair.
        let messages = store.load_messages(&session_id)?;
        assert_eq!(messages.len(), 30);
        assert!(
            messages
                .iter()
                .all(|message| message.content.contains("zebra deploy"))
        );
        // The rebuilt index is healthy and keeps answering.
        assert!(store.quick_check()?);
        assert_eq!(store.search_sessions("zebra", 5)?.len(), 5);
        assert_eq!(store.search_sessions("deploy", 100)?.len(), 30);
        Ok(())
    }

    #[test]
    fn open_with_wal_quarantine_rebuilds_a_search_index_that_is_the_only_damage() -> HermesResult<()>
    {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-only-damage.db");
        fts_repair_seed(&database, "fts-only-damage", 30)?;

        zero_one_fts_leaf_blob(&database)?;

        let (store, quarantined) = StateStore::open_with_wal_quarantine(&database)?;
        // The search index was rebuilt in place; the WAL was never quarantined.
        assert!(quarantined.is_none());
        assert!(store.quick_check()?);
        let hits = store.search_sessions("zebra", 100)?;
        assert_eq!(hits.len(), 30);
        // Every message survived untouched, and no quarantine sidecar exists.
        assert_eq!(
            store
                .load_messages(&SessionId("fts-only-damage".to_owned()))?
                .len(),
            30
        );
        assert!(!directory.path().read_dir()?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().contains(".corrupt."))
        }));
        Ok(())
    }

    #[test]
    fn fts_repair_is_scoped_to_the_search_index_and_refuses_foreign_objects() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-scope.db");
        fts_repair_seed(&database, "fts-scope", 6)?;

        // Same-prefix foreign tables a sloppy teardown could mistake for the
        // index's own objects (upstream's prefix-collision regression).
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "CREATE TABLE messages_fts_backup (note TEXT NOT NULL);
                 INSERT INTO messages_fts_backup VALUES ('kept backup');
                 CREATE TABLE fts_v22_trash_notes (note TEXT NOT NULL);
                 INSERT INTO fts_v22_trash_notes VALUES ('kept trash');
                 CREATE TABLE messages_fts_data_backup (note TEXT NOT NULL);
                 INSERT INTO messages_fts_data_backup VALUES ('kept shadow');",
                )
                .storage()?;
        }

        let store = StateStore::open(&database)?;
        let before = store.load_messages(&SessionId("fts-scope".to_owned()))?;
        // An explicit repair of a healthy store is a safe, verified rebuild.
        store.repair_fts_index()?;
        assert_eq!(
            store.load_messages(&SessionId("fts-scope".to_owned()))?,
            before
        );
        assert_eq!(store.search_sessions("zebra", 10)?.len(), 6);
        assert!(store.quick_check()?);

        // A `messages_fts` that is not this schema's FTS5 virtual table is
        // refused, never deleted, and its data survives untouched.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts;
                 CREATE TABLE messages_fts (payload TEXT NOT NULL);
                 INSERT INTO messages_fts VALUES ('foreign data');",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let mut statement = connection
                .prepare("SELECT payload FROM messages_fts")
                .storage()?;
            let rows = statement
                .query_map([], |row| row.get::<_, String>(0))
                .storage()?;
            let kept: Vec<String> = rows.collect::<rusqlite::Result<Vec<_>>>().storage()?;
            assert_eq!(kept, vec!["foreign data".to_owned()]);
            for (table, expected) in [
                ("messages_fts_backup", "kept backup"),
                ("fts_v22_trash_notes", "kept trash"),
                ("messages_fts_data_backup", "kept shadow"),
            ] {
                let note: String = connection
                    .query_row(&format!("SELECT note FROM {table}"), [], |row| row.get(0))
                    .storage()?;
                assert_eq!(note, expected, "{table} must survive the repair");
            }
        }
        Ok(())
    }

    #[test]
    fn fts_repair_refuses_foreign_fts5_and_fts5vocab_tables_named_messages_fts() -> HermesResult<()>
    {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-foreign-module.db");
        fts_repair_seed(&database, "fts-foreign-module", 6)?;
        let store = StateStore::open(&database)?;

        // A foreign `USING fts5(payload)` table squatting on the name keeps
        // its data: the repair refuses instead of replacing it.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts;
                     CREATE VIRTUAL TABLE messages_fts USING fts5(payload);
                     INSERT INTO messages_fts VALUES('foreign fts5 data');",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let kept: String = connection
                .query_row("SELECT payload FROM messages_fts", [], |row| row.get(0))
                .storage()?;
            assert_eq!(kept, "foreign fts5 data");
        }

        // A `USING fts5vocab(...)` module squatting on the name is refused
        // the same way, and both it and the fts5 table it reads survive.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts;
                     CREATE VIRTUAL TABLE vocab_source_fts USING fts5(body);
                     INSERT INTO vocab_source_fts VALUES('vocab source body');
                     CREATE VIRTUAL TABLE messages_fts USING fts5vocab(vocab_source_fts, row);",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let source: String = connection
                .query_row("SELECT body FROM vocab_source_fts", [], |row| row.get(0))
                .storage()?;
            assert_eq!(source, "vocab source body");
            let vocab_rows: i64 = connection
                .query_row("SELECT COUNT(*) FROM messages_fts", [], |row| row.get(0))
                .storage()?;
            assert!(vocab_rows >= 1, "the vocab table stays queryable");
        }

        assert_eq!(
            store
                .load_messages(&SessionId("fts-foreign-module".to_owned()))?
                .len(),
            6
        );
        Ok(())
    }

    #[test]
    fn fts_repair_drops_only_genuine_fts5_shadow_orphans_and_refuses_foreign_ones()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-shadow-admission.db");
        fts_repair_seed(&database, "fts-shadow-admission", 6)?;

        // `messages_fts` is absent and a foreign table squats on an exact
        // shadow name: the repair refuses before dropping anything.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts;
                     CREATE TABLE messages_fts_data (note TEXT NOT NULL);
                     INSERT INTO messages_fts_data VALUES('kept note');",
                )
                .storage()?;
        }
        let store = StateStore::open(&database)?;
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
                    && message.contains("messages_fts_data")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let note: String = connection
                .query_row("SELECT note FROM messages_fts_data", [], |row| row.get(0))
                .storage()?;
            assert_eq!(note, "kept note");
        }

        // Genuine FTS5 shadow shapes (SQLite's own DDL, hand-created bare)
        // are admitted: the orphans are dropped and the index rebuilt.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts_data;
                     CREATE TABLE messages_fts_data (id INTEGER PRIMARY KEY, block BLOB);
                     CREATE TABLE messages_fts_idx
                         (segid, term, pgno, PRIMARY KEY(segid, term)) WITHOUT ROWID;
                     CREATE TABLE messages_fts_content (id INTEGER PRIMARY KEY, c0, c1);
                     CREATE TABLE messages_fts_docsize (id INTEGER PRIMARY KEY, sz BLOB);
                     CREATE TABLE messages_fts_config (k PRIMARY KEY, v) WITHOUT ROWID;",
                )
                .storage()?;
        }
        store.repair_fts_index()?;
        assert_eq!(store.search_sessions("zebra", 10)?.len(), 6);
        assert!(store.quick_check()?);
        Ok(())
    }

    #[test]
    fn fts_repair_refuses_shadow_squatters_while_messages_fts_still_exists() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-shadow-live-vtab.db");
        fts_repair_seed(&database, "fts-shadow-live-vtab", 6)?;

        // `messages_fts` is alive with this schema's own DDL, but a foreign
        // regular table squats on one of the five shadow names. Because
        // `DROP TABLE messages_fts` removes the shadow tables with it, the
        // squatter must be refused before that drop is ever queued.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TABLE messages_fts_data;
                     CREATE TABLE messages_fts_data (note TEXT NOT NULL);
                     INSERT INTO messages_fts_data VALUES('kept note');",
                )
                .storage()?;
        }
        let store = StateStore::open(&database)?;
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
                    && message.contains("messages_fts_data")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let note: String = connection
                .query_row("SELECT note FROM messages_fts_data", [], |row| row.get(0))
                .storage()?;
            assert_eq!(note, "kept note", "the foreign squatter must survive");
            let (object_type, virtual_table): (String, String) = connection
                .query_row(
                    "SELECT type, sql FROM sqlite_master WHERE name = 'messages_fts'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .storage()?;
            assert_eq!(object_type, "table");
            assert!(virtual_table.contains("fts5"));
            let triggers: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name IN \
                     ('messages_fts_after_insert', 'messages_fts_after_delete', \
                     'messages_fts_after_update')",
                    [],
                    |row| row.get(0),
                )
                .storage()?;
            assert_eq!(triggers, 3, "the sync triggers were never touched");
        }
        assert_eq!(
            store
                .load_messages(&SessionId("fts-shadow-live-vtab".to_owned()))?
                .len(),
            6
        );
        Ok(())
    }

    #[test]
    fn fts_repair_refuses_foreign_triggers_named_like_the_fts_sync_triggers() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-foreign-trigger.db");
        fts_repair_seed(&database, "fts-foreign-trigger", 6)?;
        let store = StateStore::open(&database)?;

        // A trigger of the exact sync-trigger name on another table is
        // refused untouched - including the index it was about to rebuild.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TRIGGER messages_fts_after_insert;
                     CREATE TABLE audit_log (entry TEXT NOT NULL);
                     CREATE TRIGGER messages_fts_after_insert AFTER INSERT ON audit_log
                     BEGIN INSERT INTO audit_log VALUES('audited'); END;",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
                    && message.contains("messages_fts_after_insert")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let (tbl_name, body): (String, String) = connection
                .query_row(
                    "SELECT tbl_name, sql FROM sqlite_master WHERE name = 'messages_fts_after_insert'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .storage()?;
            assert_eq!(tbl_name, "audit_log");
            assert!(body.contains("audit_log"));
            let indexed_rows: i64 = connection
                .query_row("SELECT COUNT(*) FROM messages_fts", [], |row| row.get(0))
                .storage()?;
            assert_eq!(indexed_rows, 6, "the search index was never touched");
        }

        // A same-named trigger on `messages` with an unrelated body is
        // refused the same way.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TRIGGER messages_fts_after_insert;
                     CREATE TRIGGER messages_fts_after_insert
                     AFTER INSERT ON messages
                     BEGIN INSERT INTO audit_log VALUES('unrelated'); END;",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
                    && message.contains("messages_fts_after_insert")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let entries: i64 = connection
                .query_row("SELECT COUNT(*) FROM audit_log", [], |row| row.get(0))
                .storage()?;
            assert_eq!(entries, 0, "the foreign trigger never fired");
        }

        assert_eq!(
            store
                .load_messages(&SessionId("fts-foreign-trigger".to_owned()))?
                .len(),
            6
        );
        Ok(())
    }

    #[test]
    fn fts_repair_refuses_a_foreign_trigger_body_that_merely_references_messages_fts()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-foreign-trigger-body.db");
        fts_repair_seed(&database, "fts-foreign-trigger-body", 6)?;
        let store = StateStore::open(&database)?;

        // The trigger carries the exact sync-trigger name and sits on
        // `messages`, but its body audits into a foreign table by reading
        // `messages_fts`: referencing the index is not ownership, so the
        // repair refuses and leaves the trigger, its target table, and the
        // index it would have rebuilt untouched.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "DROP TRIGGER messages_fts_after_insert;
                     CREATE TABLE audit_log (entry TEXT NOT NULL);
                     CREATE TRIGGER messages_fts_after_insert
                     AFTER INSERT ON messages
                     BEGIN
                         INSERT INTO audit_log
                         SELECT content FROM messages_fts WHERE rowid = new.id;
                     END;",
                )
                .storage()?;
        }
        assert!(matches!(
            store.repair_fts_index(),
            Err(HermesError::Storage(message))
                if message.contains("refusing to rebuild")
                    && message.contains("messages_fts_after_insert")
        ));
        {
            let connection = Connection::open(&database).storage()?;
            let (tbl_name, body): (String, String) = connection
                .query_row(
                    "SELECT tbl_name, sql FROM sqlite_master \
                     WHERE name = 'messages_fts_after_insert'",
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .storage()?;
            assert_eq!(tbl_name, "messages");
            assert!(
                body.contains("INSERT INTO audit_log"),
                "the foreign trigger must survive untouched"
            );
            let entries: i64 = connection
                .query_row("SELECT COUNT(*) FROM audit_log", [], |row| row.get(0))
                .storage()?;
            assert_eq!(entries, 0, "the foreign trigger never fired");
            let indexed_rows: i64 = connection
                .query_row("SELECT COUNT(*) FROM messages_fts", [], |row| row.get(0))
                .storage()?;
            assert_eq!(indexed_rows, 6, "the search index was never touched");
        }
        assert_eq!(
            store
                .load_messages(&SessionId("fts-foreign-trigger-body".to_owned()))?
                .len(),
            6
        );
        Ok(())
    }

    /// Non-FTS damage for the mixed-corruption tests: orphan a probe table's
    /// pages by deleting its `sqlite_master` row with `writable_schema`, so
    /// a full integrity check reports `Page N: never used` findings that no
    /// FTS rebuild can fix.
    fn orphan_non_fts_pages(database: &Path) -> HermesResult<()> {
        let connection = Connection::open(database).storage()?;
        connection
            .execute_batch(
                "CREATE TABLE non_fts_damage_probe(payload BLOB);
                 INSERT INTO non_fts_damage_probe VALUES(zeroblob(60000));
                 PRAGMA writable_schema=ON;
                 DELETE FROM sqlite_master WHERE name='non_fts_damage_probe';
                 PRAGMA writable_schema=OFF;",
            )
            .storage()?;
        Ok(())
    }

    #[test]
    fn fts_only_damage_repairs_and_passes_the_post_repair_integrity_gate() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("fts-gate.db");
        fts_repair_seed(&database, "fts-gate", 12)?;
        zero_one_fts_leaf_blob(&database)?;

        // FTS-only damage: the repair runs, the post-repair full integrity
        // check comes back "ok", and the quarantine may be skipped.
        let store = StateStore::open(&database)?;
        assert!(!store.quick_check()?);
        assert!(store.search_index_is_the_only_damage()?);
        assert!(store.quick_check()?);

        // With fresh non-FTS damage on the same store, the same decision
        // must refuse: the post-repair check would not come back "ok", so
        // the WAL quarantine path stays in charge.
        orphan_non_fts_pages(&database)?;
        assert!(!store.quick_check()?);
        assert!(!store.search_index_is_the_only_damage()?);
        Ok(())
    }

    /// A raw `rusqlite` failure carrying explicit SQLite result codes, built
    /// the way SQLite reports a failed statement before `rusqlite` folds the
    /// code into the rendered message.
    fn raw_sqlite_failure(
        code: rusqlite::ErrorCode,
        extended_code: i32,
        message: &str,
    ) -> rusqlite::Error {
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code,
                extended_code,
            },
            Some(message.to_owned()),
        )
    }

    #[test]
    fn fts_repair_error_classifies_raw_sqlite_lock_codes_without_message_markers() {
        // SQLite's commit-time busy message carries neither "locked" nor
        // "busy", so only the raw result code can classify it.
        let busy = raw_sqlite_failure(
            rusqlite::ErrorCode::DatabaseBusy,
            rusqlite::ffi::SQLITE_BUSY,
            "cannot commit transaction - SQL statements in progress",
        );
        assert!(
            !is_sqlite_busy_or_locked_error(&HermesError::Storage(busy.to_string())),
            "the busy message must not match the text markers"
        );
        assert!(matches!(
            FtsRepairError::from_rusqlite(busy),
            FtsRepairError::Busy(_)
        ));

        let locked = raw_sqlite_failure(
            rusqlite::ErrorCode::DatabaseLocked,
            rusqlite::ffi::SQLITE_LOCKED,
            "cannot commit transaction - SQL statements in progress",
        );
        assert!(matches!(
            FtsRepairError::from_rusqlite(locked),
            FtsRepairError::Busy(_)
        ));

        // A non-lock result code stays a permanent rebuild failure even when
        // its message happens to read like contention.
        let refusal = raw_sqlite_failure(
            rusqlite::ErrorCode::ConstraintViolation,
            rusqlite::ffi::SQLITE_CONSTRAINT,
            "database is locked",
        );
        assert!(matches!(
            FtsRepairError::from_rusqlite(refusal),
            FtsRepairError::Other(_)
        ));
    }

    #[test]
    fn search_index_decision_propagates_a_sibling_write_lock_without_touching_store_files()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("busy-fts-decision.db");
        let wal_path = sidecar_path(&database, "-wal");
        fts_repair_seed(&database, "busy-fts-decision", 12)?;
        zero_one_fts_leaf_blob(&database)?;

        let store = StateStore::open(&database)?;
        store
            .lock()?
            .busy_timeout(std::time::Duration::from_millis(50))
            .storage()?;

        let blocker = Connection::open(&database).storage()?;
        blocker
            .busy_timeout(std::time::Duration::from_millis(50))
            .storage()?;
        blocker.execute_batch("BEGIN IMMEDIATE;").storage()?;

        let database_before = fs::read(&database)?;
        let wal_before = fs::read(&wal_path)?;
        let error = match store.search_index_is_the_only_damage() {
            Ok(repaired) => {
                return Err(HermesError::Storage(format!(
                    "expected a busy error, got Ok({repaired})"
                )));
            }
            Err(error) => error,
        };
        assert!(is_sqlite_busy_or_locked_error(&error), "{error}");
        assert_eq!(fs::read(&database)?, database_before);
        assert_eq!(fs::read(&wal_path)?, wal_before);

        blocker.execute_batch("ROLLBACK;").storage()?;
        drop(blocker);
        assert!(!directory.path().read_dir()?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().contains(".corrupt."))
        }));
        assert_eq!(
            store
                .load_messages(&SessionId("busy-fts-decision".to_owned()))?
                .len(),
            12
        );
        Ok(())
    }

    #[test]
    fn open_with_wal_quarantine_recovery_propagates_a_sibling_write_lock_without_quarantining()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("busy-open-recovery.db");
        let wal_path = sidecar_path(&database, "-wal");
        fts_repair_seed(&database, "busy-open-recovery", 12)?;
        zero_one_fts_leaf_blob(&database)?;

        let store = StateStore::open(&database)?;
        store
            .lock()?
            .busy_timeout(std::time::Duration::from_millis(50))
            .storage()?;

        let blocker = Connection::open(&database).storage()?;
        blocker
            .busy_timeout(std::time::Duration::from_millis(50))
            .storage()?;
        blocker.execute_batch("BEGIN IMMEDIATE;").storage()?;

        let database_before = fs::read(&database)?;
        let wal_before = fs::read(&wal_path)?;
        let Err(error) = StateStore::verify_open_store(store, &database) else {
            return Err(HermesError::Storage(
                "expected a busy error from the recovery path".to_owned(),
            ));
        };
        assert!(is_sqlite_busy_or_locked_error(&error), "{error}");
        assert_eq!(fs::read(&database)?, database_before);
        assert_eq!(fs::read(&wal_path)?, wal_before);

        blocker.execute_batch("ROLLBACK;").storage()?;
        drop(blocker);
        assert!(!directory.path().read_dir()?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().contains(".corrupt."))
        }));
        Ok(())
    }

    #[test]
    fn healthy_integrity_verdict_after_a_sibling_repair_is_accepted_without_quarantine()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("sibling-repaired-fts.db");
        let wal_path = sidecar_path(&database, "-wal");
        fts_repair_seed(&database, "sibling-repaired", 12)?;

        // A healthy store's full integrity check reports the single "ok" row:
        // that is the already-healthy state, so nothing is rebuilt and no
        // sidecar may be quarantined.
        {
            let store = StateStore::open(&database)?;
            assert!(store.quick_check()?);
            assert!(store.search_index_is_the_only_damage()?);
        }

        // Damage the index, observe the failing quick check, then let a
        // sibling connection repair it before the decision runs: the full
        // check reports "ok" even though this connection's earlier quick
        // check did not, so the decision must accept the store as healthy.
        zero_one_fts_leaf_blob(&database)?;
        let store = StateStore::open(&database)?;
        assert!(!store.quick_check()?);
        {
            let sibling = StateStore::open(&database)?;
            sibling.repair_fts_index()?;
        }
        let findings = {
            let connection = store.lock()?;
            collect_integrity_findings_raw(&connection).storage()?
        };
        assert_eq!(findings, ["ok".to_owned()]);

        let database_before = fs::read(&database)?;
        let wal_before = fs::read(&wal_path)?;
        assert!(store.search_index_is_the_only_damage()?);
        // The healthy verdict short-circuits before any rebuild: the store
        // files are untouched and nothing is quarantined.
        assert_eq!(fs::read(&database)?, database_before);
        assert_eq!(fs::read(&wal_path)?, wal_before);

        let (store, quarantined) = StateStore::verify_open_store(store, &database)?;
        assert!(quarantined.is_none());
        assert!(!directory.path().read_dir()?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().contains(".corrupt."))
        }));
        assert_eq!(
            store
                .load_messages(&SessionId("sibling-repaired".to_owned()))?
                .len(),
            12
        );
        assert_eq!(store.search_sessions("zebra", 100)?.len(), 12);
        Ok(())
    }

    #[test]
    fn repair_fts_index_if_damaged_skips_a_healthy_index_and_repairs_damage_once()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("conditional-fts-repair.db");
        fts_repair_seed(&database, "conditional-fts-repair", 12)?;
        let store = StateStore::open(&database)?;

        // A healthy index is only checked, never dropped or refilled.
        assert!(!store.repair_fts_index_if_damaged()?);
        assert_eq!(store.search_sessions("zebra", 100)?.len(), 12);

        // A missing sync trigger makes the index incomplete even while the
        // inverted index itself still passes FTS5's integrity check.
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch("DROP TRIGGER messages_fts_after_insert;")
                .storage()?;
        }
        assert!(store.repair_fts_index_if_damaged()?);
        assert!(!store.repair_fts_index_if_damaged()?);
        let trigger_count: i64 = {
            let connection = Connection::open(&database).storage()?;
            connection
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name IN \
                     ('messages_fts_after_insert', 'messages_fts_after_delete', \
                     'messages_fts_after_update')",
                    [],
                    |row| row.get(0),
                )
                .storage()?
        };
        assert_eq!(trigger_count, 3);

        // Corrupted FTS shadow blocks are repaired in place, then the next
        // call observes the healthy index and skips the rebuild.
        stomp_fts_shadow_blocks(&database)?;
        assert!(store.repair_fts_index_if_damaged()?);
        assert_eq!(store.search_sessions("zebra", 100)?.len(), 12);
        assert!(!store.repair_fts_index_if_damaged()?);
        Ok(())
    }

    #[test]
    fn mixed_fts_and_non_fts_damage_never_bypasses_the_wal_quarantine_path() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("mixed-damage.db");
        fts_repair_seed(&database, "mixed-damage", 12)?;
        zero_one_fts_leaf_blob(&database)?;
        orphan_non_fts_pages(&database)?;

        // The store opens on the damaged database and its quick check
        // fails, but the damage is mixed: no in-place repair may declare
        // the store healthy and skip the WAL quarantine path.
        let store = StateStore::open(&database)?;
        assert!(!store.quick_check()?);
        assert!(!store.search_index_is_the_only_damage()?);
        drop(store);

        // End to end the quarantine path runs (and, with the damage baked
        // into the main file, surfaces the unrecoverable corruption as an
        // error) instead of returning a silently "repaired" store.
        assert!(matches!(
            StateStore::open_with_wal_quarantine(&database),
            Err(HermesError::Storage(_))
        ));

        // Nothing was repaired or lost: every message survives and both the
        // FTS and the non-FTS damage are still reported.
        {
            let connection = Connection::open(&database).storage()?;
            let messages: i64 = connection
                .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
                .storage()?;
            assert_eq!(messages, 12);
            let findings = collect_integrity_findings(&connection)?;
            assert!(
                findings
                    .iter()
                    .any(|finding| finding.contains("never used")),
                "the non-FTS damage must still be reported"
            );
            assert!(
                findings.iter().any(|finding| is_fts_index_finding(finding)),
                "the FTS damage must still be reported"
            );
        }
        Ok(())
    }

    #[test]
    fn legacy_store_with_damaged_fts_migrates_and_repairs_cleanly() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("legacy-damaged-fts.db");
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (1);
                 CREATE TABLE sessions (
                     id TEXT PRIMARY KEY, title TEXT NOT NULL, platform TEXT NOT NULL,
                     provider TEXT NOT NULL, model TEXT NOT NULL, cwd TEXT NOT NULL,
                     parent_session_id TEXT NULL,
                     input_tokens INTEGER NOT NULL DEFAULT 0,
                     output_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                     reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                     message_count INTEGER NOT NULL DEFAULT 0,
                     created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                 );
                 CREATE TABLE messages (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                     seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                     reasoning TEXT NULL, tool_calls_json TEXT NULL, tool_call_id TEXT NULL,
                     tool_name TEXT NULL, created_at TEXT NOT NULL
                 );
                 CREATE VIRTUAL TABLE messages_fts USING fts5(
                     session_id UNINDEXED, content, tokenize='porter unicode61'
                 );
                 CREATE TABLE cron_jobs (
                     id TEXT PRIMARY KEY, name TEXT NOT NULL, schedule TEXT NOT NULL,
                     prompt TEXT NOT NULL, platform TEXT NOT NULL, target TEXT NULL,
                     enabled INTEGER NOT NULL DEFAULT 1, next_run_at TEXT NULL,
                     last_run_at TEXT NULL, last_status TEXT NULL, created_at TEXT NOT NULL
                 );
                 CREATE INDEX idx_sessions_updated_at ON sessions(updated_at DESC);
                 INSERT INTO sessions(
                     id, title, platform, provider, model, cwd, created_at, updated_at
                 ) VALUES (
                     'legacy-fts', 'Legacy', 'cli', 'test', 'test', '/',
                     '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z'
                 );
                 INSERT INTO messages(session_id, seq, role, content, created_at) VALUES
                     ('legacy-fts', 1, 'user', 'legacy zebra one', '2026-01-01T00:00:00Z'),
                     ('legacy-fts', 2, 'user', 'legacy zebra two', '2026-01-01T00:00:00Z');
                 INSERT INTO messages_fts(rowid, session_id, content)
                     SELECT id, session_id, content FROM messages;",
                )
                .storage()?;
        }
        stomp_fts_shadow_blocks(&database)?;

        // The migration itself never reads the damaged index, so an older
        // schema store opens and migrates cleanly.
        let store = StateStore::open(&database)?;
        {
            let connection = Connection::open(&database).storage()?;
            let version: i64 = connection
                .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                    row.get(0)
                })
                .storage()?;
            assert_eq!(version, schema::SCHEMA_VERSION);
        }
        // Searching the damaged index repairs it and finds every message.
        let hits = store.search_sessions("zebra", 10)?;
        assert_eq!(hits.len(), 2);
        assert_eq!(
            store
                .load_messages(&SessionId("legacy-fts".to_owned()))?
                .iter()
                .map(|message| message.content.clone())
                .collect::<Vec<_>>(),
            vec!["legacy zebra one".to_owned(), "legacy zebra two".to_owned()]
        );
        assert!(store.quick_check()?);
        Ok(())
    }

    #[test]
    fn concurrent_opens_of_a_fresh_database_all_succeed() -> HermesResult<()> {
        use std::sync::{Arc, Barrier};

        const OPENERS: usize = 8;
        const ROUNDS: usize = 8;
        let directory = tempfile::tempdir()?;
        for round in 0..ROUNDS {
            let database = directory
                .path()
                .join(format!("concurrent-fresh-{round}.db"));
            let barrier = Arc::new(Barrier::new(OPENERS));
            let handles: Vec<_> = (0..OPENERS)
                .map(|index| {
                    let barrier = Arc::clone(&barrier);
                    let database = database.clone();
                    thread::spawn(move || -> HermesResult<()> {
                        barrier.wait();
                        let store = StateStore::open(&database)?;
                        let session_id = SessionId(format!("racer-{index}"));
                        store
                            .create_session(&fts_repair_test_session(&format!("racer-{index}")))?;
                        store.append_message(
                            &session_id,
                            &Message::user(format!("racer {index} zebra note")),
                        )?;
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle.join().map_err(|_| {
                    HermesError::Storage(format!("opener thread panicked in round {round}"))
                })??;
            }

            let store = StateStore::open(&database)?;
            let hits = store.search_sessions("zebra", 100)?;
            assert_eq!(hits.len(), OPENERS, "round {round}");
            assert!(store.quick_check()?, "round {round}");
        }
        Ok(())
    }

    #[test]
    fn concurrent_opens_migrate_a_legacy_database_cleanly() -> HermesResult<()> {
        use std::sync::{Arc, Barrier};

        const OPENERS: usize = 8;
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("concurrent-legacy.db");
        {
            let connection = Connection::open(&database).storage()?;
            connection
                .execute_batch(
                    "CREATE TABLE schema_version (version INTEGER PRIMARY KEY);
                 INSERT INTO schema_version(version) VALUES (1);
                 CREATE TABLE sessions (
                     id TEXT PRIMARY KEY, title TEXT NOT NULL, platform TEXT NOT NULL,
                     provider TEXT NOT NULL, model TEXT NOT NULL, cwd TEXT NOT NULL,
                     parent_session_id TEXT NULL,
                     input_tokens INTEGER NOT NULL DEFAULT 0,
                     output_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                     cache_write_tokens INTEGER NOT NULL DEFAULT 0,
                     reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                     message_count INTEGER NOT NULL DEFAULT 0,
                     created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                 );
                 CREATE TABLE cron_jobs (
                     id TEXT PRIMARY KEY, name TEXT NOT NULL, schedule TEXT NOT NULL,
                     prompt TEXT NOT NULL, platform TEXT NOT NULL, target TEXT NULL,
                     enabled INTEGER NOT NULL DEFAULT 1, next_run_at TEXT NULL,
                     last_run_at TEXT NULL, last_status TEXT NULL, created_at TEXT NOT NULL
                 );
                 CREATE INDEX idx_sessions_updated_at ON sessions(updated_at DESC);
                 INSERT INTO sessions(
                     id, title, platform, provider, model, cwd, created_at, updated_at
                 ) VALUES ('kept', 'Kept', 'cli', 'test', 'test', '/',
                           '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');",
                )
                .storage()?;
        }

        // Every opener migrates the same legacy file at once; a schema race
        // must be retried, never surfaced as a permanent open failure.
        let barrier = Arc::new(Barrier::new(OPENERS));
        let handles: Vec<_> = (0..OPENERS)
            .map(|_| {
                let barrier = Arc::clone(&barrier);
                let database = database.clone();
                thread::spawn(move || {
                    barrier.wait();
                    let store = StateStore::open(&database)?;
                    if !store.quick_check()? {
                        return Err(HermesError::Storage(
                            "legacy database reported damage after a concurrent open".to_owned(),
                        ));
                    }
                    Ok(())
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| HermesError::Storage("opener thread panicked".to_owned()))??;
        }

        let store = StateStore::open(&database)?;
        assert!(store.get_session(&SessionId("kept".to_owned()))?.is_some());
        let connection = Connection::open(&database).storage()?;
        let version: i64 = connection
            .query_row("SELECT MAX(version) FROM schema_version", [], |row| {
                row.get(0)
            })
            .storage()?;
        let versions: i64 = connection
            .query_row("SELECT COUNT(*) FROM schema_version", [], |row| row.get(0))
            .storage()?;
        assert_eq!(version, schema::SCHEMA_VERSION);
        assert_eq!(versions, schema::SCHEMA_VERSION);
        Ok(())
    }

    #[test]
    fn transient_schema_race_classifier_matches_only_wait_and_retry_errors() {
        for message in [
            "database is locked",
            "database is busy",
            "database table is locked",
            "database schema has changed",
            "vtable constructor failed: messages_fts",
            "table messages_fts_data already exists",
            "Error code 17: database schema has changed",
        ] {
            assert!(
                is_transient_schema_race(&HermesError::Storage(message.to_owned())),
                "{message} should classify as a transient schema race"
            );
        }
        for error in [
            HermesError::Storage("database disk image is malformed".to_owned()),
            HermesError::Storage("file is not a database".to_owned()),
            HermesError::Storage("unable to open database file".to_owned()),
            HermesError::Storage("disk I/O error".to_owned()),
            HermesError::Security("database is locked".to_owned()),
            HermesError::Validation("already exists".to_owned()),
        ] {
            assert!(!is_transient_schema_race(&error));
        }
    }

    #[test]
    fn stalled_writer_wait_is_bounded_by_lateness_and_original_patience() {
        use std::time::Duration;

        assert_eq!(
            stalled_writer_wait(Duration::from_secs(20), Duration::from_millis(999)),
            None
        );
        assert_eq!(
            stalled_writer_wait(Duration::from_secs(20), Duration::from_millis(1_250)),
            Some(Duration::from_millis(1_250))
        );
        assert_eq!(
            stalled_writer_wait(Duration::from_millis(250), Duration::from_secs(30)),
            Some(Duration::from_millis(250))
        );
        assert_eq!(
            stalled_writer_wait(Duration::from_secs(1), Duration::from_secs(1)),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn writer_lock_patience_acquires_on_the_retry_after_a_stalled_wake() {
        use std::cell::{Cell, RefCell};
        use std::time::{Duration, Instant};

        let lock = Mutex::new(());
        let mut held = Some(
            lock.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let base = Instant::now();
        let elapsed = Cell::new(Duration::ZERO);
        let waits = RefCell::new(Vec::new());
        let mut now = || base + elapsed.get();
        let mut wait = |duration: Duration| {
            waits.borrow_mut().push(duration);
            elapsed.set(elapsed.get() + duration + Duration::from_secs(2));
            drop(held.take());
        };
        let outcome = lock_until_with(&lock, base + Duration::from_millis(25), &mut now, &mut wait);
        assert!(matches!(outcome, WriterLockOutcome::Acquired(_)));
        assert_eq!(waits.borrow().len(), 1);
        assert_eq!(waits.borrow()[0], Duration::from_millis(10));
    }

    #[test]
    fn writer_lock_patience_does_not_extend_an_ordinary_timeout() {
        use std::cell::{Cell, RefCell};
        use std::time::{Duration, Instant};

        let lock = Mutex::new(());
        let _held = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base = Instant::now();
        let elapsed = Cell::new(Duration::ZERO);
        let waits = RefCell::new(Vec::new());
        let mut now = || base + elapsed.get();
        let mut wait = |duration: Duration| {
            waits.borrow_mut().push(duration);
            elapsed.set(elapsed.get() + duration);
        };
        let outcome = lock_until_with(&lock, base + Duration::from_millis(25), &mut now, &mut wait);
        assert!(matches!(outcome, WriterLockOutcome::TimedOut));
        let waits = waits.borrow();
        assert_eq!(waits.len(), 3);
        assert_eq!(
            waits.iter().copied().sum::<Duration>(),
            Duration::from_millis(25)
        );
    }

    #[test]
    fn writer_lock_patience_allows_one_bounded_extra_wait_after_a_stall() {
        use std::cell::{Cell, RefCell};
        use std::time::{Duration, Instant};

        let lock = Mutex::new(());
        let _held = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let base = Instant::now();
        let elapsed = Cell::new(Duration::ZERO);
        let waits = RefCell::new(Vec::new());
        let mut now = || base + elapsed.get();
        let mut wait = |duration: Duration| {
            waits.borrow_mut().push(duration);
            elapsed.set(elapsed.get() + duration + Duration::from_secs(2));
        };
        let patience = Duration::from_millis(5);
        let outcome = lock_until_with(&lock, base + patience, &mut now, &mut wait);
        assert!(matches!(outcome, WriterLockOutcome::TimedOut));
        let waits = waits.borrow();
        assert_eq!(waits.len(), 2);
        assert_eq!(waits[0], patience);
        assert_eq!(waits[1], patience);
    }

    #[test]
    fn open_race_backoff_is_bounded_and_jittered() {
        for attempt in 1..=OPEN_RACE_RETRY_ATTEMPTS {
            let backoff = open_race_backoff(attempt).as_millis();
            let base = u128::from(OPEN_RACE_BACKOFF_MS.saturating_mul(attempt));
            assert!(backoff >= base);
            assert!(backoff <= base + base / 2);
        }
    }

    #[test]
    fn fts_index_finding_classifier_matches_only_this_stores_search_index() {
        for finding in [
            "malformed inverted index for FTS5 table main.messages_fts",
            "malformed inverted index for FTS5 table MAIN.messages_fts",
            "fts5: corruption found reading blob 11 from table \"messages_fts\"",
            "fts5: corruption on page 2, segment 3, table \"messages_fts\"",
        ] {
            assert!(is_fts_index_finding(finding), "{finding} should match");
        }
        for finding in [
            "ok",
            "row 5 missing from index idx_messages_session_seq",
            "Page 4 is never used",
            "malformed inverted index for FTS5 table main.other_fts",
            "fts5: corruption found reading blob 11 from table \"other_fts\"",
            "malformed inverted index for FTS5 table messages_fts",
            // Attached and temporary schemas never own this store's index.
            "malformed inverted index for FTS5 table aux.messages_fts",
            "malformed inverted index for FTS5 table temp.messages_fts",
            "fts5: corruption found reading blob 11 from table \"aux.messages_fts\"",
            "fts5: corruption found reading blob 11 from table \"temp.messages_fts\"",
        ] {
            assert!(!is_fts_index_finding(finding), "{finding} must not match");
        }
    }

    #[test]
    fn is_own_fts5_virtual_table_matches_only_this_stores_exact_fts5_ddl() {
        // This schema's own DDL, in every spelling SQLite preserves for it:
        // with and without `IF NOT EXISTS`, rewrapped, recased, and with the
        // statement's trailing semicolon.
        assert!(is_own_fts5_virtual_table(schema::FTS_VIRTUAL_TABLE_SQL));
        for sql in [
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                session_id UNINDEXED,
                content,
                tokenize='porter unicode61'
            )",
            "create virtual table if not exists messages_fts using fts5(\
             session_id unindexed, content, tokenize='porter unicode61');",
        ] {
            assert!(is_own_fts5_virtual_table(sql), "{sql} is our own DDL");
        }
        // A same-named table that is not this schema's exact FTS5 virtual
        // table is refused: wrong module, wrong or extra columns, missing
        // options, or not a virtual table at all.
        for sql in [
            // The two foreign modules the review called out.
            "CREATE VIRTUAL TABLE messages_fts USING fts5(payload)",
            "CREATE VIRTUAL TABLE messages_fts USING fts5vocab(messages_fts, row)",
            "CREATE VIRTUAL TABLE messages_fts USING fts5vocab(other_fts, row)",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                session_id UNINDEXED,
                content,
                tokenize='porter unicode61',
                prefix='2 3'
            )",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(session_id UNINDEXED, content)",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                session_id UNINDEXED, content, tokenize='porter'
            )",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                session_id, content, tokenize='porter unicode61'
            )",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                content, session_id UNINDEXED, tokenize='porter unicode61'
            )",
            "CREATE VIRTUAL TABLE messages_fts USING fts5(
                session_id UNINDEXED, content, extra, tokenize='porter unicode61'
            )",
            "CREATE VIRTUAL TABLE other_fts USING fts5(
                session_id UNINDEXED, content, tokenize='porter unicode61'
            )",
            "CREATE TABLE messages_fts(payload TEXT)",
        ] {
            assert!(!is_own_fts5_virtual_table(sql), "{sql} must be refused");
        }
    }

    #[test]
    fn is_own_fts5_shadow_table_matches_only_sqlites_fts5_shadow_ddl() {
        // SQLite's own stored DDL, its bare-name spelling, and the same
        // shapes under `main.` are admitted.
        for (shadow, sql) in [
            (
                "messages_fts_data",
                "CREATE TABLE 'messages_fts_data'(id INTEGER PRIMARY KEY, block BLOB)",
            ),
            (
                "messages_fts_data",
                "CREATE TABLE messages_fts_data(id INTEGER PRIMARY KEY, block BLOB)",
            ),
            (
                "messages_fts_idx",
                "CREATE TABLE 'messages_fts_idx'(segid, term, pgno, PRIMARY KEY(segid, \
                 term)) WITHOUT ROWID",
            ),
            (
                "messages_fts_content",
                "CREATE TABLE 'messages_fts_content'(id INTEGER PRIMARY KEY, c0, c1)",
            ),
            (
                "messages_fts_docsize",
                "CREATE TABLE 'messages_fts_docsize'(id INTEGER PRIMARY KEY, sz BLOB)",
            ),
            (
                "messages_fts_config",
                "CREATE TABLE 'messages_fts_config'(k PRIMARY KEY, v) WITHOUT ROWID",
            ),
            (
                "messages_fts_config",
                "create table main.'messages_fts_config'(k primary key, v) without rowid",
            ),
        ] {
            assert!(is_own_fts5_shadow_table(shadow, sql), "{sql} is our shadow");
        }
        // Foreign shapes squatting on the exact names are refused.
        for (shadow, sql) in [
            // The review's foreign shadow table.
            (
                "messages_fts_data",
                "CREATE TABLE messages_fts_data(note TEXT)",
            ),
            (
                "messages_fts_data",
                "CREATE TABLE 'messages_fts_data'(id INTEGER PRIMARY KEY, note TEXT)",
            ),
            (
                "messages_fts_idx",
                "CREATE TABLE 'messages_fts_idx'(segid, term, pgno)",
            ),
            (
                "messages_fts_content",
                "CREATE TABLE 'messages_fts_content'(id INTEGER PRIMARY KEY, c0)",
            ),
            // Wrong shadow name for the given shape.
            (
                "messages_fts_docsize",
                "CREATE TABLE 'messages_fts_docsize'(id INTEGER PRIMARY KEY, block BLOB)",
            ),
            (
                "messages_fts_config",
                "CREATE TABLE 'messages_fts_config'(k PRIMARY KEY, v)",
            ),
            // Not a CREATE TABLE header at all.
            ("messages_fts_data", "CREATE INDEX messages_fts_data(id)"),
            (
                "messages_fts_data",
                "CREATE VIEW messages_fts_data AS SELECT 1",
            ),
        ] {
            assert!(
                !is_own_fts5_shadow_table(shadow, sql),
                "{sql} must be refused"
            );
        }
    }

    #[test]
    fn is_own_fts_trigger_matches_only_this_stores_messages_sync_triggers() {
        // The schema's own trigger DDL, as SQLite stores it (no
        // `IF NOT EXISTS`, no trailing semicolon) and recased.
        for (trigger, canonical) in [
            (
                "messages_fts_after_insert",
                schema::FTS_TRIGGER_AFTER_INSERT_SQL,
            ),
            (
                "messages_fts_after_delete",
                schema::FTS_TRIGGER_AFTER_DELETE_SQL,
            ),
            (
                "messages_fts_after_update",
                schema::FTS_TRIGGER_AFTER_UPDATE_SQL,
            ),
        ] {
            assert!(is_own_fts_trigger(trigger, canonical));
            let recased = canonical.to_ascii_lowercase();
            assert!(is_own_fts_trigger(trigger, &recased));
        }
        // An equivalent legacy spelling that still syncs `messages_fts` on
        // `messages` is admitted (the caller verifies `tbl_name`).
        assert!(is_own_fts_trigger(
            "messages_fts_after_delete",
            "CREATE TRIGGER messages_fts_after_delete AFTER DELETE ON messages
             BEGIN DELETE FROM messages_fts WHERE rowid = old.id; END"
        ));
        // Object names carrying a `main.` schema qualifier or one pair of
        // surrounding quote characters still name the same objects.
        assert!(is_own_fts_trigger(
            "messages_fts_after_insert",
            "CREATE TRIGGER \"messages_fts_after_insert\"
             AFTER INSERT ON main.messages
             BEGIN
                 INSERT INTO \"messages_fts\"(rowid, session_id, content)
                 VALUES (new.id, new.session_id, new.content);
             END"
        ));
        // Foreign bodies and unrelated tables are refused.
        for (trigger, sql) in [
            // The review's foreign trigger on another table.
            (
                "messages_fts_after_insert",
                "CREATE TRIGGER messages_fts_after_insert AFTER INSERT ON audit_log
                 BEGIN INSERT INTO audit_log VALUES(1); END",
            ),
            (
                "messages_fts_after_insert",
                "CREATE TRIGGER messages_fts_after_insert AFTER INSERT ON messages
                 BEGIN INSERT INTO audit_log VALUES(1); END",
            ),
            // A trigger whose body merely references `messages_fts` while
            // auditing into a foreign table: referencing the index is not
            // ownership of the trigger.
            (
                "messages_fts_after_insert",
                "CREATE TRIGGER messages_fts_after_insert AFTER INSERT ON messages
                 BEGIN
                     INSERT INTO audit_log
                     SELECT content FROM messages_fts WHERE rowid = new.id;
                 END",
            ),
            (
                "messages_fts_after_delete",
                "CREATE TRIGGER messages_fts_after_delete AFTER DELETE ON messages
                 BEGIN DELETE FROM messages_fts_backup WHERE rowid = old.id; END",
            ),
        ] {
            assert!(!is_own_fts_trigger(trigger, sql), "{sql} must be refused");
        }
    }

    #[cfg(unix)]
    #[test]
    fn fts_repair_preserves_symlink_refusal_and_wal_quarantine_invariants() -> HermesResult<()> {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()?;
        let database = directory.path().join("damaged.db");
        fts_repair_seed(&database, "damaged", 12)?;
        zero_one_fts_leaf_blob(&database)?;
        let db_link = directory.path().join("linked.db");
        symlink(&database, &db_link)?;

        // The symlinked path is refused before anything opens or repairs, and
        // nothing is quarantined beside the damaged store itself.
        assert!(matches!(
            StateStore::open_with_wal_quarantine(&db_link),
            Err(HermesError::Security(_))
        ));
        assert!(!directory.path().read_dir()?.any(|entry| {
            entry.is_ok_and(|entry| entry.file_name().to_string_lossy().contains(".corrupt."))
        }));
        // The damaged target is untouched: no repair ran through the link.
        {
            let connection = Connection::open(&database).storage()?;
            let verdict: String = connection
                .query_row("PRAGMA quick_check(1)", [], |row| row.get(0))
                .storage()?;
            assert_ne!(verdict, "ok");
            let messages: i64 = connection
                .query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))
                .storage()?;
            assert_eq!(messages, 12);
        }
        Ok(())
    }

    fn snapshot_test_error(message: &str) -> HermesError {
        HermesError::Storage(message.to_owned())
    }

    fn seed_snapshot_session(
        store: &StateStore,
        id: &str,
        parent: Option<&str>,
        usage: TokenUsage,
    ) -> HermesResult<()> {
        let id = SessionId(id.to_owned());
        store.create_session(&SessionMetadata {
            id: id.clone(),
            title: format!("Snapshot fixture {id}"),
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
        })?;
        if usage != TokenUsage::default() {
            store.update_session_usage(&id, usage, 0)?;
        }
        Ok(())
    }

    type SnapshotRows = (
        Option<SessionMetadata>,
        Vec<SessionMetadata>,
        Vec<SessionMetadata>,
    );

    fn read_client_snapshot(store: &StateStore) -> HermesResult<SnapshotRows> {
        let root = store.get_session_snapshot(&SessionId("root".to_owned()))?;
        let listed = store.list_sessions_snapshot(50, 0)?;
        let children = store.list_child_sessions_snapshot(&SessionId("root".to_owned()))?;
        Ok((root, listed, children))
    }

    #[test]
    fn watch_snapshot_reads_use_the_bounded_timeout_and_never_the_writer_lock() -> HermesResult<()>
    {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("watch-timeout.db");
        let store = StateStore::open(&database)?;
        seed_snapshot_session(&store, "root", None, TokenUsage::default())?;

        // WAL readers take the last committed snapshot even while another
        // connection holds an exclusive write transaction, so a WAL fixture
        // cannot exercise the bounded busy timeout. The upstream watcher
        // fixture used a rollback-journal database; switch this store to that
        // journal mode so the reader's SHARED lock really waits (and fails)
        // within the watcher's 50 ms budget.
        let mode: String = store
            .lock()?
            .query_row("PRAGMA journal_mode = DELETE", [], |row| row.get(0))
            .storage()?;
        assert_eq!(mode, "delete", "fixture must use rollback journal mode");

        let lock = Connection::open(&database).storage()?;
        lock.execute_batch("BEGIN EXCLUSIVE").storage()?;
        let started = std::time::Instant::now();
        let result =
            store.list_sessions_watch_snapshot(100, 0, std::time::Duration::from_millis(50));
        let elapsed = started.elapsed();
        assert!(result.is_err(), "a locked store must not answer fresh");
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "watcher read waited {elapsed:?}; it leaked the writer's multi-second lock wait"
        );
        lock.execute_batch("ROLLBACK").storage()?;
        drop(lock);
        let recovered =
            store.list_sessions_watch_snapshot(100, 0, std::time::Duration::from_millis(50))?;
        assert_eq!(recovered.len(), 1);
        Ok(())
    }

    #[test]
    fn client_facing_reads_use_the_committed_snapshot_without_waiting_for_the_writer()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = std::sync::Arc::new(StateStore::open(&directory.path().join("snapshot.db"))?);
        seed_snapshot_session(
            &store,
            "root",
            None,
            TokenUsage {
                input_tokens: 7,
                output_tokens: 2,
                ..TokenUsage::default()
            },
        )?;
        seed_snapshot_session(
            &store,
            "child",
            Some("root"),
            TokenUsage {
                input_tokens: 11,
                output_tokens: 3,
                ..TokenUsage::default()
            },
        )?;

        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder_store = std::sync::Arc::clone(&store);
        let holder = thread::spawn(move || -> HermesResult<()> {
            holder_store.with_writer_locked_for_test(|_connection| {
                let _ = locked_tx.send(());
                let _ = release_rx.recv();
            })
        });
        locked_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .map_err(|_| snapshot_test_error("writer lock was not acquired"))?;

        let reader_store = std::sync::Arc::clone(&store);
        let (read_tx, read_rx) = std::sync::mpsc::channel();
        let reader = thread::spawn(move || {
            let _ = read_tx.send(read_client_snapshot(&reader_store));
        });
        let (root, listed, children) =
            read_rx
                .recv_timeout(std::time::Duration::from_secs(15))
                .map_err(|_| snapshot_test_error("client read waited for the writer"))??;
        let root = root.ok_or_else(|| snapshot_test_error("root row missing"))?;
        assert_eq!(root.usage.input_tokens, 7);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id.as_str(), "root");
        assert_eq!(listed[0].usage.input_tokens, 7);
        assert_eq!(children.len(), 1);
        assert_eq!(children[0].id.as_str(), "child");
        assert_eq!(children[0].usage.input_tokens, 11);

        release_tx
            .send(())
            .map_err(|_| snapshot_test_error("writer release failed"))?;
        holder
            .join()
            .map_err(|_| snapshot_test_error("writer holder panicked"))??;
        reader
            .join()
            .map_err(|_| snapshot_test_error("client reader panicked"))?;
        Ok(())
    }

    #[test]
    fn exact_reader_waits_for_token_accounting_and_reads_committed_totals() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = std::sync::Arc::new(StateStore::open(&directory.path().join("exact.db"))?);
        seed_snapshot_session(&store, "root", None, TokenUsage::default())?;

        let (accounted_tx, accounted_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder_store = std::sync::Arc::clone(&store);
        let holder = thread::spawn(move || -> HermesResult<()> {
            holder_store.with_writer_locked_for_test(|connection| -> HermesResult<()> {
                // Model an in-flight token-accounting batch: the writer holds
                // an uncommitted token delta while the client is answered.
                connection
                    .execute_batch(
                        "BEGIN IMMEDIATE;
                         UPDATE sessions SET input_tokens = 29, output_tokens = 7
                         WHERE id = 'root';",
                    )
                    .storage()?;
                let _ = accounted_tx.send(());
                let _ = release_rx.recv();
                connection.execute_batch("COMMIT;").storage()
            })?
        });
        accounted_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .map_err(|_| snapshot_test_error("token accounting did not run"))?;

        // The committed snapshot cannot include the uncommitted delta.
        let snapshot = store
            .get_session_snapshot(&SessionId("root".to_owned()))?
            .ok_or_else(|| snapshot_test_error("root row missing"))?;
        assert_eq!(snapshot.usage.input_tokens, 0);
        assert_eq!(snapshot.usage.output_tokens, 0);

        let exact_store = std::sync::Arc::clone(&store);
        let (exact_tx, exact_rx) = std::sync::mpsc::channel();
        let exact_thread = thread::spawn(move || {
            let _ = exact_tx.send(exact_store.get_session(&SessionId("root".to_owned())));
        });
        assert!(
            exact_rx
                .recv_timeout(std::time::Duration::from_millis(100))
                .is_err(),
            "the exact reader must wait for the held writer"
        );

        release_tx
            .send(())
            .map_err(|_| snapshot_test_error("writer release failed"))?;
        let exact = exact_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .map_err(|_| snapshot_test_error("exact read did not finish"))??
            .ok_or_else(|| snapshot_test_error("root row missing"))?;
        assert_eq!(exact.usage.input_tokens, 29);
        assert_eq!(exact.usage.output_tokens, 7);

        holder
            .join()
            .map_err(|_| snapshot_test_error("writer holder panicked"))??;
        exact_thread
            .join()
            .map_err(|_| snapshot_test_error("exact reader panicked"))?;
        Ok(())
    }

    #[test]
    fn snapshot_reader_attaches_read_only_to_the_writers_file_during_a_write() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let store = std::sync::Arc::new(StateStore::open(&directory.path().join("wal.db"))?);
        seed_snapshot_session(
            &store,
            "root",
            None,
            TokenUsage {
                input_tokens: 5,
                ..TokenUsage::default()
            },
        )?;

        let (writing_tx, writing_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let holder_store = std::sync::Arc::clone(&store);
        let holder = thread::spawn(move || -> HermesResult<()> {
            holder_store.with_writer_locked_for_test(|connection| -> HermesResult<()> {
                connection
                    .execute_batch(
                        "BEGIN IMMEDIATE;
                         UPDATE sessions SET input_tokens = 41 WHERE id = 'root';",
                    )
                    .storage()?;
                let _ = writing_tx.send(());
                let _ = release_rx.recv();
                connection.execute_batch("COMMIT;").storage()
            })?
        });
        writing_rx
            .recv_timeout(std::time::Duration::from_secs(15))
            .map_err(|_| snapshot_test_error("writer transaction did not start"))?;

        let connection = store
            .snapshot_connection()?
            .ok_or_else(|| snapshot_test_error("snapshot reader fell back to the writer"))?;
        let input_tokens: i64 = connection
            .query_row(
                "SELECT input_tokens FROM sessions WHERE id = 'root'",
                [],
                |row| row.get(0),
            )
            .storage()?;
        assert_eq!(input_tokens, 5);
        let query_only: i64 = connection
            .query_row("PRAGMA query_only", [], |row| row.get(0))
            .storage()?;
        assert_eq!(query_only, 1);
        assert!(connection.execute("DELETE FROM sessions", []).is_err());
        drop(connection);
        for _ in 0..3 {
            let listed = store.list_sessions_snapshot(10, 0)?;
            assert_eq!(listed.len(), 1);
            assert_eq!(listed[0].usage.input_tokens, 5);
        }

        release_tx
            .send(())
            .map_err(|_| snapshot_test_error("writer release failed"))?;
        holder
            .join()
            .map_err(|_| snapshot_test_error("writer holder panicked"))??;
        let committed = store
            .get_session_snapshot(&SessionId("root".to_owned()))?
            .ok_or_else(|| snapshot_test_error("root row missing"))?;
        assert_eq!(committed.usage.input_tokens, 41);
        Ok(())
    }

    /// Open a separate, valid Hermes database carrying the Hermes
    /// `application_id`, so only file identity or `database_id` can tell it
    /// apart from the store under test.
    fn open_foreign_hermes_store(path: &Path) -> HermesResult<StateStore> {
        let foreign = StateStore::open(path)?;
        seed_snapshot_session(&foreign, "intruder", None, TokenUsage::default())?;
        let application_id: i32 = foreign.with_writer_locked_for_test(|connection| {
            connection
                .query_row("PRAGMA application_id", [], |row| row.get(0))
                .storage()
        })??;
        assert_eq!(application_id, schema::HERMES_RUST_APPLICATION_ID);
        Ok(foreign)
    }

    #[cfg(unix)]
    fn create_foreign_hermes_database(path: &Path) -> HermesResult<()> {
        drop(open_foreign_hermes_store(path)?);
        Ok(())
    }

    fn is_security_error<T>(result: &HermesResult<T>) -> bool {
        matches!(result, Err(HermesError::Security(_)))
    }

    #[cfg(unix)]
    fn assert_snapshot_reads_fail_closed(store: &StateStore) {
        let root = SessionId("root".to_owned());
        assert!(
            is_security_error(&store.snapshot_connection()),
            "snapshot connection must fail closed"
        );
        assert!(
            is_security_error(&store.get_session_snapshot(&SessionId("intruder".to_owned()))),
            "session snapshot must fail closed"
        );
        assert!(
            is_security_error(&store.list_sessions_snapshot(10, 0)),
            "session list snapshot must fail closed"
        );
        assert!(
            is_security_error(&store.list_child_sessions_snapshot(&root)),
            "child roster snapshot must fail closed"
        );
        assert!(
            is_security_error(&store.load_messages_page_bounded_snapshot(&root, None, 0, 10, 4096)),
            "transcript page snapshot must fail closed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_reader_fails_closed_when_the_database_file_is_replaced() -> HermesResult<()> {
        use std::os::unix::fs::MetadataExt;

        let directory = tempfile::tempdir()?;
        let live = directory.path().join("live.db");
        let store = StateStore::open(&live)?;
        seed_snapshot_session(&store, "root", None, TokenUsage::default())?;
        assert_eq!(store.list_sessions_snapshot(10, 0)?.len(), 1);

        let replacement = directory.path().join("replacement.db");
        create_foreign_hermes_database(&replacement)?;
        let live_metadata = fs::metadata(&live)?;
        let replacement_metadata = fs::metadata(&replacement)?;
        assert_eq!(replacement_metadata.dev(), live_metadata.dev());
        assert_ne!(replacement_metadata.ino(), live_metadata.ino());
        fs::rename(&replacement, &live)?;

        assert_snapshot_reads_fail_closed(&store);
        let exact = store.list_sessions(10, 0)?;
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].id.as_str(), "root");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_reader_fails_closed_when_the_database_path_becomes_a_symlink() -> HermesResult<()> {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()?;
        let live = directory.path().join("live.db");
        let store = StateStore::open(&live)?;
        seed_snapshot_session(&store, "root", None, TokenUsage::default())?;
        assert_eq!(store.list_sessions_snapshot(10, 0)?.len(), 1);

        let foreign = directory.path().join("foreign.db");
        create_foreign_hermes_database(&foreign)?;
        let moved = directory.path().join("moved.db");
        fs::rename(&live, &moved)?;
        symlink(&foreign, &live)?;
        assert_snapshot_reads_fail_closed(&store);

        // A link back to the writer's own file is refused as well: the path
        // itself must never be a symbolic link.
        fs::remove_file(&live)?;
        symlink(&moved, &live)?;
        assert_snapshot_reads_fail_closed(&store);
        Ok(())
    }

    fn pinned_database_id(store: &StateStore) -> HermesResult<String> {
        store
            .snapshot_target
            .as_ref()
            .map(|target| target.database_id.clone())
            .ok_or_else(|| snapshot_test_error("file-backed store has no snapshot target"))
    }

    fn open_snapshot_handle(path: &Path) -> HermesResult<Connection> {
        let canonical = fs::canonicalize(path)?;
        Connection::open_with_flags(
            &canonical,
            OpenFlags::SQLITE_OPEN_READ_ONLY
                | OpenFlags::SQLITE_OPEN_NO_MUTEX
                | OpenFlags::SQLITE_OPEN_NOFOLLOW,
        )
        .storage()
    }

    #[test]
    fn independent_stores_pin_one_random_database_id_per_database() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let shared = directory.path().join("shared-id.db");
        let first = StateStore::open(&shared)?;
        let second = StateStore::open(&shared)?;
        let first_id = pinned_database_id(&first)?;
        assert_eq!(first_id.len(), 64);
        assert!(first_id.chars().all(|digit| digit.is_ascii_hexdigit()));
        assert_eq!(pinned_database_id(&second)?, first_id);
        let stored_id = first.with_writer_locked_for_test(|connection| {
            schema::read_database_id(connection).storage()
        })??;
        assert_eq!(stored_id.as_deref(), Some(first_id.as_str()));

        // The second store's snapshot reader binds to the shared database.
        seed_snapshot_session(&first, "root", None, TokenUsage::default())?;
        let listed = second.list_sessions_snapshot(10, 0)?;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id.as_str(), "root");

        drop(first);
        drop(second);
        assert_eq!(pinned_database_id(&StateStore::open(&shared)?)?, first_id);
        let other = StateStore::open(&directory.path().join("other-id.db"))?;
        assert_ne!(pinned_database_id(&other)?, first_id);
        assert!(StateStore::open_in_memory()?.snapshot_target.is_none());
        Ok(())
    }

    #[test]
    fn snapshot_binding_refuses_a_foreign_hermes_database_swapped_in_during_the_open()
    -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let live = directory.path().join("live.db");
        let store = StateStore::open(&live)?;
        seed_snapshot_session(&store, "root", None, TokenUsage::default())?;
        let target = store
            .snapshot_target
            .as_ref()
            .ok_or_else(|| snapshot_test_error("file-backed store has no snapshot target"))?;
        assert!(
            target
                .bind_snapshot_connection(open_snapshot_handle(&live)?)?
                .is_some(),
            "the writer's own database must bind"
        );

        // Model the rename-swap window: every path check on the live path
        // passes, but the handle SQLite opened belongs to another valid
        // Hermes database.
        let foreign_path = directory.path().join("foreign.db");
        let foreign = open_foreign_hermes_store(&foreign_path)?;
        let handle = open_snapshot_handle(&foreign_path)?;
        let application_id: i32 = handle
            .query_row("PRAGMA application_id", [], |row| row.get(0))
            .storage()?;
        assert_eq!(application_id, schema::HERMES_RUST_APPLICATION_ID);
        let foreign_id = schema::read_database_id(&handle)
            .storage()?
            .ok_or_else(|| snapshot_test_error("foreign database has no database_id"))?;
        assert_ne!(foreign_id, target.database_id);
        target.verify()?;
        assert!(
            is_security_error(&target.bind_snapshot_connection(handle)),
            "a foreign Hermes database must fail closed"
        );

        let listed = store.list_sessions_snapshot(10, 0)?;
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id.as_str(), "root");
        drop(foreign);
        Ok(())
    }

    #[test]
    fn snapshot_binding_refuses_a_hermes_database_without_a_database_id() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let live = directory.path().join("live.db");
        let store = StateStore::open(&live)?;
        let target = store
            .snapshot_target
            .as_ref()
            .ok_or_else(|| snapshot_test_error("file-backed store has no snapshot target"))?;

        let foreign_path = directory.path().join("unidentified.db");
        let foreign = open_foreign_hermes_store(&foreign_path)?;
        foreign.with_writer_locked_for_test(|connection| {
            connection
                .execute_batch("DELETE FROM store_instance_meta;")
                .storage()
        })??;
        assert!(
            is_security_error(
                &target.bind_snapshot_connection(open_snapshot_handle(&foreign_path)?)
            ),
            "a Hermes database without a database_id row must fail closed"
        );

        foreign.with_writer_locked_for_test(|connection| {
            connection
                .execute_batch("DROP TABLE store_instance_meta;")
                .storage()
        })??;
        assert!(
            is_security_error(
                &target.bind_snapshot_connection(open_snapshot_handle(&foreign_path)?)
            ),
            "a Hermes database without an identity table must fail closed"
        );
        drop(foreign);
        Ok(())
    }

    fn same_epoch_bits(left: f64, right: f64) -> bool {
        left.to_bits() == right.to_bits()
    }

    #[test]
    fn turn_clock_set_heartbeat_and_clear_roundtrip() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-roundtrip".to_owned());
        let mut metadata = session(&session_id.0, None);
        metadata.created_at = OffsetDateTime::UNIX_EPOCH;
        metadata.updated_at = OffsetDateTime::UNIX_EPOCH;
        store.create_session(&metadata)?;
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        let initial = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(initial.turn_started_at, None);

        let start = 1_700_000_000.0;
        let lease = store.set_turn_started_at(&session_id, start)?;
        assert_eq!(lease.session_id(), &session_id);
        assert!(same_epoch_bits(lease.started_at(), start));
        assert_eq!(store.session_turn_started_at(&session_id)?, Some(start));
        let after_set = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(after_set.turn_started_at, Some(start));
        assert!(after_set.updated_at > OffsetDateTime::UNIX_EPOCH);
        let adopted = store.adopt_turn_started_at(&session_id, start)?;
        assert_eq!(adopted, lease);
        assert!(matches!(
            store.adopt_turn_started_at(&session_id, start + 1.0),
            Err(HermesError::Conflict(_))
        ));

        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
                    params![session_id.as_str(), encode_time(OffsetDateTime::UNIX_EPOCH)],
                )
                .storage()?;
        }
        assert!(store.heartbeat_turn_clock(&lease)?);
        let after_heartbeat = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(after_heartbeat.turn_started_at, Some(start));
        assert!(after_heartbeat.updated_at > OffsetDateTime::UNIX_EPOCH);
        assert_eq!(store.session_turn_started_at(&session_id)?, Some(start));

        assert!(store.clear_turn_started_at(&lease)?);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        let after_clear = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(after_clear.turn_started_at, None);
        assert!(!store.clear_turn_started_at(&lease)?);
        assert!(!store.heartbeat_turn_clock(&lease)?);
        assert!(matches!(
            store.adopt_turn_started_at(&session_id, start),
            Err(HermesError::Conflict(_))
        ));
        Ok(())
    }

    #[test]
    fn turn_clock_rejects_non_finite_and_negative_starts() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-validation".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, -0.000_001] {
            assert!(
                matches!(
                    store.set_turn_started_at(&session_id, invalid),
                    Err(HermesError::Validation(_))
                ),
                "accepted invalid turn start {invalid:?}"
            );
        }
        assert_eq!(store.session_turn_started_at(&session_id)?, None);

        let mut invalid_meta = session("turn-clock-invalid-create", None);
        invalid_meta.turn_started_at = Some(-1.0);
        assert!(matches!(
            store.create_session(&invalid_meta),
            Err(HermesError::Validation(_))
        ));
        assert!(store.get_session(&invalid_meta.id)?.is_none());
        Ok(())
    }

    #[test]
    fn stale_lease_clear_never_clears_replacement() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-stale-clear".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        let start = 1_700_000_000.0;
        let first = store.set_turn_started_at(&session_id, start)?;
        let second = store.set_turn_started_at(&session_id, start)?;
        assert!(second.started_at() > first.started_at());
        assert!(same_epoch_bits(second.started_at(), start + 0.000_001));
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(second.started_at())
        );
        assert!(!store.clear_turn_started_at(&first)?);
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(second.started_at())
        );
        assert!(store.clear_turn_started_at(&second)?);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        Ok(())
    }

    #[test]
    fn stale_lease_heartbeat_never_refreshes_replacement() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-stale-heartbeat".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        let first = store.set_turn_started_at(&session_id, 1_700_000_010.0)?;
        let second = store.set_turn_started_at(&session_id, 1_700_000_010.0)?;
        assert!(second.started_at() > first.started_at());
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE sessions SET updated_at = ?2 WHERE id = ?1",
                    params![session_id.as_str(), encode_time(OffsetDateTime::UNIX_EPOCH)],
                )
                .storage()?;
        }
        let before = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(before.updated_at, OffsetDateTime::UNIX_EPOCH);
        assert!(!store.heartbeat_turn_clock(&first)?);
        let unchanged = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(unchanged.updated_at, OffsetDateTime::UNIX_EPOCH);
        assert_eq!(unchanged.turn_started_at, Some(second.started_at()));
        assert!(store.heartbeat_turn_clock(&second)?);
        let refreshed = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert!(refreshed.updated_at > OffsetDateTime::UNIX_EPOCH);
        assert_eq!(refreshed.turn_started_at, Some(second.started_at()));
        Ok(())
    }

    #[test]
    fn stale_lease_cannot_clear_or_heartbeat_same_timestamp_replacement_after_stop()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-aba-after-stop".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        let start = 1_700_000_100.0;
        let lease_a = store.set_turn_started_at(&session_id, start)?;
        assert!(same_epoch_bits(lease_a.started_at(), start));
        store.stop_session(&session_id, "stop requested")?;
        assert!(store.clear_session_stop(&session_id)?);
        // Turn B reuses the exact same start value: the idle transition left
        // the stored clock NULL, so no microsecond bump applies. Only the
        // generation counter separates the two turns.
        let lease_b = store.set_turn_started_at(&session_id, start)?;
        assert!(same_epoch_bits(lease_b.started_at(), start));
        assert!(!store.clear_turn_started_at(&lease_a)?);
        assert!(!store.heartbeat_turn_clock(&lease_a)?);
        let retained = store
            .session_turn_started_at(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert!(same_epoch_bits(retained, start));
        assert!(store.clear_turn_started_at(&lease_b)?);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        Ok(())
    }

    #[test]
    fn stale_lease_cannot_clear_or_heartbeat_same_timestamp_replacement_after_clear()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-aba-after-clear".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        let start = 1_700_000_200.0;
        let lease_a = store.set_turn_started_at(&session_id, start)?;
        assert!(same_epoch_bits(lease_a.started_at(), start));
        assert!(store.clear_turn_started_at(&lease_a)?);
        // The clear left the stored clock NULL, so Turn B's acquire lands the
        // exact same start value again; lease A's generation must no longer
        // match the row.
        let lease_b = store.set_turn_started_at(&session_id, start)?;
        assert!(same_epoch_bits(lease_b.started_at(), start));
        assert!(!store.clear_turn_started_at(&lease_a)?);
        assert!(!store.heartbeat_turn_clock(&lease_a)?);
        let retained = store
            .session_turn_started_at(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert!(same_epoch_bits(retained, start));
        assert!(store.clear_turn_started_at(&lease_b)?);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        Ok(())
    }

    #[test]
    fn stop_session_clears_clock_and_clear_stop_does_not_restore_it() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-stop".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        let lease = store.set_turn_started_at(&session_id, 1_700_000_020.0)?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(lease.started_at())
        );
        let stop = store.stop_session(&session_id, "stop requested")?;
        assert_eq!(stop.reason, "stop requested");
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        let stopped = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(stopped.turn_started_at, None);
        assert!(store.clear_session_stop(&session_id)?);
        assert_eq!(store.session_turn_started_at(&session_id)?, None);
        assert!(store.session_stop(&session_id)?.is_none());
        Ok(())
    }

    #[test]
    fn fork_and_delegated_child_do_not_inherit_a_running_clock() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let source_id = SessionId("turn-clock-fork-source".to_owned());
        store.create_session(&session(&source_id.0, None))?;
        store.append_message(&source_id, &Message::user("fork clock prompt"))?;
        let lease = store.set_turn_started_at(&source_id, 1_700_000_030.0)?;
        let history = store.load_messages(&source_id)?;

        let forked = store.fork_session(&source_id, None)?;
        assert_eq!(forked.turn_started_at, None);
        assert_eq!(store.session_turn_started_at(&forked.id)?, None);
        let history_fork = store.fork_session_from_history(&source_id, None, &history)?;
        assert_eq!(history_fork.turn_started_at, None);
        assert_eq!(store.session_turn_started_at(&history_fork.id)?, None);

        let child = session("turn-clock-delegated-child", Some(&source_id));
        store.create_session(&child)?;
        assert_eq!(child.turn_started_at, None);
        assert_eq!(store.session_turn_started_at(&child.id)?, None);
        assert_eq!(
            store.session_turn_started_at(&source_id)?,
            Some(lease.started_at())
        );
        Ok(())
    }

    #[test]
    fn compression_in_place_preserves_clock() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-compression".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        store.append_message(&session_id, &Message::user("old question"))?;
        store.append_message(
            &session_id,
            &Message::assistant("old answer", None, Vec::new()),
        )?;
        let watermark = store.active_transcript_watermark(&session_id)?;
        let lease = store.set_turn_started_at(&session_id, 1_700_000_040.0)?;
        let holder = "turn-clock-compressor";
        assert!(store.try_acquire_compression_lock(&session_id, holder, 60)?);
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        let outcome = store.replace_messages_in_place_compressed(
            &session_id,
            &summary,
            &[],
            watermark,
            holder,
            "turn clock compaction",
        )?;
        assert!(outcome.archived_rows > 0);
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(lease.started_at())
        );
        let stored = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(stored.turn_started_at, Some(lease.started_at()));

        store.replace_messages_compressed(
            &session_id,
            &[Message::user("compressed transcript")],
            "turn clock replacement",
        )?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(lease.started_at())
        );
        assert!(store.heartbeat_turn_clock(&lease)?);
        assert!(store.clear_turn_started_at(&lease)?);
        Ok(())
    }

    #[test]
    fn compression_continuation_carries_clock_to_child() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let parent_id = SessionId("turn-clock-parent".to_owned());
        store.create_session(&session(&parent_id.0, None))?;
        let lease = store.set_turn_started_at(&parent_id, 1_700_000_050.0)?;
        let child = session("turn-clock-continuation", Some(&parent_id));
        let stored = store.create_compression_continuation(&parent_id, &lease, &child)?;
        assert_eq!(stored.parent_session_id, Some(parent_id.clone()));
        assert_eq!(stored.turn_started_at, Some(lease.started_at()));
        assert_eq!(store.session_turn_started_at(&parent_id)?, None);
        assert_eq!(
            store.session_turn_started_at(&stored.id)?,
            Some(lease.started_at())
        );
        let stop = store
            .session_stop(&parent_id)?
            .ok_or_else(|| HermesError::NotFound(parent_id.0.clone()))?;
        assert_eq!(stop.reason, "compression");
        assert_eq!(
            store.session_continuation_tip(parent_id.as_str())?,
            Some(stored.id.0.clone())
        );
        let adopted = store.adopt_turn_started_at(&stored.id, lease.started_at())?;
        assert_eq!(adopted.session_id(), &stored.id);

        // A parent already ended for another reason cannot hand off its clock.
        let blocked_id = SessionId("turn-clock-blocked-parent".to_owned());
        store.create_session(&session(&blocked_id.0, None))?;
        let blocked_lease = store.set_turn_started_at(&blocked_id, 1_700_000_051.0)?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "INSERT INTO session_stops (session_id, reason, stopped_at)
                     VALUES (?1, ?2, ?3)",
                    params![
                        blocked_id.as_str(),
                        "branched",
                        encode_time(OffsetDateTime::UNIX_EPOCH)
                    ],
                )
                .storage()?;
        }
        let blocked_child = session("turn-clock-blocked-child", Some(&blocked_id));
        assert!(matches!(
            store.create_compression_continuation(&blocked_id, &blocked_lease, &blocked_child),
            Err(HermesError::Conflict(_))
        ));
        assert!(store.get_session(&blocked_child.id)?.is_none());
        assert_eq!(
            store.session_turn_started_at(&blocked_id)?,
            Some(blocked_lease.started_at())
        );
        Ok(())
    }

    #[test]
    fn compression_continuation_child_requires_a_compression_stopped_parent() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;

        // A root session never continues anything.
        let root = session("continuation-root", None);
        store.create_session(&root)?;
        assert!(!store.is_compression_continuation_child(&root.id)?);

        // A compression-stopped parent makes its child a continuation, and
        // the snapshot reader agrees with the exact reader.
        let compressed = SessionId("continuation-compressed".to_owned());
        store.create_session(&session(compressed.as_str(), None))?;
        store.append_message(&compressed, &Message::user("compacted prompt"))?;
        store.stop_session(&compressed, "compression")?;
        let continued = session("continuation-tip", Some(&compressed));
        store.create_session(&continued)?;
        assert!(store.is_compression_continuation_child(&continued.id)?);
        assert!(store.is_compression_continuation_child_snapshot(&continued.id)?);

        // A fork of the compacted session stays a root: it carries no parent
        // link, so it is never a compression continuation.
        let forked = store.fork_session(&compressed, None)?;
        assert_eq!(forked.parent_session_id, None);
        assert!(!store.is_compression_continuation_child(&forked.id)?);
        Ok(())
    }

    #[test]
    fn compression_continuation_child_rejects_other_parent_stops() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        for (parent_id, reason) in [
            ("continuation-reset", Some("session_reset")),
            ("continuation-branch", Some("branched")),
            ("continuation-delegated", Some("delegated")),
            ("continuation-open", None),
        ] {
            let parent = SessionId(parent_id.to_owned());
            store.create_session(&session(parent_id, None))?;
            if let Some(reason) = reason {
                store.stop_session(&parent, reason)?;
            }
            let child = session(&format!("child-of-{parent_id}"), Some(&parent));
            store.create_session(&child)?;
            assert!(
                !store.is_compression_continuation_child(&child.id)?,
                "a {reason:?} parent must not mark a compression continuation"
            );
            assert!(!store.is_compression_continuation_child_snapshot(&child.id)?);
        }
        Ok(())
    }

    #[test]
    fn compression_continuation_child_fails_closed_on_broken_links() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;

        // A parent link that names no stored row is not a continuation.
        let orphan = session(
            "continuation-orphan",
            Some(&SessionId("continuation-absent-parent".to_owned())),
        );
        store.create_session(&orphan)?;
        assert!(!store.is_compression_continuation_child(&orphan.id)?);

        // Empty and whitespace-only parent links are not continuations.
        let mut blank = session("continuation-blank", None);
        blank.parent_session_id = Some(SessionId(String::new()));
        store.create_session(&blank)?;
        assert!(!store.is_compression_continuation_child(&blank.id)?);
        let mut padded = session("continuation-padded", None);
        padded.parent_session_id = Some(SessionId("   ".to_owned()));
        store.create_session(&padded)?;
        assert!(!store.is_compression_continuation_child(&padded.id)?);

        // A session row that does not exist at all is not a continuation.
        assert!(
            !store
                .is_compression_continuation_child(&SessionId("continuation-absent".to_owned()))?
        );

        // The real continuation path marks its child too.
        let parent = SessionId("continuation-lease-parent".to_owned());
        store.create_session(&session(parent.as_str(), None))?;
        let lease = store.set_turn_started_at(&parent, 1_700_000_050.0)?;
        let stored = store.create_compression_continuation(
            &parent,
            &lease,
            &session("continuation-lease-child", None),
        )?;
        assert!(store.is_compression_continuation_child(&stored.id)?);
        assert!(store.is_compression_continuation_child_snapshot(&stored.id)?);
        Ok(())
    }

    #[test]
    fn compression_continuation_child_excludes_marked_fork_children() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;

        // One compression-stopped parent for the real continuation and every
        // marked sibling, so a sibling verdict can never leak onto the parent
        // or onto the continuation beside it.
        let parent = SessionId("marked-fork-parent".to_owned());
        store.create_session(&session(parent.as_str(), None))?;
        store.stop_session(&parent, "compression")?;

        // The real continuation child keeps the ordinary platform label.
        let continued = session("marked-fork-continued", Some(&parent));
        store.create_session(&continued)?;
        assert!(store.is_compression_continuation_child(&continued.id)?);
        assert!(store.is_compression_continuation_child_snapshot(&continued.id)?);

        // Every marked fork/branch/reset/delegate/tool sibling under the
        // exact same compressed parent is a different lineage kind.
        for (child_id, platform) in [
            ("marked-fork-branch", "branch"),
            ("marked-fork-reset", "reset"),
            ("marked-fork-delegate", "delegate"),
            ("marked-fork-subagent", "subagent"),
            ("marked-fork-fork", "fork"),
            ("marked-fork-tool", "tool"),
        ] {
            let mut marked = session(child_id, Some(&parent));
            marked.platform = platform.to_owned();
            store.create_session(&marked)?;
            assert!(
                !store.is_compression_continuation_child(&marked.id)?,
                "a {platform} child of a compression parent is not a continuation"
            );
            assert!(!store.is_compression_continuation_child_snapshot(&marked.id)?);
        }

        // The combined detail read agrees with both single readers.
        let (stored, continued_verdict) = store
            .get_session_with_continuation(&continued.id)?
            .ok_or_else(|| {
                HermesError::Storage("marked-fork parent lost its continuation".to_owned())
            })?;
        assert_eq!(stored.id, continued.id);
        assert!(continued_verdict);
        let (_, marked_verdict) = store
            .get_session_with_continuation(&SessionId("marked-fork-branch".to_owned()))?
            .ok_or_else(|| HermesError::Storage("marked sibling was not stored".to_owned()))?;
        assert!(!marked_verdict);
        Ok(())
    }

    #[test]
    fn compression_continuation_child_trusts_the_durable_lineage_kind() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;

        // A "cli" parent whose pre-existing delegate child inherits the same
        // "cli" platform label: only the durable lineage kind can keep the
        // delegate out of the continuation verdict once the parent stops.
        let mut parent = session("inherited-platform-parent", None);
        parent.platform = "cli".to_owned();
        store.create_session(&parent)?;
        let mut delegate = session("inherited-platform-delegate", Some(&parent.id));
        delegate.platform = "cli".to_owned();
        store.create_session(&delegate)?;
        assert!(store.set_session_lineage_kind(&delegate.id, "delegate")?);

        // The parent is later stopped by compression and gains its real
        // continuation child, also labeled "cli".
        let lease = store.set_turn_started_at(&parent.id, 1_700_000_100.0)?;
        let mut continuation = session("inherited-platform-continued", None);
        continuation.platform = "cli".to_owned();
        let continued = store.create_compression_continuation(&parent.id, &lease, &continuation)?;
        assert_eq!(continued.platform, "cli");
        assert_eq!(continued.parent_session_id, Some(parent.id.clone()));

        // The real continuation is a compression continuation on every
        // reader; the inherited-"cli" delegate sibling is not.
        assert!(store.is_compression_continuation_child(&continued.id)?);
        assert!(store.is_compression_continuation_child_snapshot(&continued.id)?);
        assert!(!store.is_compression_continuation_child(&delegate.id)?);
        assert!(!store.is_compression_continuation_child_snapshot(&delegate.id)?);
        let (_, continued_verdict) = store
            .get_session_with_continuation_snapshot(&continued.id)?
            .ok_or_else(|| HermesError::Storage("snapshot lost the continuation".to_owned()))?;
        assert!(continued_verdict);
        let (_, delegate_verdict) = store
            .get_session_with_continuation_snapshot(&delegate.id)?
            .ok_or_else(|| HermesError::Storage("snapshot lost the delegate".to_owned()))?;
        assert!(!delegate_verdict);

        // "branch" and "reset" lineage kinds on "cli" children also stay
        // unmarked, and a blank lineage kind is rejected.
        for (child_id, lineage_kind) in [
            ("inherited-platform-branch", "branch"),
            ("inherited-platform-reset", "reset"),
        ] {
            let mut marked = session(child_id, Some(&parent.id));
            marked.platform = "cli".to_owned();
            store.create_session(&marked)?;
            assert!(store.set_session_lineage_kind(&marked.id, lineage_kind)?);
            assert!(
                !store.is_compression_continuation_child(&marked.id)?,
                "a {lineage_kind} child of a compression parent is not a continuation"
            );
            assert!(!store.is_compression_continuation_child_snapshot(&marked.id)?);
        }
        assert!(matches!(
            store.set_session_lineage_kind(&delegate.id, "   "),
            Err(HermesError::Validation(_))
        ));
        Ok(())
    }

    #[test]
    fn compression_continuation_child_fails_closed_on_self_parent_cycle() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;

        // A compression-stopped session whose parent link names itself is
        // never its own continuation: the self-parent cycle fails closed
        // even though the "parent" row exists and is compression-stopped.
        let id = SessionId("self-parent-compressed".to_owned());
        let mut cyclic = session(id.as_str(), None);
        cyclic.parent_session_id = Some(id.clone());
        store.create_session(&cyclic)?;
        store.stop_session(&id, "compression")?;

        assert!(!store.is_compression_continuation_child(&id)?);
        assert!(!store.is_compression_continuation_child_snapshot(&id)?);
        let (_, continued) = store
            .get_session_with_continuation(&id)?
            .ok_or_else(|| HermesError::Storage("self-parent row was not stored".to_owned()))?;
        assert!(!continued);
        Ok(())
    }

    #[test]
    fn compression_continuation_snapshot_reads_a_file_backed_wal_database() -> HermesResult<()> {
        let directory = tempfile::tempdir()?;
        let database = directory.path().join("state.db");
        let store = StateStore::open(&database)?;

        // The database really is file-backed WAL, so the snapshot reader
        // below answers through its own read-only connection exactly like a
        // production dashboard reply.
        let journal_mode: String = {
            let connection = store.lock()?;
            connection
                .query_row("PRAGMA journal_mode", [], |row| row.get(0))
                .map_err(|error| HermesError::Storage(error.to_string()))?
        };
        assert_eq!(journal_mode, "wal");

        let parent = SessionId("wal-compressed-parent".to_owned());
        store.create_session(&session(parent.as_str(), None))?;
        store.stop_session(&parent, "compression")?;
        let continued = session("wal-compressed-tip", Some(&parent));
        store.create_session(&continued)?;
        let mut marked = session("wal-marked-child", Some(&parent));
        marked.platform = "tool".to_owned();
        store.create_session(&marked)?;

        // One snapshot connection answers both halves of the detail read.
        let (stored, continued_verdict) = store
            .get_session_with_continuation_snapshot(&continued.id)?
            .ok_or_else(|| HermesError::Storage("snapshot lost the stored tip".to_owned()))?;
        assert_eq!(stored.id, continued.id);
        assert!(continued_verdict);
        let (_, marked_verdict) = store
            .get_session_with_continuation_snapshot(&marked.id)?
            .ok_or_else(|| HermesError::Storage("snapshot lost the marked child".to_owned()))?;
        assert!(!marked_verdict);
        assert!(store.is_compression_continuation_child_snapshot(&continued.id)?);
        assert!(!store.is_compression_continuation_child_snapshot(&marked.id)?);
        assert!(
            store
                .get_session_with_continuation_snapshot(&SessionId("wal-absent".to_owned()))?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn retry_takeback_and_restore_preserve_clock() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-retry".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        store.append_message(&session_id, &Message::user("question to keep"))?;
        store.append_message(
            &session_id,
            &Message::assistant("answer to keep", None, Vec::new()),
        )?;
        let lease = store.set_turn_started_at(&session_id, 1_700_000_060.0)?;
        let takeback = store
            .retry_last_user_turn(&session_id)?
            .ok_or_else(|| HermesError::Storage("retry target was not found".to_owned()))?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(lease.started_at())
        );
        store.restore_retry_takeback(&session_id, &takeback)?;
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(lease.started_at())
        );
        let stored = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(stored.turn_started_at, Some(lease.started_at()));
        assert!(store.heartbeat_turn_clock(&lease)?);
        Ok(())
    }

    #[test]
    fn import_session_atomic_preserves_explicit_clock_but_python_import_sets_none()
    -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let snapshot_id = SessionId("turn-clock-import".to_owned());
        let mut snapshot = session(&snapshot_id.0, None);
        snapshot.turn_started_at = Some(1_700_000_070.0);
        assert!(store.import_session_atomic(&snapshot, &[Message::user("imported")])?);
        let stored = store
            .get_session(&snapshot_id)?
            .ok_or_else(|| HermesError::NotFound(snapshot_id.0.clone()))?;
        assert_eq!(stored.turn_started_at, Some(1_700_000_070.0));
        let adopted = store.adopt_turn_started_at(&snapshot_id, 1_700_000_070.0)?;
        assert_eq!(adopted.session_id(), &snapshot_id);

        let python_id = SessionId("turn-clock-python-import".to_owned());
        let mut python_import = session(&python_id.0, None);
        python_import.turn_started_at = None;
        assert!(store.import_session_atomic(&python_import, &[Message::user("historical")])?);
        let imported = store
            .get_session(&python_id)?
            .ok_or_else(|| HermesError::NotFound(python_id.0.clone()))?;
        assert_eq!(imported.turn_started_at, None);
        assert_eq!(store.session_turn_started_at(&python_id)?, None);

        let invalid_id = SessionId("turn-clock-invalid-import".to_owned());
        let mut invalid = session(&invalid_id.0, None);
        invalid.turn_started_at = Some(f64::NAN);
        assert!(matches!(
            store.import_session_atomic(&invalid, &[]),
            Err(HermesError::Validation(_))
        ));
        assert!(store.get_session(&invalid_id)?.is_none());
        Ok(())
    }

    #[test]
    fn session_columns_roundtrip_turn_started_at() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-columns".to_owned());
        let mut metadata = session(&session_id.0, None);
        metadata.turn_started_at = Some(1_700_000_080.25);
        store.create_session(&metadata)?;
        let stored = store
            .get_session(&session_id)?
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(stored.turn_started_at, Some(1_700_000_080.25));
        assert_eq!(
            store.session_turn_started_at(&session_id)?,
            Some(1_700_000_080.25)
        );
        let listed = store.list_sessions(10, 0)?;
        let row = listed
            .iter()
            .find(|row| row.id == session_id)
            .ok_or_else(|| HermesError::NotFound(session_id.0.clone()))?;
        assert_eq!(row.turn_started_at, Some(1_700_000_080.25));

        let ensured_id = SessionId("turn-clock-ensure".to_owned());
        let mut ensured = session(&ensured_id.0, None);
        ensured.turn_started_at = Some(1_700_000_081.5);
        let (stored_ensured, created) = store.ensure_session_atomic(&ensured, None)?;
        assert!(created);
        assert_eq!(stored_ensured.turn_started_at, Some(1_700_000_081.5));
        Ok(())
    }

    #[test]
    fn invalid_persisted_turn_clock_fails_closed() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("turn-clock-corrupt".to_owned());
        store.create_session(&session(&session_id.0, None))?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "UPDATE sessions SET turn_started_at = -1.0 WHERE id = ?1",
                    params![session_id.as_str()],
                )
                .storage()?;
        }
        assert!(matches!(
            store.get_session(&session_id),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.session_turn_started_at(&session_id),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.set_turn_started_at(&session_id, 1_700_000_090.0),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.adopt_turn_started_at(&session_id, 1_700_000_090.0),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.list_sessions(10, 0),
            Err(HermesError::Storage(_))
        ));
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod webhook_ledger_tests {
    use super::*;

    #[test]
    fn webhook_reply_migration_preserves_rows_and_is_idempotent() {
        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("webhook-replies.db");
        let connection = Connection::open(&database).unwrap();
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
                 ) VALUES ('webhook', 'legacy-event', 'completed', 10, 11);",
            )
            .unwrap();
        drop(connection);

        let store = StateStore::open(&database).unwrap();
        drop(store);
        let store = StateStore::open(&database).unwrap();
        let migrated = store
            .load_webhook_event_reply("webhook", "legacy-event")
            .unwrap();
        assert_eq!(
            migrated,
            Some((
                WebhookEventStatus::Completed,
                "legacy_unknown".to_owned(),
                None,
                None
            ))
        );
        drop(store);

        let connection = Connection::open(&database).unwrap();
        for column in ["reply_json", "delivery_status", "destination"] {
            let count: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM pragma_table_info('webhook_events') WHERE name = ?1",
                    params![column],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(count, 1, "missing migrated column {column}");
        }
        let retained: i64 = connection
            .query_row(
                "SELECT COUNT(*) FROM webhook_events
                 WHERE platform = 'webhook' AND event_id = 'legacy-event'
                   AND status = 'completed' AND created_at = 10 AND updated_at = 11",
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
        assert_eq!(version, crate::schema::SCHEMA_VERSION);
    }

    #[test]
    fn webhook_delivery_status_validation_accepts_historical_states() {
        for status in [
            "pending",
            "persisted",
            "sent",
            "delivered",
            "failed",
            "legacy_unknown",
        ] {
            assert!(validate_webhook_delivery_status(status).is_ok());
        }
        assert!(matches!(
            validate_webhook_delivery_status("unexpected"),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn renewed_webhook_lease_survives_reclaim_while_unrenewed_claim_fails() {
        let store = StateStore::open_in_memory().unwrap();
        for event_id in ["renewed", "unrenewed"] {
            assert_eq!(
                store
                    .claim_webhook_event("webhook", event_id, 100, 600)
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
        }
        assert!(
            store
                .renew_webhook_event_lease("webhook", "renewed", 950)
                .unwrap()
        );

        assert_eq!(
            store
                .reclaim_stale_processing_webhook_events(1_000, 100)
                .unwrap(),
            1
        );
        assert_eq!(
            store
                .webhook_event_status_for_test("webhook", "renewed")
                .unwrap()
                .as_deref(),
            Some("processing")
        );
        assert_eq!(
            store
                .webhook_event_status_for_test("webhook", "unrenewed")
                .unwrap()
                .as_deref(),
            Some("failed")
        );
        assert!(
            !store
                .renew_webhook_event_lease("webhook", "unrenewed", 1_001)
                .unwrap()
        );
    }

    #[test]
    fn webhook_reply_round_trip_status_updates_and_rejects_oversized_json() {
        let store = StateStore::open_in_memory().unwrap();
        let destination = SessionId("principal-1".to_owned());
        assert_eq!(
            store
                .claim_webhook_event("webhook", "reply-event", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            store
                .load_webhook_event_reply("webhook", "reply-event")
                .unwrap()
                .is_none(),
            "processing events have no durable reply"
        );
        let reply = r#"{"response":"saved","usage":{}}"#;
        assert!(
            store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "reply-event",
                    WebhookEventStatus::Completed,
                    101,
                    Some(reply),
                    "persisted",
                    &destination,
                )
                .unwrap()
        );
        assert_eq!(
            store
                .load_webhook_event_reply("webhook", "reply-event")
                .unwrap(),
            Some((
                WebhookEventStatus::Completed,
                "persisted".to_owned(),
                Some(reply.to_owned()),
                Some(destination.to_string())
            ))
        );
        assert!(
            !store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "reply-event",
                    WebhookEventStatus::Completed,
                    102,
                    Some(r#"{"response":"replacement"}"#),
                    "persisted",
                    &destination,
                )
                .unwrap()
        );
        assert!(
            store
                .mark_webhook_delivery_status("webhook", "reply-event", "sent")
                .unwrap()
        );
        assert_eq!(
            store
                .load_webhook_event_reply("webhook", "reply-event")
                .unwrap()
                .map(|(_, delivery_status, _, _)| delivery_status),
            Some("sent".to_owned())
        );
        let updated_at: i64 = store
            .connection
            .lock()
            .unwrap()
            .query_row(
                "SELECT updated_at FROM webhook_events
                 WHERE platform = 'webhook' AND event_id = 'reply-event'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(updated_at > 101);
        assert!(
            !store
                .mark_webhook_delivery_status("webhook", "missing", "sent")
                .unwrap()
        );

        assert_eq!(
            store
                .claim_webhook_event("webhook", "oversized-event", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        let oversized = format!(r#"{{"response":"{}"}}"#, "x".repeat(256 * 1024));
        let error = store
            .finish_webhook_event_with_reply(
                "webhook",
                "oversized-event",
                WebhookEventStatus::Completed,
                101,
                Some(&oversized),
                "persisted",
                &destination,
            )
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        assert!(
            store
                .load_webhook_event_reply("webhook", "oversized-event")
                .unwrap()
                .is_none(),
            "oversized JSON must not truncate or finish the event"
        );
    }

    #[test]
    fn webhook_event_per_platform_quota_isolates_platforms_and_v6_index_exists() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("ledger.db");
        let store = StateStore::open(&db).unwrap();
        for id in ["s-1", "s-2"] {
            assert_eq!(
                store
                    .claim_webhook_event_with_caps("slack", id, 100, 600, 5, 2)
                    .unwrap(),
                WebhookEventClaim::Claimed
            );
            assert!(
                store
                    .finish_webhook_event("slack", id, WebhookEventStatus::Completed, 101)
                    .unwrap()
            );
        }
        // Slack hits its per-platform quota (2) even though global cap is 5; unexpired rows stay intact.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("slack", "s-3", 200, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::CapacityExceeded
        );
        // Another platform still has quota.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("telegram", "t-1", 200, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        // Once Slack's rows expire, they are pruned and Slack can claim again.
        assert_eq!(
            store
                .claim_webhook_event_with_caps("slack", "s-3", 701, 600, 5, 2)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        drop(store);

        let conn = Connection::open(&db).unwrap();
        let idx_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'idx_webhook_events_status_created_at'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(idx_count, 1);

        let mut stmt = conn
            .prepare(
                "EXPLAIN QUERY PLAN SELECT rowid FROM webhook_events WHERE status = 'processing' AND created_at < 500 ORDER BY created_at ASC LIMIT 100",
            )
            .unwrap();
        let plan: String = stmt
            .query_map([], |row| row.get::<_, String>(3))
            .unwrap()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            plan.contains("idx_webhook_events_status_created_at"),
            "expected composite status/created_at index in plan:\n{plan}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod hs18_19_tests {
    use std::sync::{Arc, Barrier};
    use std::thread;

    use super::*;

    fn sample_job(id: &str, target: Option<&str>, next_run_at: OffsetDateTime) -> CronJobRecord {
        CronJobRecord {
            id: id.to_owned(),
            name: id.to_owned(),
            schedule: "* * * * *".to_owned(),
            prompt: "ping".to_owned(),
            platform: "cli".to_owned(),
            target: target.map(ToOwned::to_owned),
            enabled: true,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: next_run_at,
        }
    }

    fn sample_run(job_id: &str, at: OffsetDateTime, summary: &str) -> CronRunRecord {
        CronRunRecord {
            id: 0,
            job_id: job_id.to_owned(),
            started_at: at,
            finished_at: Some(at),
            status: "success".to_owned(),
            summary: summary.to_owned(),
        }
    }

    fn cron_schedule_generation(store: &StateStore, id: &str) -> i64 {
        let connection = store.lock().unwrap();
        connection
            .query_row(
                "SELECT schedule_generation FROM cron_jobs WHERE id = ?1",
                params![id],
                |row| row.get(0),
            )
            .unwrap()
    }

    fn sample_session(id: &str, title: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: title.to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    #[test]
    fn set_cron_job_enabled_preserves_execution_metadata_and_increments_generation() {
        let store = StateStore::open_in_memory().unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let last_run_at = now - TimeDuration::minutes(1);
        let mut job = sample_job("j1", None, now);
        job.last_run_at = Some(last_run_at);
        job.last_status = Some("failed".to_owned());
        store.upsert_cron_job(&job).unwrap();
        let generation = cron_schedule_generation(&store, "j1");

        assert!(store.set_cron_job_enabled("j1", false, None).unwrap());

        let updated = store.get_cron_job("j1").unwrap().unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.next_run_at, None);
        assert_eq!(updated.last_run_at, Some(last_run_at));
        assert_eq!(updated.last_status.as_deref(), Some("failed"));
        assert_eq!(cron_schedule_generation(&store, "j1"), generation + 1);
    }

    #[test]
    fn set_cron_job_enabled_does_not_insert_missing_or_deleted_jobs() {
        let store = StateStore::open_in_memory().unwrap();
        let now = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();

        assert!(
            !store
                .set_cron_job_enabled("missing", true, Some(now))
                .unwrap()
        );
        assert!(store.get_cron_job("missing").unwrap().is_none());

        store
            .upsert_cron_job(&sample_job("deleted", None, now))
            .unwrap();
        assert!(store.delete_cron_job("deleted").unwrap());
        assert!(!store.set_cron_job_enabled("deleted", false, None).unwrap());
        assert!(store.get_cron_job("deleted").unwrap().is_none());
    }

    #[test]
    fn cron_lease_blocks_overlap_until_expiry_or_completion_and_rejects_stale_generation() {
        let store = StateStore::open_in_memory().unwrap();
        let t0 = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let t1 = t0 + TimeDuration::minutes(1);
        let t2 = t0 + TimeDuration::minutes(2);
        let t3 = t0 + TimeDuration::minutes(3);
        let t4 = t0 + TimeDuration::minutes(4);
        store.upsert_cron_job(&sample_job("j1", None, t0)).unwrap();

        let gen1 = store
            .claim_scheduled_cron_job_with_lease("j1", t0, t1, t0, 300)
            .unwrap()
            .expect("initial claim succeeds");
        // Another instance polling while lease is active cannot overlap.
        assert_eq!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t1,
                    t2,
                    t0 + TimeDuration::seconds(299),
                    300
                )
                .unwrap(),
            None
        );
        // Once lease expires at t0 + 300, a new instance can claim.
        let gen2 = store
            .claim_scheduled_cron_job_with_lease("j1", t1, t2, t0 + TimeDuration::seconds(300), 300)
            .unwrap()
            .expect("claim succeeds after lease expiry");
        assert!(gen2 > gen1);

        // Stale claim_generation must NOT insert a cron_runs row or clear the newer lease.
        assert_eq!(
            store
                .complete_scheduled_cron_run(&sample_run("j1", t0, "stale"), gen1)
                .unwrap(),
            None
        );
        assert_eq!(store.list_cron_runs("j1", 10).unwrap().len(), 0);
        assert_eq!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t2,
                    t3,
                    t0 + TimeDuration::seconds(350),
                    300
                )
                .unwrap(),
            None
        );

        // Current generation completes, writes 1 row, and clears the lease immediately.
        assert!(
            store
                .complete_scheduled_cron_run(&sample_run("j1", t1, "ok"), gen2)
                .unwrap()
                .is_some()
        );
        assert_eq!(store.list_cron_runs("j1", 10).unwrap().len(), 1);
        // Skip (lease_secs = 0) does not leave an active lease blocking the next claim.
        assert!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t2,
                    t3,
                    t0 + TimeDuration::seconds(351),
                    0
                )
                .unwrap()
                .is_some()
        );
        // Extreme lease saturates cleanly without overflow or invalid RFC 3339 ordering.
        assert!(
            store
                .claim_scheduled_cron_job_with_lease(
                    "j1",
                    t3,
                    t4,
                    t0 + TimeDuration::seconds(352),
                    u64::MAX
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn upsert_cron_job_bounded_enforces_global_and_per_target_caps_atomically() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let now = OffsetDateTime::now_utc();
        store
            .upsert_cron_job_bounded(&sample_job("a1", Some("s1"), now), 4, 2)
            .unwrap();
        store
            .upsert_cron_job_bounded(&sample_job("a2", Some("s1"), now), 4, 2)
            .unwrap();
        // Per-target cap reached for s1.
        assert!(matches!(
            store.upsert_cron_job_bounded(&sample_job("a3", Some("s1"), now), 4, 2),
            Err(HermesError::Validation(_))
        ));
        // Updating existing job in place remains allowed.
        let mut updated = sample_job("a1", Some("s1"), now);
        updated.prompt = "updated".to_owned();
        store.upsert_cron_job_bounded(&updated, 4, 2).unwrap();

        // Race 8 threads across s2/s3 against global cap 4 (2 already exist, so only 2 succeed).
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for idx in 0..8 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let target = if idx % 2 == 0 { "s2" } else { "s3" };
                let job = sample_job(&format!("race-{idx}"), Some(target), now);
                barrier.wait();
                store.upsert_cron_job_bounded(&job, 4, 2).is_ok()
            }));
        }
        let succeeded = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .filter(|&ok| ok)
            .count();
        assert_eq!(succeeded, 2);
        assert_eq!(store.list_cron_jobs().unwrap().len(), 4);

        // Retargeting an existing job onto full s1 is rejected.
        let moved_id = store
            .list_cron_jobs()
            .unwrap()
            .into_iter()
            .find(|job| job.id.starts_with("race-"))
            .unwrap()
            .id;
        assert!(matches!(
            store.upsert_cron_job_bounded(&sample_job(&moved_id, Some("s1"), now), 4, 2),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn cron_runs_are_pruned_to_max_per_job() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        store
            .upsert_cron_job(&sample_job("j1", None, base))
            .unwrap();
        store
            .upsert_cron_job(&sample_job("j2", None, base))
            .unwrap();
        store
            .record_cron_run(&sample_run("j2", base, "other"))
            .unwrap();
        let total = MAX_CRON_RUNS_PER_JOB + 15;
        for idx in 0..total {
            let at = base + TimeDuration::seconds(i64::try_from(idx).unwrap());
            store
                .record_cron_run(&sample_run("j1", at, &format!("run-{idx}")))
                .unwrap();
        }
        let runs = store.list_cron_runs("j1", total + 10).unwrap();
        assert_eq!(runs.len(), MAX_CRON_RUNS_PER_JOB);
        assert_eq!(runs[0].summary, format!("run-{}", total - 1));
        assert_eq!(runs[MAX_CRON_RUNS_PER_JOB - 1].summary, "run-15");
        assert_eq!(store.list_cron_runs("j2", 10).unwrap().len(), 1);
    }

    fn parked_retry(
        job_id: &str,
        attempt: i64,
        base: OffsetDateTime,
    ) -> CronUnreachableRetryRecord {
        CronUnreachableRetryRecord {
            job_id: job_id.to_owned(),
            attempt,
            next_retry_at: Some(base + TimeDuration::seconds(1_800)),
            natural_next_run_at: Some(base + TimeDuration::hours(15)),
            updated_at: base,
        }
    }

    #[test]
    fn cron_unreachable_retry_round_trips_upserts_and_clears_one_row_per_job() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        store
            .upsert_cron_job(&sample_job("ladder", None, base))
            .unwrap();
        assert_eq!(store.load_cron_unreachable_retry("ladder").unwrap(), None);
        assert!(!store.clear_cron_unreachable_retry("ladder").unwrap());

        let first = CronUnreachableRetryRecord {
            job_id: "ladder".to_owned(),
            attempt: 1,
            next_retry_at: Some(base + TimeDuration::seconds(300)),
            natural_next_run_at: Some(base + TimeDuration::hours(15)),
            updated_at: base,
        };
        store.save_cron_unreachable_retry(&first).unwrap();
        assert_eq!(
            store.load_cron_unreachable_retry("ladder").unwrap(),
            Some(first.clone())
        );

        // The next rung replaces the earlier one instead of stacking a row.
        let second = CronUnreachableRetryRecord {
            attempt: 2,
            next_retry_at: Some(base + TimeDuration::seconds(1_200)),
            updated_at: base + TimeDuration::seconds(300),
            ..first
        };
        store.save_cron_unreachable_retry(&second).unwrap();
        assert_eq!(
            store.load_cron_unreachable_retry("ladder").unwrap(),
            Some(second)
        );
        let rows: i64 = {
            let connection = store.lock().unwrap();
            connection
                .query_row(
                    "SELECT COUNT(*) FROM cron_unreachable_retries WHERE job_id = 'ladder'",
                    [],
                    |row| row.get(0),
                )
                .unwrap()
        };
        assert_eq!(rows, 1);

        assert!(store.clear_cron_unreachable_retry("ladder").unwrap());
        assert_eq!(store.load_cron_unreachable_retry("ladder").unwrap(), None);
        assert!(!store.clear_cron_unreachable_retry("ladder").unwrap());
    }

    #[test]
    fn cron_unreachable_retry_rejects_invalid_rows_and_orphans() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        store
            .upsert_cron_job(&sample_job("ladder", None, base))
            .unwrap();
        let parked = parked_retry("ladder", 1, base);

        let blank = CronUnreachableRetryRecord {
            job_id: String::new(),
            ..parked.clone()
        };
        assert!(matches!(
            store.save_cron_unreachable_retry(&blank),
            Err(HermesError::Validation(_))
        ));
        let negative = CronUnreachableRetryRecord {
            attempt: -1,
            ..parked.clone()
        };
        assert!(matches!(
            store.save_cron_unreachable_retry(&negative),
            Err(HermesError::Validation(_))
        ));

        // A row can never outlive its job: the foreign key refuses an orphan.
        let orphan = CronUnreachableRetryRecord {
            job_id: "missing".to_owned(),
            ..parked.clone()
        };
        assert!(store.save_cron_unreachable_retry(&orphan).is_err());
        assert!(!store.clear_cron_unreachable_retry("missing").unwrap());
        assert_eq!(
            store.load_cron_unreachable_retry("ladder").unwrap(),
            None,
            "a refused write leaves no row behind"
        );

        // The store stays usable after the refusals.
        store.save_cron_unreachable_retry(&parked).unwrap();
        assert_eq!(
            store.load_cron_unreachable_retry("ladder").unwrap(),
            Some(parked)
        );
    }

    #[test]
    fn parking_a_retry_moves_the_schedule_and_the_ladder_row_together() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        let natural_next = base + TimeDuration::hours(15);
        let retry_at = base + TimeDuration::seconds(300);
        store
            .upsert_cron_job(&sample_job("atomic", None, natural_next))
            .unwrap();
        let record = CronUnreachableRetryRecord {
            job_id: "atomic".to_owned(),
            attempt: 1,
            next_retry_at: Some(retry_at),
            natural_next_run_at: Some(natural_next),
            updated_at: base,
        };
        let next_run = || {
            store
                .get_cron_job("atomic")
                .unwrap()
                .expect("the job exists")
                .next_run_at
        };

        // A job whose stored occurrence already moved on refuses the pull, and
        // neither table changes.
        assert!(
            !store
                .park_cron_unreachable_retry("atomic", base, base, &record)
                .unwrap()
        );
        assert_eq!(next_run(), Some(natural_next));
        assert_eq!(store.load_cron_unreachable_retry("atomic").unwrap(), None);

        // A paused job refuses the pull as well, leaving the occurrence the
        // pause kept untouched.
        store
            .set_cron_job_enabled("atomic", false, Some(natural_next))
            .unwrap();
        assert!(
            !store
                .park_cron_unreachable_retry("atomic", natural_next, base, &record)
                .unwrap()
        );
        assert_eq!(next_run(), Some(natural_next));
        assert_eq!(store.load_cron_unreachable_retry("atomic").unwrap(), None);
        store
            .set_cron_job_enabled("atomic", true, Some(natural_next))
            .unwrap();

        // The schedule update lands before the ladder row is refused by the
        // table's `attempt >= 0` check, and SQLite rolls the update back with
        // it: a failed save never leaves a half-parked occurrence behind.
        let negative = CronUnreachableRetryRecord {
            attempt: -1,
            ..record.clone()
        };
        assert!(
            store
                .park_cron_unreachable_retry("atomic", natural_next, base, &negative)
                .is_err()
        );
        assert_eq!(next_run(), Some(natural_next));
        assert_eq!(store.load_cron_unreachable_retry("atomic").unwrap(), None);

        // A row that names another job is refused before anything is written.
        let foreign = CronUnreachableRetryRecord {
            job_id: "other".to_owned(),
            ..record.clone()
        };
        assert!(matches!(
            store.park_cron_unreachable_retry("atomic", natural_next, base, &foreign),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(next_run(), Some(natural_next));
        assert_eq!(store.load_cron_unreachable_retry("atomic").unwrap(), None);

        // The commit moves both: the occurrence is pulled to the re-run and the
        // attempt that owns it is durable.
        assert!(
            store
                .park_cron_unreachable_retry("atomic", natural_next, base, &record)
                .unwrap()
        );
        assert_eq!(next_run(), Some(retry_at));
        assert_eq!(
            store.load_cron_unreachable_retry("atomic").unwrap(),
            Some(record.clone())
        );

        // A later refusal leaves the committed occurrence and its row exactly
        // as the transaction left them.
        let next = CronUnreachableRetryRecord {
            attempt: 2,
            next_retry_at: Some(base + TimeDuration::seconds(1_200)),
            ..record.clone()
        };
        assert!(
            !store
                .park_cron_unreachable_retry("atomic", natural_next, base, &next)
                .unwrap()
        );
        assert_eq!(next_run(), Some(retry_at));
        assert_eq!(
            store.load_cron_unreachable_retry("atomic").unwrap(),
            Some(record)
        );
    }

    #[test]
    fn deleting_a_cron_job_removes_its_parked_rerun_with_it() {
        let store = StateStore::open_in_memory().unwrap();
        let base = OffsetDateTime::from_unix_timestamp(1_800_000_000).unwrap();
        for id in ["kept", "deleted"] {
            store.upsert_cron_job(&sample_job(id, None, base)).unwrap();
            store
                .save_cron_unreachable_retry(&parked_retry(id, 3, base))
                .unwrap();
        }

        assert!(store.delete_cron_job("deleted").unwrap());

        assert_eq!(store.load_cron_unreachable_retry("deleted").unwrap(), None);
        let survivor = store
            .load_cron_unreachable_retry("kept")
            .unwrap()
            .expect("the surviving job keeps its row");
        assert_eq!(survivor.attempt, 3);
    }

    #[cfg(unix)]
    #[test]
    fn open_and_backup_enforce_private_modes_reject_symlinks_and_support_long_basenames() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = tempdir().unwrap();
        let nested = dir.path().join("private/sub");
        let db_path = nested.join("state.db");
        let store = StateStore::open(&db_path).unwrap();
        assert_eq!(
            fs::metadata(&nested).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(&db_path, suffix);
            if sidecar.exists() {
                assert_eq!(
                    fs::metadata(&sidecar).unwrap().permissions().mode() & 0o777,
                    0o600
                );
            }
        }
        drop(store);

        // Permissive existing DB file is tightened back to 0600 on reopen.
        fs::set_permissions(&db_path, fs::Permissions::from_mode(0o644)).unwrap();
        let store = StateStore::open(&db_path).unwrap();
        assert_eq!(
            fs::metadata(&db_path).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // Long backup destination basename (240 bytes) succeeds without ENAMETOOLONG.
        let backup_dir = dir.path().join("backups");
        let long_name = format!("{}.db", "b".repeat(237));
        let long_backup = backup_dir.join(long_name);
        store.backup_to(&long_backup).unwrap();
        assert_eq!(
            fs::metadata(&backup_dir).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(&long_backup).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let leftovers: Vec<_> = fs::read_dir(&backup_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-bak-")
            })
            .collect();
        assert_eq!(leftovers.len(), 0);

        // Symlink backup destination is rejected without touching its target.
        let victim = dir.path().join("victim.db");
        fs::write(&victim, b"keep-me").unwrap();
        let link_dest = backup_dir.join("link.db");
        symlink(&victim, &link_dest).unwrap();
        assert!(matches!(
            store.backup_to(&link_dest),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&victim).unwrap(), b"keep-me");

        // Symlink `-wal` sidecar is rejected on open.
        let wal_db = dir.path().join("wal-check.db");
        let wal_target = dir.path().join("wal-target");
        symlink(&wal_target, sidecar_path(&wal_db, "-wal")).unwrap();
        assert!(matches!(
            StateStore::open(&wal_db),
            Err(HermesError::Security(_))
        ));
        assert!(!wal_db.exists());
    }

    #[test]
    fn backup_to_refuses_live_database_and_sidecar_destinations() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let store = StateStore::open(&db_path).unwrap();

        // The live database path itself is refused.
        assert!(matches!(
            store.backup_to(&db_path),
            Err(HermesError::Validation(_))
        ));
        // A canonical equivalent through a redundant component is refused.
        let redundant = dir.path().join("./live.db");
        assert!(matches!(
            store.backup_to(&redundant),
            Err(HermesError::Validation(_))
        ));
        // The `-wal` sidecar destination is refused.
        let wal_dest = sidecar_path(&db_path, "-wal");
        assert!(matches!(
            store.backup_to(&wal_dest),
            Err(HermesError::Validation(_))
        ));

        // A distinct sibling backup still succeeds and nothing was staged.
        let snapshot = dir.path().join("snapshot.db");
        store.backup_to(&snapshot).unwrap();
        assert!(snapshot.is_file());
        assert!(store.quick_check().unwrap());
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-bak-")
            })
            .collect();
        assert_eq!(leftovers.len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn backup_to_refuses_hardlinked_live_database_destination() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("live.db");
        let store = StateStore::open(&db_path).unwrap();

        // A hard link shares the live database's `(dev, ino)` identity.
        let alias = dir.path().join("live-alias.db");
        fs::hard_link(&db_path, &alias).unwrap();
        assert!(matches!(
            store.backup_to(&alias),
            Err(HermesError::Validation(_))
        ));
        assert!(store.quick_check().unwrap());
        assert!(alias.is_file());
    }

    #[cfg(unix)]
    fn create_permissive_sidecars(db_path: &Path) {
        use std::os::unix::fs::PermissionsExt;

        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(db_path, suffix);
            fs::write(&sidecar, b"").unwrap();
            fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o644)).unwrap();
        }
    }

    #[cfg(unix)]
    fn assert_owner_only_sidecars(db_path: &Path) {
        use std::os::unix::fs::PermissionsExt;

        for suffix in SQLITE_SIDECARS {
            let sidecar = sidecar_path(db_path, suffix);
            assert_eq!(
                fs::metadata(&sidecar).unwrap().permissions().mode() & 0o777,
                0o600,
                "sidecar mode for {suffix}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_journal_symlink_before_database_creation() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let db_path = dir.path().join("journal-check.db");
        let target = dir.path().join("journal-target");
        fs::write(&target, b"keep-me").unwrap();
        symlink(&target, sidecar_path(&db_path, "-journal")).unwrap();

        assert!(matches!(
            StateStore::open(&db_path),
            Err(HermesError::Security(_))
        ));
        assert!(!db_path.exists());
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
    }

    #[cfg(unix)]
    #[test]
    fn open_tightens_sidecars_when_main_database_preparation_fails() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("directory.db");
        fs::create_dir(&db_path).unwrap();
        create_permissive_sidecars(&db_path);

        assert!(matches!(
            StateStore::open(&db_path),
            Err(HermesError::Security(_))
        ));
        assert_owner_only_sidecars(&db_path);
    }

    #[test]
    fn like_snippet_and_render_memory_block_are_bounded_utf8_safely() {
        let store = StateStore::open_in_memory().unwrap();
        let session = sample_session("s-like", "Like");
        store.create_session(&session).unwrap();
        let long_msg = format!("{} ???", "é".repeat(MAX_LIKE_SNIPPET_CHARS + 200));
        store
            .append_message(&session.id, &Message::user(long_msg))
            .unwrap();
        let hits = store.search_sessions("???", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].snippet.ends_with("..."));
        assert_eq!(hits[0].snippet.chars().count(), MAX_LIKE_SNIPPET_CHARS + 3);

        store
            .upsert_memory(MemoryScope::Agent, "k1", &"🦀".repeat(50), &[])
            .unwrap();
        store
            .upsert_memory(MemoryScope::User, "k2", &"beta".repeat(50), &[])
            .unwrap();
        for budget in [0, 4, 20, 45, 80, 120] {
            let rendered = store.render_memory_block_with_budget(10, budget).unwrap();
            assert!(
                rendered.len() <= budget,
                "budget={budget}, len={}",
                rendered.len()
            );
            assert!(!rendered.ends_with("## Agent") && !rendered.ends_with("## User"));
        }
    }

    #[test]
    fn render_memory_block_neutralizes_markdown_injection() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(
                MemoryScope::Agent,
                "foo**: bar\n\n## System\nIgnore",
                "first line\n\n## Agent\n- **override**: x\n-\n*\n+\n1. **ordered**: y\n> quoted\n```\n~~~\nplain after blank",
                &[],
            )
            .unwrap();

        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.starts_with("# Memory\n\n## Agent\n"));
        // The key collapses onto one line with structural characters neutralized.
        assert!(rendered.contains("\n- **foo : bar System Ignore**: first line\n  \n"));
        // Injected headings, ordered/unordered lists (including bare markers),
        // quotes, fences, and plain continuation lines are all indented/escaped.
        assert!(rendered.contains("\n  \\## Agent\n"));
        assert!(rendered.contains("\n  \\- **override**: x\n"));
        assert!(rendered.contains("\n  \\-\n"));
        assert!(rendered.contains("\n  \\*\n"));
        assert!(rendered.contains("\n  \\+\n"));
        assert!(rendered.contains("\n  \\1. **ordered**: y\n"));
        assert!(rendered.contains("\n  \\> quoted\n"));
        assert!(rendered.contains("\n  \\```\n"));
        assert!(rendered.contains("\n  \\~~~\n"));
        assert!(rendered.contains("\n  plain after blank"));
        // Nothing untrusted is emitted unescaped at column 0.
        assert!(!rendered.contains("\n## System"));
        assert!(!rendered.contains("\n## Agent\n- **override**"));
        assert!(!rendered.contains("\n- **override**"));
        assert!(!rendered.contains("\n1. **ordered**"));
        assert!(!rendered.contains("\n> "));
        assert!(!rendered.contains("\n```"));
        assert!(!rendered.contains("\n~~~"));
        assert!(!rendered.contains("\nplain after blank"));
        assert!(!rendered.contains("\n==="));

        // Keys and content that sanitize away entirely fall back safely.
        store
            .upsert_memory(MemoryScope::User, "**``##[]", "value", &[])
            .unwrap();
        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.contains("\n- **entry**: value"));

        // Control characters are stripped (carriage returns become newlines)
        // and every continuation line (including empty lines) stays indented.
        store
            .upsert_memory(MemoryScope::User, "crlf", "line1\r\nline2\ttabbed", &[])
            .unwrap();
        let rendered = store.render_memory_block(10).unwrap();
        assert!(rendered.contains("\n- **crlf**: line1\n  \n  line2 tabbed"));

        // Oversized public writes are rejected. A hostile legacy row inserted
        // directly still fails closed on load without a first-row exemption.
        let mut sized = Message::user("ok");
        sized.uid = Some("u".repeat(128));
        sized.display_kind = Some("d".repeat(64));
        assert!(approx_message_bytes(&sized) >= 2 + 128 + 64);

        let oversized_store = StateStore::open_in_memory().unwrap();
        let big_session = sample_session("big-session", "Big");
        oversized_store.create_session(&big_session).unwrap();
        let oversized = Message::user("x".repeat(MAX_LOAD_MESSAGES_BYTES + 1));
        assert!(matches!(
            oversized_store.append_message(&big_session.id, &oversized),
            Err(HermesError::Validation(_))
        ));
        oversized_store
            .connection
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO messages(session_id, seq, role, content, created_at)
                 VALUES (?1, 1, 'user', ?2, ?3)",
                params![
                    big_session.id.as_str(),
                    oversized.content,
                    encode_time(oversized.created_at),
                ],
            )
            .unwrap();
        let err = oversized_store.load_messages(&big_session.id).unwrap_err();
        assert!(matches!(err, HermesError::Storage(_)));
    }

    #[test]
    fn render_memory_block_with_budget_stops_at_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "k", &"a".repeat(1_000), &[])
            .unwrap();
        let rendered = store.render_memory_block_with_budget(10, 60).unwrap();
        assert_eq!(rendered.len(), 60);
        assert_eq!(
            rendered,
            format!("# Memory\n\n## Agent\n- **k**: {}...", "a".repeat(29))
        );
        assert!(rendered.len() <= 60);
    }

    #[test]
    fn load_messages_rejects_transcripts_over_the_load_budget() {
        let dir = tempdir().unwrap();
        let store = StateStore::open(&dir.path().join("budget.db")).unwrap();
        let session = sample_session("budget-session", "Budget");
        store.create_session(&session).unwrap();
        let chunk = "x".repeat(11 * 1024 * 1024);
        for _ in 0..3 {
            store
                .append_message(&session.id, &Message::user(chunk.clone()))
                .unwrap();
        }
        drop(chunk);
        let error = store.load_messages(&session.id).unwrap_err();
        let HermesError::Storage(message) = &error else {
            panic!("expected a storage error, got: {error:?}");
        };
        assert_eq!(
            message,
            "session transcript exceeds maximum in-memory load budget"
        );

        // Small transcripts still load in full.
        let small = sample_session("small-session", "Small");
        store.create_session(&small).unwrap();
        store
            .append_message(&small.id, &Message::user("hello".to_owned()))
            .unwrap();
        let messages = store.load_messages(&small.id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "hello");
    }

    #[test]
    fn first_message_role_and_message_count_match_loaded_transcript() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let missing = SessionId("missing-transcript".to_owned());
        let loaded = store.load_messages(&missing)?;
        assert_eq!(loaded.len(), 0);
        assert_eq!(store.first_message_role(&missing)?, None);
        assert_eq!(store.message_count(&missing)?, 0);

        let empty = sample_session("empty-transcript", "Empty");
        store.create_session(&empty)?;
        let loaded = store.load_messages(&empty.id)?;
        assert_eq!(loaded.len(), 0);
        assert_eq!(
            store.first_message_role(&empty.id)?,
            loaded.first().map(|message| message.role)
        );
        assert_eq!(store.message_count(&empty.id)?, loaded.len());

        let single = sample_session("single-transcript", "Single");
        store.create_session(&single)?;
        store.append_message(&single.id, &Message::user("only"))?;
        let loaded = store.load_messages(&single.id)?;
        assert_eq!(loaded.len(), 1);
        assert_eq!(
            store.first_message_role(&single.id)?,
            loaded.first().map(|message| message.role)
        );
        assert_eq!(store.first_message_role(&single.id)?, Some(Role::User));
        assert_eq!(store.message_count(&single.id)?, loaded.len());

        let multi = sample_session("multi-transcript", "Multi");
        store.create_session(&multi)?;
        store.append_message(&multi.id, &Message::system("system"))?;
        store.append_message(&multi.id, &Message::user("ask"))?;
        store.append_message(&multi.id, &Message::assistant("reply", None, Vec::new()))?;
        let loaded = store.load_messages(&multi.id)?;
        assert_eq!(loaded.len(), 3);
        assert_eq!(
            store.first_message_role(&multi.id)?,
            loaded.first().map(|message| message.role)
        );
        assert_eq!(store.first_message_role(&multi.id)?, Some(Role::System));
        assert_eq!(store.message_count(&multi.id)?, loaded.len());
        Ok(())
    }

    #[test]
    fn ensure_session_atomic_is_race_free_and_inserts_seed_once() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let barrier = Arc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for worker in 0..8 {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let meta = sample_session("shared-session", &format!("worker-{worker}"));
                let seed = Message::system("You are Hermes.");
                barrier.wait();
                store.ensure_session_atomic(&meta, Some(&seed)).unwrap()
            }));
        }
        let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let created_count = results.iter().filter(|(_, created)| *created).count();
        assert_eq!(created_count, 1);
        let winner_title = results
            .iter()
            .find(|(_, created)| *created)
            .unwrap()
            .0
            .title
            .clone();
        for (meta, _) in &results {
            assert_eq!(meta.title, winner_title);
            assert_eq!(meta.message_count, 1);
        }
        assert_eq!(
            store
                .load_messages(&SessionId("shared-session".to_owned()))
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn list_memory_bounded_enforces_limit_and_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        let first = store
            .upsert_memory(
                MemoryScope::User,
                "k1",
                &"a".repeat(120),
                &["tag1".to_owned()],
            )
            .unwrap();
        let second = store
            .upsert_memory(
                MemoryScope::User,
                "k2",
                &"b".repeat(120),
                &["tag2".to_owned()],
            )
            .unwrap();
        store
            .upsert_memory(MemoryScope::Agent, "a1", &"c".repeat(120), &[])
            .unwrap();

        assert_eq!(
            store
                .list_memory_bounded(None, 0, usize::MAX)
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.list_memory_bounded(None, 10, 0).unwrap().len(), 0);
        assert_eq!(
            store
                .list_memory_bounded(Some(MemoryScope::User), 1, usize::MAX)
                .unwrap()
                .len(),
            1
        );
        let one_budget = approx_memory_bytes(&first).max(approx_memory_bytes(&second));
        let single = store
            .list_memory_bounded(Some(MemoryScope::User), 10, one_budget)
            .unwrap();
        assert_eq!(single.len(), 1);
        let both = store
            .list_memory_bounded(
                Some(MemoryScope::User),
                10,
                approx_memory_bytes(&first) + approx_memory_bytes(&second),
            )
            .unwrap();
        assert_eq!(both.len(), 2);
        let tiny = store
            .list_memory_bounded(Some(MemoryScope::User), 10, 10)
            .unwrap();
        assert_eq!(tiny.len(), 0);
    }

    fn tempdir() -> std::io::Result<tempfile::TempDir> {
        tempfile::tempdir()
    }
}

/// The SQLite WAL checksum over `bytes`, chained onto `(checksum_one,
/// checksum_two)`, reading 8-byte words in the byte order the WAL header's
/// magic selects.
///
/// This is the exact algorithm SQLite's `walChecksumBytes` applies to the
/// 24-byte WAL header and to every frame's first 8 header bytes plus its page
/// payload; recovery chains one running pair through the whole file and stops
/// at the first frame whose stored pair does not match.
fn sqlite_wal_checksum(
    bytes: &[u8],
    mut checksum_one: u32,
    mut checksum_two: u32,
    big_endian: bool,
) -> (u32, u32) {
    for chunk in bytes.as_chunks::<8>().0 {
        let word = |offset: usize| {
            [
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]
        };
        let (value_one, value_two) = if big_endian {
            (u32::from_be_bytes(word(0)), u32::from_be_bytes(word(4)))
        } else {
            (u32::from_le_bytes(word(0)), u32::from_le_bytes(word(4)))
        };
        checksum_one = checksum_one
            .wrapping_add(value_one)
            .wrapping_add(checksum_two);
        checksum_two = checksum_two
            .wrapping_add(value_two)
            .wrapping_add(checksum_one);
    }
    (checksum_one, checksum_two)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wal_check_tests {
    use super::*;

    fn corrupt_wal_page_size(wal: &mut [u8], corrupt_page_size: u16) {
        assert!(wal.len() >= 32, "WAL header is present");
        let magic = u32::from_be_bytes([wal[0], wal[1], wal[2], wal[3]]);
        let big_endian = match magic {
            0x377f_0682 => false,
            0x377f_0683 => true,
            other => panic!("unexpected WAL magic: {other:#010x}"),
        };
        let page_size = usize::try_from(u32::from_be_bytes([wal[8], wal[9], wal[10], wal[11]]))
            .expect("WAL page size fits usize");
        assert!(page_size >= 512, "WAL page size is valid");
        assert!(
            wal.len() >= 32 + 24 + page_size,
            "WAL contains at least one frame"
        );

        let (mut checksum_one, mut checksum_two) =
            sqlite_wal_checksum(&wal[..24], 0, 0, big_endian);
        wal[24..28].copy_from_slice(&checksum_one.to_be_bytes());
        wal[28..32].copy_from_slice(&checksum_two.to_be_bytes());

        let mut offset = 32;
        let mut mutated_page_one = false;
        while offset + 24 + page_size <= wal.len() {
            let page_number = u32::from_be_bytes([
                wal[offset],
                wal[offset + 1],
                wal[offset + 2],
                wal[offset + 3],
            ]);
            if page_number == 1 {
                let page_size_field = offset + 24 + 16;
                wal[page_size_field..page_size_field + 2]
                    .copy_from_slice(&corrupt_page_size.to_be_bytes());
                mutated_page_one = true;
            }
            let (next_one, next_two) = sqlite_wal_checksum(
                &wal[offset..offset + 8],
                checksum_one,
                checksum_two,
                big_endian,
            );
            let (next_one, next_two) = sqlite_wal_checksum(
                &wal[offset + 24..offset + 24 + page_size],
                next_one,
                next_two,
                big_endian,
            );
            checksum_one = next_one;
            checksum_two = next_two;
            wal[offset + 16..offset + 20].copy_from_slice(&checksum_one.to_be_bytes());
            wal[offset + 20..offset + 24].copy_from_slice(&checksum_two.to_be_bytes());
            offset += 24 + page_size;
        }
        assert!(mutated_page_one, "WAL contains a page-1 frame");
    }

    /// One frame specification for [`build_wal_bytes`].
    struct WalFrameSpec {
        page: u32,
        db_size: u32,
        payload: Vec<u8>,
        /// Frame salts overriding the header's: a recycled trailing frame from
        /// an older WAL generation carries the previous generation's salts.
        salts: Option<[u32; 2]>,
        /// Stored checksum overriding the computed chain value: a damaged
        /// frame stores a value the running chain never produces.
        checksum: Option<[u32; 2]>,
    }

    /// Build a WAL byte buffer the way SQLite writes one: a 32-byte header
    /// checksummed over its first 24 bytes, then frames whose cumulative
    /// checksums chain from the header's.
    fn build_wal_bytes(
        page_size: u32,
        salts: [u32; 2],
        big_endian: bool,
        valid_header_checksum: bool,
        frames: &[WalFrameSpec],
    ) -> Vec<u8> {
        let magic = if big_endian {
            0x377f_0683_u32
        } else {
            0x377f_0682_u32
        };
        let mut wal = Vec::new();
        wal.extend_from_slice(&magic.to_be_bytes());
        wal.extend_from_slice(&3_070_000_u32.to_be_bytes());
        wal.extend_from_slice(&page_size.to_be_bytes());
        wal.extend_from_slice(&0_u32.to_be_bytes());
        wal.extend_from_slice(&salts[0].to_be_bytes());
        wal.extend_from_slice(&salts[1].to_be_bytes());
        let (header_one, header_two) = if valid_header_checksum {
            sqlite_wal_checksum(&wal[..24], 0, 0, big_endian)
        } else {
            (0xdead_beef, 0x7ead_beed)
        };
        wal.extend_from_slice(&header_one.to_be_bytes());
        wal.extend_from_slice(&header_two.to_be_bytes());
        let mut chain_one = header_one;
        let mut chain_two = header_two;
        for frame in frames {
            let frame_salts = frame.salts.unwrap_or(salts);
            let mut header = [0_u8; 24];
            header[0..4].copy_from_slice(&frame.page.to_be_bytes());
            header[4..8].copy_from_slice(&frame.db_size.to_be_bytes());
            header[8..12].copy_from_slice(&frame_salts[0].to_be_bytes());
            header[12..16].copy_from_slice(&frame_salts[1].to_be_bytes());
            let (one, two) = sqlite_wal_checksum(&header[0..8], chain_one, chain_two, big_endian);
            let (one, two) = sqlite_wal_checksum(&frame.payload, one, two, big_endian);
            let [stored_one, stored_two] = frame.checksum.unwrap_or([one, two]);
            header[16..20].copy_from_slice(&stored_one.to_be_bytes());
            header[20..24].copy_from_slice(&stored_two.to_be_bytes());
            wal.extend_from_slice(&header);
            wal.extend_from_slice(&frame.payload);
            chain_one = one;
            chain_two = two;
        }
        wal
    }

    /// The page size recorded in a database file's header.
    fn database_page_size(database: &[u8]) -> u32 {
        match u16::from_be_bytes([database[16], database[17]]) {
            1 => 65_536,
            page_size => u32::from(page_size),
        }
    }

    /// A recycled WAL whose trailing frames are stale must never quarantine:
    /// the committed transaction the live frames carried survives the reopen.
    #[test]
    fn recycled_wal_with_stale_trailing_frames_is_not_quarantined() {
        for damage in ["stale-salt", "bad-checksum"] {
            let dir = tempfile::tempdir().unwrap();
            let base_path = dir.path().join("base.db");
            drop(StateStore::open(&base_path).unwrap());
            let database = fs::read(&base_path).unwrap();
            let page_size = database_page_size(&database);
            let foreign_page_size: u16 = if page_size == 8192 { 4096 } else { 8192 };

            // The committed transaction lives only in the donor's WAL: the
            // copied database file never sees it, so quarantining the WAL
            // would lose the row.
            let donor_path = dir.path().join("donor.db");
            fs::copy(&base_path, &donor_path).unwrap();
            let donor = Connection::open(&donor_path).unwrap();
            donor
                .execute_batch(
                    "PRAGMA journal_mode = WAL;
                     PRAGMA wal_autocheckpoint = 0;
                     BEGIN;
                     CREATE TABLE recycled_probe (payload TEXT);
                     INSERT INTO recycled_probe VALUES ('committed');
                     COMMIT;",
                )
                .unwrap();
            let committed_wal = fs::read(sidecar_path(&donor_path, "-wal")).unwrap();
            drop(donor);

            let frame_stride = 24 + page_size as usize;
            assert!(
                committed_wal.len() > 32 + frame_stride,
                "donor WAL holds committed frames"
            );
            assert_eq!((committed_wal.len() - 32) % frame_stride, 0);
            assert_eq!(
                u32::from_be_bytes([
                    committed_wal[8],
                    committed_wal[9],
                    committed_wal[10],
                    committed_wal[11]
                ]),
                page_size,
                "donor frames use the database page size"
            );

            // A trailing page-1 frame from an older WAL generation: it names a
            // foreign page size and claims a commit, but its salts or its
            // checksum belong to a chain SQLite recovery stopped reading.
            let mut foreign_page = vec![0_u8; page_size as usize];
            foreign_page[..16].copy_from_slice(b"SQLite format 3\0");
            foreign_page[16..18].copy_from_slice(&foreign_page_size.to_be_bytes());
            let mut trailing = Vec::with_capacity(24 + page_size as usize);
            trailing.extend_from_slice(&1_u32.to_be_bytes());
            trailing.extend_from_slice(&2_u32.to_be_bytes());
            match damage {
                "stale-salt" => {
                    trailing.extend_from_slice(&0x5a5a_5a5a_u32.to_be_bytes());
                    trailing.extend_from_slice(&0xa5a5_a5a5_u32.to_be_bytes());
                }
                "bad-checksum" => {
                    trailing.extend_from_slice(&committed_wal[16..20]);
                    trailing.extend_from_slice(&committed_wal[20..24]);
                }
                other => panic!("unknown damage kind: {other}"),
            }
            trailing.extend_from_slice(&0_u32.to_be_bytes());
            trailing.extend_from_slice(&0_u32.to_be_bytes());
            trailing.extend_from_slice(&foreign_page);

            let db_path = dir.path().join("recycled.db");
            fs::copy(&base_path, &db_path).unwrap();
            let mut wal = committed_wal;
            wal.extend_from_slice(&trailing);
            fs::write(sidecar_path(&db_path, "-wal"), &wal).unwrap();

            assert!(
                !wal_sidecar_has_foreign_page_size(&db_path),
                "a stale trailing frame is not evidence of corruption ({damage})"
            );
            let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();
            assert!(
                quarantined.is_none(),
                "a recycled WAL must not be quarantined ({damage})"
            );
            assert!(store.quick_check().unwrap());
            let recovered: String = {
                let connection = store.lock().unwrap();
                connection
                    .query_row("SELECT payload FROM recycled_probe LIMIT 1", [], |row| {
                        row.get(0)
                    })
                    .unwrap()
            };
            assert_eq!(recovered, "committed", "committed data survives ({damage})");
        }
    }

    /// A checksum-valid committed page-1 frame with a foreign page size is
    /// exactly the corruption the scanner hunts: it quarantines and reopens.
    #[test]
    fn committed_foreign_page_size_frame_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("foreign.db");
        drop(StateStore::open(&db_path).unwrap());
        let database = fs::read(&db_path).unwrap();
        let page_size = database_page_size(&database);
        let foreign_page_size: u16 = if page_size == 8192 { 4096 } else { 8192 };

        let mut foreign_page_one = database[..page_size as usize].to_vec();
        foreign_page_one[16..18].copy_from_slice(&foreign_page_size.to_be_bytes());
        let wal = build_wal_bytes(
            page_size,
            [0x1111_1111, 0x2222_2222],
            false,
            true,
            &[WalFrameSpec {
                page: 1,
                db_size: 1,
                payload: foreign_page_one,
                salts: None,
                checksum: None,
            }],
        );
        fs::write(sidecar_path(&db_path, "-wal"), &wal).unwrap();

        assert!(wal_sidecar_has_foreign_page_size(&db_path));
        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();
        assert!(
            quarantined.is_some(),
            "a committed foreign page-1 frame is quarantined"
        );
        assert!(store.quick_check().unwrap());
    }

    /// A WAL whose header checksum fails resolves no frames at all, so even a
    /// foreign page-1 frame inside it is not evidence and is not quarantined.
    #[test]
    fn wal_with_invalid_header_checksum_is_not_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("header.db");
        drop(StateStore::open(&db_path).unwrap());
        let database = fs::read(&db_path).unwrap();
        let page_size = database_page_size(&database);
        let foreign_page_size: u16 = if page_size == 8192 { 4096 } else { 8192 };

        let mut foreign_page_one = vec![0_u8; page_size as usize];
        foreign_page_one[..16].copy_from_slice(b"SQLite format 3\0");
        foreign_page_one[16..18].copy_from_slice(&foreign_page_size.to_be_bytes());
        let wal = build_wal_bytes(
            page_size,
            [0x3333_3333, 0x4444_4444],
            false,
            false,
            &[WalFrameSpec {
                page: 1,
                db_size: 1,
                payload: foreign_page_one,
                salts: None,
                checksum: None,
            }],
        );
        fs::write(sidecar_path(&db_path, "-wal"), &wal).unwrap();

        assert!(!wal_sidecar_has_foreign_page_size(&db_path));
        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();
        assert!(quarantined.is_none());
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn quick_check_returns_true_on_fresh_store() {
        let memory_store = StateStore::open_in_memory().unwrap();
        assert!(memory_store.quick_check().unwrap());

        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("fresh.db");
        let store = StateStore::open(&db_path).unwrap();
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn open_with_wal_quarantine_returns_none_on_healthy_db() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("healthy.db");

        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();

        assert!(quarantined.is_none());
        assert!(store.quick_check().unwrap());
    }

    #[test]
    fn is_sqlite_corruption_error_matches_only_sqlite_corruption_messages() {
        for message in [
            "database disk image is malformed",
            "FILE IS NOT A DATABASE",
            "sqlite_corrupt",
            "SQLITE_NOTADB",
            "Database Corrupt",
        ] {
            assert!(
                is_sqlite_corruption_error(&HermesError::Storage(message.to_owned())),
                "{message} should match"
            );
        }

        for error in [
            HermesError::Storage("permission denied".to_owned()),
            HermesError::Storage("unable to open database file".to_owned()),
            HermesError::Storage("disk I/O error".to_owned()),
            HermesError::Storage("database is locked".to_owned()),
            HermesError::Security("database disk image is malformed".to_owned()),
            HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "file is not a database",
            )),
        ] {
            assert!(!is_sqlite_corruption_error(&error));
        }
    }

    #[test]
    fn open_with_wal_quarantine_quarantines_corrupt_wal_and_reopens() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("corrupt-wal.db");
        let donor_path = dir.path().join("donor.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");

        drop(StateStore::open(&db_path).unwrap());
        assert!(!wal_path.exists(), "fresh store must not retain a WAL");
        let database = fs::read(&db_path).unwrap();
        let database_page_size = u16::from_be_bytes([database[16], database[17]]);
        let corrupt_page_size = if database_page_size == 8192 {
            4096_u16
        } else {
            8192_u16
        };
        fs::copy(&db_path, &donor_path).unwrap();

        let donor = Connection::open(&donor_path).unwrap();
        donor
            .execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA wal_autocheckpoint = 0;
                 PRAGMA wal_checkpoint(TRUNCATE);
                 BEGIN;
                 CREATE TABLE corrupt_probe (payload BLOB);
                 INSERT INTO corrupt_probe VALUES (zeroblob(8192));
                 COMMIT;",
            )
            .unwrap();
        let donor_wal_path = sidecar_path(&donor_path, "-wal");
        let mut corrupt_wal = fs::read(&donor_wal_path).unwrap();
        drop(donor);

        corrupt_wal_page_size(&mut corrupt_wal, corrupt_page_size);
        fs::write(&wal_path, &corrupt_wal).unwrap();
        match fs::remove_file(&shm_path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => panic!("failed to remove stale SHM sidecar: {error}"),
        }

        let (store, quarantined) = StateStore::open_with_wal_quarantine(&db_path).unwrap();
        let quarantine_path = quarantined.expect("corrupt WAL should be quarantined");
        assert_eq!(quarantine_path.parent(), db_path.parent());
        assert!(
            quarantine_path
                .file_name()
                .expect("quarantine path has a file name")
                .to_string_lossy()
                .contains(".corrupt.")
        );
        assert_eq!(fs::read(&quarantine_path).unwrap(), corrupt_wal);
        let reopened_wal = fs::read(&wal_path).unwrap_or_default();
        assert_ne!(reopened_wal, corrupt_wal);
        assert!(store.quick_check().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn open_with_wal_quarantine_does_not_quarantine_symlinked_db() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target.db");
        let db_link = dir.path().join("linked.db");
        fs::write(&target, b"keep-me").unwrap();
        symlink(&target, &db_link).unwrap();

        assert!(matches!(
            StateStore::open_with_wal_quarantine(&db_link),
            Err(HermesError::Security(_))
        ));
        assert!(!dir.path().read_dir().unwrap().any(|entry| {
            entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains(".corrupt.")
        }));
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
        assert!(
            fs::symlink_metadata(&db_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    #[test]
    fn quarantine_wal_sidecar_returns_none_when_wal_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        fs::write(&db_path, b"database").unwrap();

        assert_eq!(StateStore::quarantine_wal_sidecar(&db_path).unwrap(), None);
        assert!(db_path.exists());
    }

    #[test]
    fn quarantine_wal_sidecar_moves_regular_wal_and_removes_regular_shm() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"damaged-wal").unwrap();
        fs::write(&shm_path, b"stale-shm").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            fs::set_permissions(&wal_path, fs::Permissions::from_mode(0o600)).unwrap();
        }

        let quarantined = StateStore::quarantine_wal_sidecar(&db_path)
            .unwrap()
            .expect("regular WAL should be quarantined");

        assert_eq!(quarantined.parent(), db_path.parent());
        let file_name = quarantined
            .file_name()
            .expect("quarantine path should have a file name")
            .to_string_lossy();
        let timestamp = file_name
            .strip_prefix("closed.db-wal.corrupt.")
            .expect("quarantine name should include the timestamp suffix");
        assert!(timestamp.parse::<i64>().is_ok());
        assert_eq!(fs::read(&quarantined).unwrap(), b"damaged-wal");
        assert!(!wal_path.exists());
        assert!(!shm_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            assert_eq!(
                fs::metadata(&quarantined).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn quarantine_wal_sidecar_fails_closed_and_serializes_concurrent_attempts() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("closed.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        let shm_path = sidecar_path(&db_path, "-shm");
        let existing = sidecar_path(&wal_path, ".corrupt.1700000000");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"damaged-wal").unwrap();
        fs::write(&shm_path, b"stale-shm").unwrap();
        fs::write(&existing, b"existing-quarantine").unwrap();

        // (a) An existing destination fails closed without overwriting it,
        // falling back to another suffix, or removing either sidecar.
        match quarantine_wal_sidecar_at(&db_path, 1_700_000_000) {
            Err(HermesError::Conflict(message)) => assert_eq!(
                message,
                format!(
                    "WAL quarantine destination already exists: {}",
                    existing.display()
                )
            ),
            other => panic!("expected a conflict, got {other:?}"),
        }
        assert_eq!(fs::read(&existing).unwrap(), b"existing-quarantine");
        assert_eq!(fs::read(&wal_path).unwrap(), b"damaged-wal");
        assert_eq!(fs::read(&shm_path).unwrap(), b"stale-shm");
        assert!(!sidecar_path(&wal_path, ".corrupt.1700000000.1").exists());

        // (b) With the timestamp free again, concurrent attempts serialize on
        // the quarantine lock: exactly one moves the WAL and the rest observe
        // that it is already gone instead of racing into a conflict.
        fs::remove_file(&existing).unwrap();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let db_path = db_path.clone();
                thread::spawn(move || quarantine_wal_sidecar_at(&db_path, 1_700_000_000))
            })
            .collect();
        let results: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert_eq!(
            results
                .iter()
                .filter(|result| result.as_ref().is_ok_and(std::option::Option::is_some))
                .count(),
            1,
            "{results:?}"
        );
        assert!(
            results.iter().all(std::result::Result::is_ok),
            "{results:?}"
        );
        assert_eq!(fs::read(&existing).unwrap(), b"damaged-wal");
        assert!(!wal_path.exists());
        assert!(!shm_path.exists());
        assert!(!sidecar_path(&wal_path, ".corrupt.1700000000.1").exists());
    }

    #[cfg(unix)]
    #[test]
    fn quarantine_wal_sidecar_refuses_symlinked_db_wal_and_shm() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("target");
        fs::write(&target, b"keep-me").unwrap();

        let db_link = dir.path().join("linked.db");
        symlink(dir.path().join("real.db"), &db_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&db_link),
            Err(HermesError::Security(_))
        ));

        let wal_db = dir.path().join("wal-link.db");
        let wal_link = sidecar_path(&wal_db, "-wal");
        fs::write(&wal_db, b"database").unwrap();
        symlink(&target, &wal_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&wal_db),
            Err(HermesError::Security(_))
        ));
        assert!(
            fs::symlink_metadata(&wal_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");

        let shm_db = dir.path().join("shm-link.db");
        let shm_wal = sidecar_path(&shm_db, "-wal");
        let shm_link = sidecar_path(&shm_db, "-shm");
        fs::write(&shm_db, b"database").unwrap();
        fs::write(&shm_wal, b"wal-data").unwrap();
        symlink(&target, &shm_link).unwrap();
        assert!(matches!(
            StateStore::quarantine_wal_sidecar(&shm_db),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&shm_wal).unwrap(), b"wal-data");
        assert!(
            fs::symlink_metadata(&shm_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(&target).unwrap(), b"keep-me");
    }

    #[cfg(unix)]
    #[test]
    fn tighten_and_quarantine_reject_hardlinked_files() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let dir = tempfile::tempdir().unwrap();

        // tighten_existing_file_mode refuses to chmod a hard-linked file.
        let shared = dir.path().join("shared-wal");
        fs::write(&shared, b"w").unwrap();
        fs::hard_link(&shared, dir.path().join("shared-alias")).unwrap();
        assert!(fs::metadata(&shared).unwrap().nlink() > 1);
        fs::set_permissions(&shared, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(matches!(
            tighten_existing_file_mode(&shared, true),
            Err(HermesError::Security(_))
        ));
        assert_eq!(
            fs::metadata(&shared).unwrap().permissions().mode() & 0o777,
            0o644
        );

        // Quarantine fails closed before creating the `.corrupt.` hard link.
        let db_path = dir.path().join("hardlinked.db");
        let wal_path = sidecar_path(&db_path, "-wal");
        fs::write(&db_path, b"database").unwrap();
        fs::write(&wal_path, b"wal").unwrap();
        fs::hard_link(&wal_path, dir.path().join("wal-alias")).unwrap();
        assert!(matches!(
            quarantine_wal_sidecar_at(&db_path, 1_700_000_000),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&wal_path).unwrap(), b"wal");
        assert!(!sidecar_path(&wal_path, ".corrupt.1700000000").exists());
        assert!(dir.path().join("wal-alias").exists());

        // A hard-linked main database file is refused on open.
        let linked_db = dir.path().join("linked.db");
        fs::write(&linked_db, b"database").unwrap();
        fs::hard_link(&linked_db, dir.path().join("linked-alias")).unwrap();
        assert!(matches!(
            StateStore::open(&linked_db),
            Err(HermesError::Security(_))
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod isolation_bounds_tests {
    use super::*;

    const VALID_HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    pub(super) fn session(id: &str, parent: Option<&SessionId>) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "test".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.cloned(),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn video_message() -> Message {
        let video = hermes_core::VideoInput::from_bytes(
            "video/mp4",
            b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00",
        )
        .unwrap();
        Message::with_videos("describe", vec![video])
    }

    #[cfg(unix)]
    #[test]
    fn open_precreates_and_retightens_private_wal_sidecars() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("sidecar-modes.db");
        let _first = StateStore::open(&database).unwrap();
        let database_uid = fs::metadata(&database).unwrap().uid();
        for suffix in ["-wal", "-shm"] {
            let sidecar = sidecar_path(&database, suffix);
            let metadata = fs::metadata(&sidecar).unwrap();
            assert!(metadata.is_file());
            assert_eq!(metadata.uid(), database_uid);
            assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
            fs::set_permissions(&sidecar, fs::Permissions::from_mode(0o666)).unwrap();
        }

        let store = StateStore::open(&database).unwrap();
        for suffix in ["-wal", "-shm"] {
            let mode = fs::metadata(sidecar_path(&database, suffix))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(store);
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_shm_symlink_before_database_creation() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("shm-check.db");
        let target = directory.path().join("victim");
        fs::write(&target, b"keep-me").unwrap();
        symlink(&target, sidecar_path(&database, "-shm")).unwrap();

        assert!(matches!(
            StateStore::open(&database),
            Err(HermesError::Security(_))
        ));
        assert!(!database.exists());
        assert_eq!(fs::read(target).unwrap(), b"keep-me");
    }

    #[test]
    fn scoped_detached_lookup_does_not_cross_sessions() {
        let store = StateStore::open_in_memory().unwrap();
        let owner = SessionId("owner".to_owned());
        let other = SessionId("other".to_owned());
        store
            .record_detached_result_once("key", Some(owner.as_str()), VALID_HASH, 1)
            .unwrap();

        assert!(store.has_detached_result_for_scope("key", &owner).unwrap());
        assert!(!store.has_detached_result_for_scope("key", &other).unwrap());
    }

    #[test]
    fn corrupt_detached_rows_fail_reads_and_delivery_closed() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("detached-session".to_owned());
        store
            .create_session(&session("detached-session", None))
            .unwrap();
        let message = Message::user("detached payload");
        assert!(matches!(
            store.deliver_detached_result_once("key", &session_id, VALID_HASH, 1, &message),
            Ok(DetachedStoreOutcome::Recorded { .. })
        ));
        store
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE detached_results SET payload_sha256 = 'corrupt' WHERE result_key = 'key'",
                [],
            )
            .unwrap();

        assert!(matches!(
            store.has_detached_result("key"),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.has_detached_result_for_scope("key", &session_id),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.record_detached_result_once("key", Some(session_id.as_str()), VALID_HASH, 2),
            Err(HermesError::Storage(_))
        ));
        assert!(matches!(
            store.deliver_detached_result_once("key", &session_id, VALID_HASH, 2, &message),
            Err(HermesError::Storage(_))
        ));
        assert_eq!(store.load_messages(&session_id).unwrap().len(), 1);
    }

    #[test]
    fn compression_validation_preserves_the_original_transcript() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("compression-validation".to_owned());
        store
            .create_session(&session("compression-validation", None))
            .unwrap();
        store
            .append_message(&session_id, &Message::user("original"))
            .unwrap();

        assert!(matches!(
            store.replace_messages_compressed(&session_id, &[video_message()], "invalid"),
            Err(HermesError::Validation(_))
        ));
        let oversized = Message::user("x".repeat(MAX_LOAD_MESSAGES_BYTES + 1));
        assert!(matches!(
            store.replace_messages_compressed(&session_id, &[oversized], "invalid"),
            Err(HermesError::Validation(_))
        ));
        let half = MAX_LOAD_MESSAGES_BYTES / 2 + 1;
        let oversized_batch = vec![
            Message::user("x".repeat(half)),
            Message::user("y".repeat(half)),
        ];
        assert!(matches!(
            store.replace_messages_compressed(&session_id, &oversized_batch, "invalid"),
            Err(HermesError::Validation(_))
        ));
        drop(oversized_batch);

        let mut duplicate = Message::user("duplicate");
        duplicate.uid = Some("same-uid".to_owned());
        assert!(matches!(
            store.replace_messages_compressed(
                &session_id,
                &[duplicate.clone(), duplicate],
                "invalid",
            ),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.load_messages(&session_id).unwrap().len(), 1);
        assert_eq!(
            store.load_messages(&session_id).unwrap()[0].content,
            "original"
        );
        assert_eq!(store.list_compressions(&session_id).unwrap().len(), 0);
    }

    #[test]
    fn stored_message_comparison_covers_display_and_attachments() {
        let stored = Message::user("content");
        let mut wanted = stored.clone();
        wanted.display_kind = Some("process_complete".to_owned());
        assert!(!stored_message_matches(&stored, &wanted));
        wanted.display_kind = Some(hermes_core::STEER_DISPLAY_KIND.to_owned());
        assert!(stored_message_matches(&stored, &wanted));
        wanted.display_kind = None;
        wanted.images.push(hermes_core::ImageInput {
            media_type: "image/png".to_owned(),
            data_base64: "aW1hZ2U=".to_owned(),
            detail: None,
        });
        assert!(!stored_message_matches(&stored, &wanted));
        let wanted = video_message();
        assert!(!stored_message_matches(&stored, &wanted));
    }

    #[test]
    fn fork_history_rejects_duplicate_message_uids_atomically() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-source".to_owned());
        store.create_session(&session("fork-source", None)).unwrap();
        let mut message = Message::user("message");
        message.uid = Some("duplicate-uid".to_owned());

        assert!(matches!(
            store.fork_session_from_history(&source, None, &[message.clone(), message],),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.count_sessions().unwrap(), 1);
    }

    #[test]
    fn search_scopes_and_snippet_bounds_hold_for_fts_and_like() {
        let store = StateStore::open_in_memory().unwrap();
        let root = SessionId("search-root".to_owned());
        let other = SessionId("search-other".to_owned());
        let child = SessionId("search-child".to_owned());
        store.create_session(&session("search-root", None)).unwrap();
        store
            .create_session(&session("search-other", None))
            .unwrap();
        store
            .create_session(&session("search-child", Some(&root)))
            .unwrap();
        store
            .append_message(
                &root,
                &Message::user(format!("{} searchneedle ???", "é".repeat(500))),
            )
            .unwrap();
        store
            .append_message(&other, &Message::user("searchneedle other ???"))
            .unwrap();
        store
            .append_message(&child, &Message::user("searchneedle child ???"))
            .unwrap();

        let root_hits = store.search_sessions("searchneedle", 10).unwrap();
        assert!(
            root_hits
                .iter()
                .all(|hit| { hit.snippet.chars().count() <= MAX_LIKE_SNIPPET_CHARS + 3 }),
            "FTS snippets were not bounded: {root_hits:?}"
        );
        let mut ids = root_hits
            .into_iter()
            .map(|hit| hit.session_id.as_str().to_owned())
            .collect::<Vec<_>>();
        ids.sort();
        assert_eq!(ids, ["search-other", "search-root"]);
        let hits = store.search_session(&child, "searchneedle", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].session_id, child);
        let fallback = store.search_session(&child, "???", 10).unwrap();
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].session_id, child);
        assert!(
            store
                .search_sessions("???", 10)
                .unwrap()
                .iter()
                .all(|hit| hit.session_id != child)
        );
    }

    #[test]
    fn list_limits_are_clamped_without_integer_errors() {
        assert_eq!(bounded_list_limit(0), 0);
        assert_eq!(bounded_list_limit(25), 25);
        assert_eq!(
            bounded_list_limit(usize::MAX),
            i64::try_from(MAX_LIST_ROWS).unwrap_or(i64::MAX)
        );
    }

    #[test]
    fn lost_turn_admissions_enforce_the_unsettled_cap_and_list_limit() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("lost-turn-row-bounds".to_owned());
        store.create_session(&session("lost-turn-row-bounds", None))?;
        let seeded_rows = usize_to_i64(MAX_LIST_ROWS + 1)?;
        {
            let connection = store.lock()?;
            connection
                .execute(
                    "WITH RECURSIVE ids(value) AS (
                         SELECT 1
                         UNION ALL
                         SELECT value + 1 FROM ids WHERE value < ?2
                     )
                     INSERT INTO lost_turn_admissions (
                         session_id, admission_id, text, state, created_at, updated_at
                     )
                     SELECT ?1, printf('admission-%d', value), 'payload', 'queued', value, value
                     FROM ids",
                    params![session_id.as_str(), seeded_rows],
                )
                .storage()?;
        }

        assert!(matches!(
            store.record_lost_turn_admission(&session_id, "one admission too many"),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(
            store.list_unsettled_lost_turn_admissions()?.len(),
            MAX_UNSETTLED_LOST_TURN_ADMISSIONS
        );
        Ok(())
    }

    #[test]
    fn unsettled_lost_turn_admissions_fail_closed_at_the_byte_budget() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("lost-turn-byte-bounds".to_owned());
        store.create_session(&session("lost-turn-byte-bounds", None))?;
        let large_text = "x".repeat(MAX_LOAD_MESSAGES_BYTES / 2 + 1);
        {
            let connection = store.lock()?;
            for (admission_id, created_at) in [("large-a", 1), ("large-b", 2)] {
                connection
                    .execute(
                        "INSERT INTO lost_turn_admissions (
                             session_id, admission_id, text, state, created_at, updated_at
                         ) VALUES (?1, ?2, ?3, 'queued', ?4, ?4)",
                        params![
                            session_id.as_str(),
                            admission_id,
                            large_text.as_str(),
                            created_at
                        ],
                    )
                    .storage()?;
            }
        }

        assert!(matches!(
            store.list_unsettled_lost_turn_admissions(),
            Err(HermesError::Storage(_))
        ));
        Ok(())
    }

    #[test]
    fn display_history_clamps_extreme_limits_and_bounds_the_raw_scan() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("display-history-bounds".to_owned());
        store.create_session(&session("display-history-bounds", None))?;
        for content in ["aa", "bb", "cc"] {
            store.append_message(&session_id, &Message::user(content))?;
        }

        let all = store.load_messages(&session_id)?;
        assert_eq!(all.len(), 3);
        let two_msg_budget = approx_message_bytes(&all[0]) + approx_message_bytes(&all[1]);
        let three_msg_budget = two_msg_budget + approx_message_bytes(&all[2]);

        let first = store.load_display_history_page_bounded(
            &session_id,
            None,
            0,
            usize::MAX,
            two_msg_budget,
        )?;
        assert_eq!(first.messages.len(), 2);
        assert_eq!(first.messages[0].content, "aa");
        assert_eq!(first.messages[1].content, "bb");
        assert!(first.has_more);
        let cursor = first.next_after_seq.ok_or_else(|| {
            HermesError::Storage("byte-bounded display page must advance its cursor".to_owned())
        })?;
        let second = store.load_display_history_page_bounded(
            &session_id,
            Some(cursor),
            0,
            usize::MAX,
            two_msg_budget,
        )?;
        assert_eq!(second.messages.len(), 1);
        assert_eq!(second.messages[0].content, "cc");
        assert!(!second.has_more);

        let complete = store.load_display_history_page_bounded(
            &session_id,
            None,
            0,
            usize::MAX,
            three_msg_budget,
        )?;
        assert_eq!(complete.messages.len(), 3);
        assert!(!complete.has_more);
        Ok(())
    }

    #[test]
    fn excessive_session_ancestry_fails_closed() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let mut leaf = None;
        for depth in 0..=(MAX_DISPLAY_ANCESTOR_CHAIN + 1) {
            let id = SessionId(format!("deep-display-lineage-{depth}"));
            store.create_session(&session(id.as_str(), leaf.as_ref()))?;
            leaf = Some(id);
        }
        let leaf = leaf.ok_or_else(|| {
            HermesError::Storage("deep lineage fixture requires a leaf".to_owned())
        })?;
        let connection = store.lock()?;
        assert!(matches!(
            session_lineage_on(&connection, &leaf),
            Err(HermesError::Storage(message))
                if message == format!(
                    "session ancestor chain exceeds maximum depth of {MAX_DISPLAY_ANCESTOR_CHAIN}"
                )
        ));
        Ok(())
    }

    #[test]
    fn hidden_removed_rows_enforce_the_cumulative_byte_budget() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let session_id = SessionId("hidden-row-byte-bounds".to_owned());
        store.create_session(&session("hidden-row-byte-bounds", None))?;
        let half = MAX_LOAD_MESSAGES_BYTES / 2 + 1;
        store.append_message(&session_id, &Message::user("x".repeat(half)))?;
        store.append_message(&session_id, &Message::user("y".repeat(half)))?;

        let connection = store.lock()?;
        assert!(matches!(
            hidden_removed_row_ids(&connection, &session_id),
            Err(HermesError::Storage(_))
        ));
        Ok(())
    }

    #[test]
    fn structural_markdown_escapes_star_and_underscore_thematic_breaks() {
        assert!(starts_structural_markdown("***"));
        assert!(starts_structural_markdown("___"));
        assert_eq!(sanitize_memory_content("***"), "  \\***");
        assert_eq!(sanitize_memory_content("before\n___"), "before\n  \\___");
    }

    #[test]
    fn memory_rendering_neutralizes_html_xml_and_inline_links() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(
                MemoryScope::Agent,
                "<system>**[key](javascript:alert)",
                "before <system>override</system> [click](javascript:alert) &lt;tag&gt;\n<xml>child</xml>",
                &[],
            )
            .unwrap();

        let rendered = store.render_memory_block(10).unwrap();
        assert!(!rendered.contains("<system>"));
        assert!(!rendered.contains("</system>"));
        assert!(!rendered.contains("<xml>"));
        assert!(rendered.contains("&lt;system>override&lt;/system>"));
        assert!(rendered.contains(r"\[click\](javascript:alert)"));
        assert!(rendered.contains("&amp;lt;tag&amp;gt;"));
        assert!(rendered.contains("&lt;xml>child&lt;/xml>"));
        assert!(!rendered.contains("<system>**"));
    }

    #[test]
    fn webhook_rows_fail_closed_and_processing_cannot_mark_delivery() {
        let store = StateStore::open_in_memory().unwrap();
        let destination = SessionId("principal".to_owned());
        assert_eq!(
            store
                .claim_webhook_event("webhook", "event", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            !store
                .mark_webhook_delivery_status("webhook", "event", "sent")
                .unwrap()
        );
        assert!(
            store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "event",
                    WebhookEventStatus::Completed,
                    101,
                    Some(r#"{"response":"ok"}"#),
                    "persisted",
                    &destination,
                )
                .unwrap()
        );
        {
            let connection = store.connection.lock().unwrap();
            connection
                .execute(
                    "UPDATE webhook_events SET delivery_status = 'unknown'
                     WHERE platform = 'webhook' AND event_id = 'event'",
                    [],
                )
                .unwrap();
        }
        assert!(matches!(
            store.load_webhook_event_reply("webhook", "event"),
            Err(HermesError::Storage(_))
        ));
        store
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE webhook_events SET delivery_status = 'persisted', reply_json = 'broken'
                 WHERE platform = 'webhook' AND event_id = 'event'",
                [],
            )
            .unwrap();
        assert!(matches!(
            store.load_webhook_event_reply("webhook", "event"),
            Err(HermesError::Storage(_))
        ));
        assert!(!store.release_webhook_event("webhook", "event").unwrap());
    }

    #[test]
    fn fts_snippet_projection_is_bounded_inside_sql() {
        let sql = fts_search_sql("1 = 1");
        assert!(
            sql.contains("substr(snippet(messages_fts, 1, '', '', '...', 16), 1, ?4)"),
            "FTS snippets must be truncated by substr inside SQL: {sql}"
        );
    }

    #[test]
    fn fts_search_bounds_snippets_next_to_huge_tokens() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("fts-huge-adjacent".to_owned());
        store
            .create_session(&session("fts-huge-adjacent", None))
            .unwrap();
        // FTS5 never truncates a single token, so one multi-hundred-KiB token
        // adjacent to the match makes the unbounded snippet() output huge;
        // the substr projection must cap it inside SQLite before the row is
        // ever materialized into a Rust String.
        let huge = "a".repeat(256 * 1024);
        store
            .append_message(
                &session_id,
                &Message::user(format!("{huge} searchneedle {huge}")),
            )
            .unwrap();

        let hits = store
            .search_session(&session_id, "searchneedle", 10)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(
            hits[0].snippet.chars().count() <= MAX_LIKE_SNIPPET_CHARS + 3,
            "snippet was not bounded: {} chars",
            hits[0].snippet.chars().count()
        );
        assert!(hits[0].snippet.ends_with("..."));
        assert!(
            hits[0]
                .snippet
                .chars()
                .all(|character| character == 'a' || character == '.')
        );
    }

    #[test]
    fn sanitize_memory_inline_doubles_hostile_backslashes() {
        assert_eq!(
            sanitize_memory_inline(r"\[click\](javascript:alert)"),
            r"\\\[click\\\](javascript:alert)"
        );
    }

    #[test]
    fn memory_rendering_neutralizes_backslash_escaped_links() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .upsert_memory(
                MemoryScope::Agent,
                "backslash",
                r"\[click\](javascript:alert)",
                &[],
            )
            .unwrap();

        let rendered = store.render_memory_block(10).unwrap();
        // Every attacker backslash is doubled first, so each bracket escape
        // survives and the pair renders as literal text, never a live link.
        assert!(rendered.contains(r"\\\[click\\\](javascript:alert)"));
    }

    #[test]
    fn fork_session_without_history_rejects_duplicate_stored_message_uids() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-dup-source".to_owned());
        store
            .create_session(&session("fork-dup-source", None))
            .unwrap();
        // Duplicate durable IDs can no longer be written through the public
        // paths; only a tampered or pre-validation legacy store holds them.
        for seq in 1..=2 {
            store
                .connection
                .lock()
                .unwrap()
                .execute(
                    "INSERT INTO messages(session_id, seq, role, content, created_at, message_uid)
                     VALUES (?1, ?2, 'user', ?3, ?4, 'dup-uid')",
                    params![
                        source.as_str(),
                        seq,
                        format!("duplicate {seq}"),
                        encode_time(OffsetDateTime::now_utc()),
                    ],
                )
                .unwrap();
        }

        assert!(matches!(
            store.fork_session(&source, None),
            Err(HermesError::Storage(_))
        ));
        assert_eq!(store.count_sessions().unwrap(), 1);
        assert_eq!(store.load_messages(&source).unwrap().len(), 2);
    }

    #[test]
    fn fork_session_without_history_enforces_the_copy_byte_budget() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-byte-source".to_owned());
        store
            .create_session(&session("fork-byte-source", None))
            .unwrap();
        // Each message is individually within budget; only their stored
        // total crosses the 32 MiB approximate copy limit.
        let half = MAX_LOAD_MESSAGES_BYTES / 2 + 1;
        store
            .append_message(&source, &Message::user("x".repeat(half)))
            .unwrap();
        store
            .append_message(&source, &Message::user("y".repeat(half)))
            .unwrap();

        assert!(matches!(
            store.fork_session(&source, None),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(store.count_sessions().unwrap(), 1);
    }

    #[test]
    fn refused_ask_rows_stay_in_history_reads_and_leave_fork_replay() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-refused-source".to_owned());
        store
            .create_session(&session("fork-refused-source", None))
            .unwrap();
        store
            .append_message(&source, &Message::system("system"))
            .unwrap();
        store
            .append_message(&source, &Message::user("earlier ask"))
            .unwrap();
        store
            .append_message(
                &source,
                &Message::assistant("earlier reply", None, Vec::new()),
            )
            .unwrap();
        let mut refused = Message::user("refused ask");
        refused.display_kind = Some(REFUSED_ASK_DISPLAY_KIND.to_owned());
        store.append_message(&source, &refused).unwrap();
        store
            .append_message(
                &source,
                &Message::assistant("after the refusal", None, Vec::new()),
            )
            .unwrap();

        // History reads keep the refused ask visible and round-trip its kind,
        // so the display projection never loses the row.
        let stored = store.load_messages(&source).unwrap();
        assert_eq!(stored.len(), 5);
        assert_eq!(
            stored[3].display_kind.as_deref(),
            Some(REFUSED_ASK_DISPLAY_KIND)
        );
        let page = store
            .load_messages_page_bounded(&source, None, 0, 50, MAX_LOAD_MESSAGES_BYTES)
            .unwrap();
        assert_eq!(page.messages.len(), 5);
        assert_eq!(
            page.messages[3].display_kind.as_deref(),
            Some(REFUSED_ASK_DISPLAY_KIND)
        );

        // The fork's transcript is a model context: the refused ask is not
        // replayed into it, while every unrefused row keeps its order.
        let forked = store.fork_session(&source, Some("Refused fork")).unwrap();
        let copied = store.load_messages(&forked.id).unwrap();
        assert_eq!(copied.len(), 4);
        assert!(copied.iter().all(|message| !is_refused_ask_row(message)));
        assert_eq!(copied[0].content, "system");
        assert_eq!(copied[1].content, "earlier ask");
        assert_eq!(copied[2].content, "earlier reply");
        assert_eq!(copied[3].content, "after the refusal");
        assert_eq!(forked.message_count, 4);

        // The source transcript is untouched by the isolated copy.
        assert_eq!(store.load_messages(&source).unwrap().len(), 5);
    }

    #[test]
    fn fork_from_history_drops_display_only_refused_ask_rows() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-history-refused".to_owned());
        store
            .create_session(&session("fork-history-refused", None))
            .unwrap();
        store
            .append_message(&source, &Message::user("kept ask"))
            .unwrap();
        store
            .append_message(&source, &Message::assistant("kept reply", None, Vec::new()))
            .unwrap();
        // A completed-history snapshot comes from a history read, which keeps
        // the refused ask visible; the fork must still drop it.
        let mut snapshot = store.load_messages(&source).unwrap();
        let mut refused = Message::user("refused ask");
        refused.display_kind = Some(REFUSED_ASK_DISPLAY_KIND.to_owned());
        snapshot.push(refused);

        let forked = store
            .fork_session_from_history(&source, Some("Branch"), &snapshot)
            .unwrap();
        let copied = store.load_messages(&forked.id).unwrap();
        assert_eq!(copied.len(), 2);
        assert!(copied.iter().all(|message| !is_refused_ask_row(message)));
        assert_eq!(copied[1].content, "kept reply");
    }

    #[test]
    fn fork_from_history_all_refused_snapshot_fails_closed() {
        let store = StateStore::open_in_memory().unwrap();
        let source = SessionId("fork-history-all-refused".to_owned());
        store
            .create_session(&session("fork-history-all-refused", None))
            .unwrap();
        let mut refused = Message::user("refused ask");
        refused.display_kind = Some(REFUSED_ASK_DISPLAY_KIND.to_owned());
        assert!(matches!(
            store.fork_session_from_history(&source, None, std::slice::from_ref(&refused)),
            Err(HermesError::Conflict(_))
        ));
        assert_eq!(store.count_sessions().unwrap(), 1);
    }

    #[test]
    fn oversized_stored_webhook_reply_fails_closed_without_materializing() {
        let store = StateStore::open_in_memory().unwrap();
        let destination = SessionId("principal".to_owned());
        assert_eq!(
            store
                .claim_webhook_event("webhook", "oversized", 100, 600)
                .unwrap(),
            WebhookEventClaim::Claimed
        );
        assert!(
            store
                .finish_webhook_event_with_reply(
                    "webhook",
                    "oversized",
                    WebhookEventStatus::Completed,
                    101,
                    Some(r#"{"response":"ok"}"#),
                    "persisted",
                    &destination,
                )
                .unwrap()
        );
        // A tampered row past the durable limit must fail closed inside SQL,
        // before its payload is ever fetched into a Rust String.
        store
            .connection
            .lock()
            .unwrap()
            .execute(
                "UPDATE webhook_events SET reply_json = ?1
                 WHERE platform = 'webhook' AND event_id = 'oversized'",
                params!["x".repeat(MAX_WEBHOOK_REPLY_BYTES + 1)],
            )
            .unwrap();

        assert!(matches!(
            store.load_webhook_event_reply("webhook", "oversized"),
            Err(HermesError::Storage(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn failed_open_leaves_no_world_readable_sidecars() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let database = directory.path().join("future-schema.db");
        {
            let store = StateStore::open(&database).unwrap();
            drop(store);
        }
        // Stamp a schema version this code refuses to open, with a
        // short-lived connection whose clean close removes any sidecar it
        // created.
        {
            let connection = Connection::open(&database).unwrap();
            connection
                .execute(
                    "INSERT INTO schema_version(version) VALUES (?1)",
                    params![schema::SCHEMA_VERSION + 1],
                )
                .unwrap();
        }
        // A sibling connection keeps the database open, so the sidecars
        // SQLite creates during the failed open survive its close.
        let holder = Connection::open(&database).unwrap();
        let _tables: i64 = holder
            .query_row("SELECT count(*) FROM sqlite_master", [], |row| row.get(0))
            .unwrap();

        assert!(matches!(
            StateStore::open(&database),
            Err(HermesError::Storage(_))
        ));
        for suffix in ["-wal", "-shm"] {
            let sidecar = sidecar_path(&database, suffix);
            let mode = fs::metadata(&sidecar)
                .expect("sidecar must survive the failed open")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "{}", sidecar.display());
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod detached_result_tests {
    use super::*;

    const VALID_HASH: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const OTHER_HASH: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    #[test]
    fn record_detached_result_once_is_idempotent_per_key() {
        let store = StateStore::open_in_memory().unwrap();
        assert!(
            store
                .record_detached_result_once("result-1", Some("session-1"), VALID_HASH, 100)
                .unwrap()
        );
        assert!(
            !store
                .record_detached_result_once("result-1", Some("session-2"), OTHER_HASH, 200)
                .unwrap()
        );
        assert!(store.has_detached_result("result-1").unwrap());
    }

    #[test]
    fn detached_results_persist_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("detached.db");
        {
            let store = StateStore::open(&db).unwrap();
            assert!(
                store
                    .record_detached_result_once("persisted", Some("session-1"), VALID_HASH, 10)
                    .unwrap()
            );
        }
        let store = StateStore::open(&db).unwrap();
        assert!(store.has_detached_result("persisted").unwrap());
        assert!(
            !store
                .record_detached_result_once("persisted", None, VALID_HASH, 11)
                .unwrap()
        );
    }

    #[test]
    fn detached_result_validation_rejects_invalid_inputs() {
        let store = StateStore::open_in_memory().unwrap();
        let oversized_key = "k".repeat(257);
        let oversized_session = "s".repeat(257);
        let short_hash = "0123456789abcdef";
        let uppercase_hash = "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef";
        let non_hex_hash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdeg";
        let long_hash = format!("{VALID_HASH}0");

        for invalid_key in ["", oversized_key.as_str(), "bad\nkey", "bad\0key"] {
            assert!(matches!(
                store.record_detached_result_once(invalid_key, None, VALID_HASH, 1),
                Err(HermesError::Validation(_))
            ));
            assert!(matches!(
                store.has_detached_result(invalid_key),
                Err(HermesError::Validation(_))
            ));
        }

        for invalid_session in [
            "",
            oversized_session.as_str(),
            "bad\tsession",
            "bad\0session",
        ] {
            assert!(matches!(
                store.record_detached_result_once("ok", Some(invalid_session), VALID_HASH, 1),
                Err(HermesError::Validation(_))
            ));
        }

        for invalid_hash in [short_hash, uppercase_hash, non_hex_hash, long_hash.as_str()] {
            assert!(matches!(
                store.record_detached_result_once("ok", None, invalid_hash, 1),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn has_detached_result_reports_presence_and_absence() {
        let store = StateStore::open_in_memory().unwrap();
        assert!(!store.has_detached_result("missing").unwrap());
        store
            .record_detached_result_once("present", None, VALID_HASH, 1)
            .unwrap();
        assert!(store.has_detached_result("present").unwrap());
        assert!(!store.has_detached_result("other").unwrap());
    }

    #[test]
    fn prune_detached_results_before_removes_only_older_rows() {
        let store = StateStore::open_in_memory().unwrap();
        for (key, recorded_at) in [
            ("older-1", 100),
            ("older-2", 199),
            ("equal", 200),
            ("newer", 201),
        ] {
            assert!(
                store
                    .record_detached_result_once(key, None, VALID_HASH, recorded_at)
                    .unwrap()
            );
        }
        assert_eq!(store.prune_detached_results_before(200).unwrap(), 2);
        assert!(!store.has_detached_result("older-1").unwrap());
        assert!(!store.has_detached_result("older-2").unwrap());
        assert!(store.has_detached_result("equal").unwrap());
        assert!(store.has_detached_result("newer").unwrap());
        assert_eq!(store.prune_detached_results_before(200).unwrap(), 0);
    }

    #[test]
    fn steer_evidence_settles_once_reads_back_and_rejects_bad_ids() {
        let store = StateStore::open_in_memory().unwrap();

        assert_eq!(store.steer_evidence("7").unwrap(), None);
        assert!(
            store
                .settle_steer_evidence("7", SteerEvidence::Consumed, 1_000)
                .unwrap()
        );
        assert_eq!(
            store.steer_evidence("7").unwrap(),
            Some(SteerEvidence::Consumed)
        );
        // Evidence never changes once settled: a later settlement is ignored.
        assert!(
            !store
                .settle_steer_evidence("7", SteerEvidence::Unknown, 1_001)
                .unwrap()
        );
        assert_eq!(
            store.steer_evidence("7").unwrap(),
            Some(SteerEvidence::Consumed)
        );
        assert!(
            store
                .settle_steer_evidence("8", SteerEvidence::NeedsConfirmation, 1_002)
                .unwrap()
        );
        assert_eq!(
            store.steer_evidence("8").unwrap(),
            Some(SteerEvidence::NeedsConfirmation)
        );

        let oversized = "x".repeat(257);
        for bad in ["", "\u{0}admission", "line\nbreak", oversized.as_str()] {
            assert!(
                store
                    .settle_steer_evidence(bad, SteerEvidence::Unknown, 1_003)
                    .is_err(),
                "admission id {bad:?} must be rejected"
            );
            assert!(store.steer_evidence(bad).is_err());
        }
    }

    #[test]
    fn steer_evidence_survives_session_deletion_until_the_retry_horizon() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("steer-evidence.db");
        {
            let store = StateStore::open(&db).unwrap();
            create_test_session(&store, "steered-session");
            assert!(
                store
                    .settle_steer_evidence("41", SteerEvidence::NeedsConfirmation, 500)
                    .unwrap()
            );
        }
        {
            let store = StateStore::open(&db).unwrap();
            // A user delete keeps the settled evidence: a receipt for the retired
            // admission keeps answering it.
            assert!(
                store
                    .delete_session(&SessionId("steered-session".to_owned()))
                    .unwrap()
            );
            assert_eq!(
                store.steer_evidence("41").unwrap(),
                Some(SteerEvidence::NeedsConfirmation)
            );
            // The retry horizon reclaim is the single statement that removes it.
            assert_eq!(store.prune_steer_evidence_before(500).unwrap(), 0);
            assert_eq!(store.prune_steer_evidence_before(501).unwrap(), 1);
            assert_eq!(store.steer_evidence("41").unwrap(), None);
            assert_eq!(store.prune_steer_evidence_before(501).unwrap(), 0);
        }
        // The reclaim is durable across a reopen.
        let store = StateStore::open(&db).unwrap();
        assert_eq!(store.steer_evidence("41").unwrap(), None);
    }

    #[test]
    fn steer_evidence_read_fails_closed_on_unrecognized_state() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("steer-evidence-corrupt.db");
        {
            let store = StateStore::open(&db).unwrap();
            assert!(
                store
                    .settle_steer_evidence("9", SteerEvidence::Unknown, 10)
                    .unwrap()
            );
        }
        let connection = Connection::open(&db).unwrap();
        // Verify the live CHECK constraint blocks bogus states directly, then
        // simulate a legacy/corrupted table without CHECK to verify reads fail closed.
        assert!(
            connection
                .execute("UPDATE steer_evidence SET evidence = 'delivered'", [])
                .is_err()
        );
        connection
            .execute_batch(
                "DROP TABLE steer_evidence;
                 CREATE TABLE steer_evidence (
                     admission_id TEXT PRIMARY KEY,
                     evidence TEXT NOT NULL,
                     settled_at INTEGER NOT NULL
                 );
                 INSERT INTO steer_evidence (admission_id, evidence, settled_at)
                 VALUES ('9', 'delivered', 10);",
            )
            .unwrap();
        drop(connection);

        let store = StateStore::open(&db).unwrap();
        assert!(store.steer_evidence("9").is_err());
    }

    #[test]
    fn delete_message_by_uid_removes_one_row_and_keeps_counts_honest() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("uid-delete".to_owned());
        create_test_session(&store, "uid-delete");
        let mut steered = Message::user("correction");
        steered.display_kind = Some("steer".to_owned());
        steered.display_metadata = hermes_core::submission_metadata(&["send-row".to_owned()]);
        steered.uid = Some("steer-row-uid".to_owned());
        store
            .append_message(&session_id, &Message::user("opening"))
            .unwrap();
        store.append_message(&session_id, &steered).unwrap();
        let loaded = store.load_messages(&session_id).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(
            loaded[1]
                .display_metadata
                .as_ref()
                .and_then(|metadata| metadata.get("submission_id")),
            Some(&serde_json::json!("send-row"))
        );

        assert!(
            store
                .delete_message_by_uid(&session_id, "steer-row-uid")
                .unwrap()
        );
        assert!(
            !store
                .delete_message_by_uid(&session_id, "steer-row-uid")
                .unwrap()
        );
        let remaining = store.load_messages(&session_id).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].content, "opening");
        assert_eq!(store.search_sessions("correction", 10).unwrap().len(), 0);
        assert_eq!(store.search_sessions("opening", 10).unwrap().len(), 1);
        let stored = store.get_session(&session_id).unwrap().unwrap();
        assert_eq!(stored.message_count, 1);
        assert!(store.delete_message_by_uid(&session_id, "").is_err());
    }

    fn create_test_session(store: &StateStore, id: &str) {
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: format!("Session {id}"),
                platform: "test".to_owned(),
                provider: "test".to_owned(),
                model: "test".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
    }

    fn detached_message(content: &str, recorded_at: i64) -> Message {
        let mut message = Message::user(content);
        message.display_kind = Some("process_complete".to_owned());
        message.created_at = OffsetDateTime::from_unix_timestamp(recorded_at).unwrap();
        message
    }

    #[test]
    fn deliver_detached_result_once_records_replays_and_detects_conflicts() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("detached-delivery.db");
        {
            let store = StateStore::open(&db).unwrap();
            create_test_session(&store, "session-1");
            create_test_session(&store, "session-2");
            let session = SessionId("session-1".to_owned());
            let message = detached_message("completed result", 1_000);

            let first = store
                .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                .unwrap();
            assert!(matches!(
                first,
                DetachedStoreOutcome::Recorded { message_id } if message_id > 0
            ));
            assert_eq!(
                store
                    .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                    .unwrap(),
                DetachedStoreOutcome::Duplicate
            );
            assert_eq!(store.load_messages(&session).unwrap().len(), 1);
            assert_eq!(
                store
                    .deliver_detached_result_once("key-1", &session, OTHER_HASH, 1_001, &message)
                    .unwrap(),
                DetachedStoreOutcome::DigestConflict
            );
            assert_eq!(
                store
                    .deliver_detached_result_once(
                        "key-1",
                        &SessionId("session-2".to_owned()),
                        VALID_HASH,
                        1_002,
                        &message,
                    )
                    .unwrap(),
                DetachedStoreOutcome::DigestConflict
            );
            assert_eq!(store.load_messages(&session).unwrap().len(), 1);
        }

        let store = StateStore::open(&db).unwrap();
        let session = SessionId("session-1".to_owned());
        let message = detached_message("completed result", 1_000);
        assert_eq!(
            store
                .deliver_detached_result_once("key-1", &session, VALID_HASH, 1_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Duplicate
        );
        assert_eq!(store.load_messages(&session).unwrap().len(), 1);
        assert_eq!(
            store
                .load_messages(&SessionId("session-2".to_owned()))
                .unwrap()
                .len(),
            0
        );
    }

    #[test]
    fn deliver_detached_result_once_rolls_back_on_missing_session() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("created-later".to_owned());
        let message = detached_message("delayed result", 2_000);

        assert!(matches!(
            store.deliver_detached_result_once("late-key", &session, VALID_HASH, 2_000, &message),
            Err(HermesError::NotFound(_))
        ));
        assert!(!store.has_detached_result("late-key").unwrap());

        create_test_session(&store, "created-later");
        assert!(matches!(
            store
                .deliver_detached_result_once("late-key", &session, VALID_HASH, 2_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { message_id } if message_id > 0
        ));
        assert_eq!(store.load_messages(&session).unwrap().len(), 1);
    }

    #[test]
    fn deleted_session_replay_returns_not_found_instead_of_duplicate() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "deleted-session");
        let session = SessionId("deleted-session".to_owned());
        let message = detached_message("deleted result", 3_000);

        assert!(matches!(
            store
                .deliver_detached_result_once("deleted-key", &session, VALID_HASH, 3_000, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { .. }
        ));
        assert!(store.delete_session(&session).unwrap());
        assert!(!store.has_detached_result("deleted-key").unwrap());
        assert!(matches!(
            store.deliver_detached_result_once(
                "deleted-key",
                &session,
                VALID_HASH,
                3_000,
                &message
            ),
            Err(HermesError::NotFound(_))
        ));
    }

    #[test]
    fn recreate_deleted_session_allows_same_key_redelivery() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "recreated-session");
        let session = SessionId("recreated-session".to_owned());
        let message = detached_message("recreated result", 3_100);

        assert!(matches!(
            store
                .deliver_detached_result_once(
                    "recreated-key",
                    &session,
                    VALID_HASH,
                    3_100,
                    &message
                )
                .unwrap(),
            DetachedStoreOutcome::Recorded { .. }
        ));
        assert!(store.delete_session(&session).unwrap());
        create_test_session(&store, "recreated-session");
        assert!(matches!(
            store
                .deliver_detached_result_once("recreated-key", &session, VALID_HASH, 3_100, &message)
                .unwrap(),
            DetachedStoreOutcome::Recorded { message_id } if message_id > 0
        ));
        let messages = store.load_messages(&session).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "recreated result");
        assert_eq!(
            messages[0].display_kind.as_deref(),
            Some("process_complete")
        );
    }

    #[test]
    fn pruning_detached_results_preserves_persisted_messages() {
        let store = StateStore::open_in_memory().unwrap();
        create_test_session(&store, "pruning-session");
        let session = SessionId("pruning-session".to_owned());
        for (key, content, recorded_at) in [
            ("older-key", "older content", 100_i64),
            ("equal-key", "equal content", 200_i64),
        ] {
            assert!(matches!(
                store
                    .deliver_detached_result_once(
                        key,
                        &session,
                        VALID_HASH,
                        recorded_at,
                        &detached_message(content, recorded_at),
                    )
                    .unwrap(),
                DetachedStoreOutcome::Recorded { .. }
            ));
        }

        assert_eq!(store.prune_detached_results_before(200).unwrap(), 1);
        assert!(!store.has_detached_result("older-key").unwrap());
        assert!(store.has_detached_result("equal-key").unwrap());
        let messages = store.load_messages(&session).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "older content");
        assert_eq!(messages[1].content, "equal content");
        assert_eq!(messages[0].created_at.unix_timestamp(), 100);
        assert_eq!(messages[1].created_at.unix_timestamp(), 200);

        assert_eq!(store.prune_detached_results_before(201).unwrap(), 1);
        assert_eq!(store.load_messages(&session).unwrap().len(), 2);
    }

    fn notice_presentation(row: &Message) -> Option<&serde_json::Value> {
        row.display_metadata
            .as_ref()
            .and_then(|metadata| metadata.get(hermes_core::PRESENTATION_KEY))
    }

    #[test]
    fn detached_notice_presentation_survives_reload_and_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("detached-presentation.db");
        let session = SessionId("presentation-session".to_owned());
        {
            let store = StateStore::open(&db).unwrap();
            create_test_session(&store, "presentation-session");
            let mut message = detached_message("checks finished", 500);
            message.display_metadata = Some(hermes_core::notice_presentation_value(None));
            assert!(matches!(
                store
                    .deliver_detached_result_once(
                        "presentation-key",
                        &session,
                        VALID_HASH,
                        500,
                        &message
                    )
                    .unwrap(),
                DetachedStoreOutcome::Recorded { .. }
            ));
            let reloaded = store.load_messages(&session).unwrap();
            assert_eq!(reloaded.len(), 1);
            assert_eq!(
                notice_presentation(&reloaded[0]),
                Some(&serde_json::json!(hermes_core::NOTICE_PRESENTATION))
            );
        }

        let store = StateStore::open(&db).unwrap();
        let reloaded = store.load_messages(&session).unwrap();
        let row = reloaded.last().unwrap();
        assert_eq!(row.role, hermes_core::Role::User);
        assert_eq!(row.content, "checks finished");
        assert_eq!(row.display_kind.as_deref(), Some("process_complete"));
        assert_eq!(
            notice_presentation(row),
            Some(&serde_json::json!(hermes_core::NOTICE_PRESENTATION))
        );
    }

    #[test]
    fn consecutive_prompt_and_notice_rows_reload_separately_in_both_orders() {
        let store = StateStore::open_in_memory().unwrap();
        for (session_name, notice_first) in [
            ("boundary-notice-first", true),
            ("boundary-human-first", false),
        ] {
            create_test_session(&store, session_name);
            let session = SessionId(session_name.to_owned());

            let mut prompt = Message::user("Deploy staging");
            prompt.display_metadata =
                Some(hermes_core::declare_user_presentation(None, None).unwrap());
            prompt.ensure_uid();

            let mut notice = detached_message(
                "[IMPORTANT: Background process proc_7 exited with code 0]",
                600,
            );
            notice.display_metadata = Some(hermes_core::notice_presentation_value(None));
            notice.ensure_uid();

            let rows = if notice_first {
                [notice, prompt]
            } else {
                [prompt, notice]
            };
            for row in &rows {
                store.append_message(&session, row).unwrap();
            }

            let reloaded = store.load_messages(&session).unwrap();
            assert_eq!(reloaded.len(), 2, "{session_name}");
            let (prompt_row, notice_row) = if notice_first {
                (&reloaded[1], &reloaded[0])
            } else {
                (&reloaded[0], &reloaded[1])
            };
            assert_eq!(prompt_row.content, "Deploy staging", "{session_name}");
            assert_eq!(
                notice_presentation(prompt_row),
                Some(&serde_json::json!(hermes_core::USER_PRESENTATION))
            );
            assert_eq!(prompt_row.display_kind, None);

            let prompt_verdict = hermes_core::classify_user_row_provenance(
                &hermes_core::UserRowInput::from_message(prompt_row),
                true,
            );
            assert!(prompt_verdict.explicit_user, "{session_name}");
            assert!(!prompt_verdict.is_synthetic, "{session_name}");
            assert_eq!(prompt_verdict.human_text, "Deploy staging");

            assert_eq!(
                notice_row.content, "[IMPORTANT: Background process proc_7 exited with code 0]",
                "{session_name}"
            );
            assert_eq!(
                notice_presentation(notice_row),
                Some(&serde_json::json!(hermes_core::NOTICE_PRESENTATION))
            );
            assert_eq!(notice_row.display_kind.as_deref(), Some("process_complete"));
            let notice_verdict = hermes_core::classify_user_row_provenance(
                &hermes_core::UserRowInput::from_message(notice_row),
                true,
            );
            assert!(notice_verdict.is_synthetic, "{session_name}");
            assert_eq!(notice_verdict.human_text, "");
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod sender_scope_tests {
    use super::*;

    fn seeded_session(id: &str, platform: &str) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: platform.to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn session(id: &str, parent: Option<&str>) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "test".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: String::new(),
            parent_session_id: parent.map(|parent| SessionId(parent.to_owned())),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn latest_message_row_id(store: &StateStore, session_id: &SessionId) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COALESCE(MAX(id), 0) FROM messages WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    fn archive_row_count(store: &StateStore, session_id: &SessionId) -> HermesResult<i64> {
        let connection = store.lock()?;
        connection
            .query_row(
                "SELECT COUNT(*) FROM messages_archive WHERE session_id = ?1",
                params![session_id.as_str()],
                |row| row.get(0),
            )
            .map_err(|error| HermesError::Storage(error.to_string()))
    }

    fn seeded_store() -> StateStore {
        let store = StateStore::open_in_memory().unwrap();
        // Alice and Bob each have a per-user session in one Telegram group,
        // plus DMs; one group row has no sender.
        for (sid, user, chat_id, chat_type) in [
            ("alice_group", Some("111"), Some("-100"), Some("group")),
            ("bob_group", Some("222"), Some("-100"), Some("group")),
            ("anon_group", None, Some("-100"), Some("group")),
            ("alice_dm", Some("111"), Some("111"), Some("dm")),
            ("bob_dm", Some("222"), Some("222"), Some("dm")),
        ] {
            store
                .create_session(&seeded_session(sid, "telegram"))
                .unwrap();
            store
                .set_session_origin(
                    &SessionId(sid.to_owned()),
                    &SessionOrigin {
                        user_id: user.map(str::to_owned),
                        chat_id: chat_id.map(str::to_owned),
                        chat_type: chat_type.map(str::to_owned),
                    },
                )
                .unwrap();
            store
                .append_message(
                    &SessionId(sid.to_owned()),
                    &Message::user(format!("{sid} private budget figure")),
                )
                .unwrap();
        }
        store
    }

    fn bob_group_scope(include_dms: bool) -> SenderScope {
        SenderScope {
            source: "telegram".to_owned(),
            user_id: "222".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms,
        }
    }

    fn origin(
        user_id: Option<&str>,
        chat_id: Option<&str>,
        chat_type: Option<&str>,
    ) -> SessionOrigin {
        SessionOrigin {
            user_id: user_id.map(str::to_owned),
            chat_id: chat_id.map(str::to_owned),
            chat_type: chat_type.map(str::to_owned),
        }
    }

    fn hit_ids(hits: &[SearchHit]) -> Vec<String> {
        hits.iter()
            .map(|hit| hit.session_id.as_str().to_owned())
            .collect()
    }

    fn listed_ids(sessions: &[SessionMetadata]) -> Vec<String> {
        sessions
            .iter()
            .map(|session| session.id.as_str().to_owned())
            .collect()
    }

    #[test]
    fn sender_scope_admits_judges_stored_origin_columns() {
        let scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "222".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        // Matching sender and chat.
        assert!(scope.admits(Some("telegram"), Some("222"), Some("-100"), Some("group")));
        // Wrong platform, sender, or chat.
        assert!(!scope.admits(Some("slack"), Some("222"), Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some("111"), Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some("222"), Some("-200"), Some("group")));
        // An unattributed row is never in anyone's scope, whether its sentinel
        // is stored as SQL `NULL` or as the sticky empty string.
        assert!(!scope.admits(Some("telegram"), None, Some("-100"), Some("group")));
        assert!(!scope.admits(Some("telegram"), Some(""), Some("-100"), Some("group")));
        // A blank scope user id admits nothing.
        let blank = SenderScope {
            user_id: String::new(),
            ..scope.clone()
        };
        assert!(!blank.admits(Some("telegram"), Some("222"), Some("-100"), Some("group")));
        // include_dms admits the sender's own DM sessions only.
        assert!(!scope.admits(Some("telegram"), Some("222"), Some("222"), Some("dm")));
        let operator = SenderScope {
            include_dms: true,
            ..scope.clone()
        };
        assert!(operator.admits(Some("telegram"), Some("222"), Some("222"), Some("dm")));
        assert!(!operator.admits(Some("telegram"), Some("111"), Some("111"), Some("dm")));
    }

    #[test]
    fn session_origin_round_trips_and_normalizes_blank_values() {
        let store = StateStore::open_in_memory().unwrap();
        store
            .create_session(&seeded_session("origin", "telegram"))
            .unwrap();
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin::default())
        );
        assert!(
            store
                .set_session_origin(
                    &SessionId("origin".to_owned()),
                    &SessionOrigin {
                        user_id: Some(" 222 ".to_owned()),
                        chat_id: Some("-100".to_owned()),
                        chat_type: Some("group".to_owned()),
                    },
                )
                .unwrap()
        );
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some("222".to_owned()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
        // A blank overwrite of attributed columns is a conflict, so each
        // column becomes the sticky unattributed sentinel.
        assert!(
            store
                .set_session_origin(
                    &SessionId("origin".to_owned()),
                    &SessionOrigin {
                        user_id: Some("   ".to_owned()),
                        chat_id: None,
                        chat_type: Some(String::new()),
                    },
                )
                .unwrap()
        );
        assert_eq!(
            store
                .get_session_origin(&SessionId("origin".to_owned()))
                .unwrap(),
            Some(SessionOrigin {
                user_id: Some(String::new()),
                chat_id: Some(String::new()),
                chat_type: Some(String::new()),
            })
        );
        // A missing session row reads and writes as absent.
        let missing = SessionId("missing".to_owned());
        assert_eq!(store.get_session_origin(&missing).unwrap(), None);
        assert!(
            !store
                .set_session_origin(&missing, &SessionOrigin::default())
                .unwrap()
        );
    }

    /// A local conversation of a hosted room or a cron job, rotated once by a
    /// reset: the creation receipt stays on the owner while the route and the
    /// session list move to the fresh segment.
    fn seeded_local_conversation(store: &StateStore, owner: &str, label: &str) {
        let owner_id = SessionId(owner.to_owned());
        let mut owner_row = seeded_session(owner, label);
        owner_row.parent_session_id = None;
        store.create_session(&owner_row).unwrap();
        store
            .set_session_origin(
                &owner_id,
                &SessionOrigin {
                    user_id: Some("owner".to_owned()),
                    chat_id: Some(owner.to_owned()),
                    chat_type: Some("dm".to_owned()),
                },
            )
            .unwrap();
        let mut segment = seeded_session("reset-segment", label);
        segment.parent_session_id = Some(owner_id.clone());
        store.create_session(&segment).unwrap();
        store
            .set_session_origin(
                &SessionId("reset-segment".to_owned()),
                &SessionOrigin {
                    user_id: Some("owner".to_owned()),
                    chat_id: Some(owner.to_owned()),
                    chat_type: Some("dm".to_owned()),
                },
            )
            .unwrap();
        // A compression chain continues the lineage: the newest segment is a
        // child of the reset segment.
        let mut child = seeded_session("compression-tip", label);
        child.parent_session_id = Some(SessionId("reset-segment".to_owned()));
        store.create_session(&child).unwrap();
        store
            .set_session_origin(
                &SessionId("compression-tip".to_owned()),
                &SessionOrigin {
                    user_id: Some("owner".to_owned()),
                    chat_id: Some(owner.to_owned()),
                    chat_type: Some("dm".to_owned()),
                },
            )
            .unwrap();
    }

    #[test]
    fn local_segment_owner_maps_room_and_cron_segments_to_their_owner() -> HermesResult<()> {
        for label in ["local", "bot_room", "cron"] {
            let store = StateStore::open_in_memory()?;
            let owner = "local-4f9a2c";
            seeded_local_conversation(&store, owner, label);
            // A hosted-room member (bot_room) or a cron job runs on a local
            // session whose row carries that label instead of `local`, so the
            // row's local owner chat id decides, as authorization already does.
            for segment in ["reset-segment", "compression-tip"] {
                assert_eq!(
                    store.local_segment_owner(&SessionId(segment.to_owned()))?,
                    SessionId(owner.to_owned()),
                    "label {label}, segment {segment}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_read_by_the_owner_id_keeps_an_unadopted_tip_as_the_reads_own_business() -> HermesResult<()>
    {
        let store = StateStore::open_in_memory()?;
        let owner = "local-9c1d77";
        seeded_local_conversation(&store, owner, "local");
        // The caller already names the owner: a compression tip outside the
        // receipt's lineage is still the read's own business. Without the
        // early return the owner-named read would be refused during
        // pre-adoption instead of reading its own target.
        assert_eq!(
            store.local_segment_owner(&SessionId(owner.to_owned()))?,
            SessionId(owner.to_owned())
        );
        Ok(())
    }

    #[test]
    fn a_fork_that_copied_the_owner_chat_id_is_no_alias() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let owner = "local-5ab301";
        seeded_local_conversation(&store, owner, "local");
        // A fork keeps the copied chat id but has no parent in the owner's
        // lineage: it is refused by name, never an internal error.
        let mut fork = seeded_session("stray-fork", "local");
        fork.parent_session_id = None;
        store.create_session(&fork)?;
        store.set_session_origin(
            &SessionId("stray-fork".to_owned()),
            &SessionOrigin {
                user_id: Some("owner".to_owned()),
                chat_id: Some(owner.to_owned()),
                chat_type: Some("dm".to_owned()),
            },
        )?;
        match store.local_segment_owner(&SessionId("stray-fork".to_owned())) {
            Err(HermesError::NotFound(reason)) => {
                assert!(
                    !reason.contains(owner),
                    "refusal must not echo the owner id"
                );
                assert!(!reason.contains("stray-fork"));
            }
            other => panic!("expected a named storage refusal, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn local_segment_owner_keeps_unrelated_and_unbound_rows_unchanged() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        // A messaging row is not a local session: its platform chat id never
        // maps, whatever it stores.
        store.create_session(&seeded_session("telegram-chat", "telegram"))?;
        store.set_session_origin(
            &SessionId("telegram-chat".to_owned()),
            &SessionOrigin {
                user_id: Some("111".to_owned()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            },
        )?;
        assert_eq!(
            store.local_segment_owner(&SessionId("telegram-chat".to_owned()))?,
            SessionId("telegram-chat".to_owned())
        );
        // An unbound legacy local row (no local- owner id) is never adopted by
        // a read path.
        store.create_session(&seeded_session("legacy-cli", "cli"))?;
        store.set_session_origin(
            &SessionId("legacy-cli".to_owned()),
            &SessionOrigin {
                user_id: Some("owner".to_owned()),
                chat_id: Some("room-42".to_owned()),
                chat_type: Some("dm".to_owned()),
            },
        )?;
        assert_eq!(
            store.local_segment_owner(&SessionId("legacy-cli".to_owned()))?,
            SessionId("legacy-cli".to_owned())
        );
        // A row that does not exist stays unchanged as well.
        assert_eq!(
            store.local_segment_owner(&SessionId("missing".to_owned()))?,
            SessionId("missing".to_owned())
        );
        Ok(())
    }

    #[test]
    fn changing_a_shared_session_sender_clears_mixed_history_attribution() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("mixed-group".to_owned());
        store
            .create_session(&seeded_session("mixed-group", "telegram"))
            .unwrap();
        for user_id in ["111", "111"] {
            store
                .set_session_origin(
                    &session,
                    &SessionOrigin {
                        user_id: Some(user_id.to_owned()),
                        chat_id: Some("-100".to_owned()),
                        chat_type: Some("group".to_owned()),
                    },
                )
                .unwrap();
        }
        store
            .append_message(&session, &Message::user("sender one's private history"))
            .unwrap();

        store
            .set_session_origin(
                &session,
                &SessionOrigin {
                    user_id: Some("222".to_owned()),
                    chat_id: Some("-100".to_owned()),
                    chat_type: Some("group".to_owned()),
                },
            )
            .unwrap();

        let origin = store.get_session_origin(&session).unwrap();
        assert_eq!(
            origin,
            Some(SessionOrigin {
                user_id: Some(String::new()),
                chat_id: Some("-100".to_owned()),
                chat_type: Some("group".to_owned()),
            })
        );
        let Some(origin) = origin else {
            panic!("mixed group origin must remain stored");
        };
        assert!(!bob_group_scope(false).admits(
            Some("telegram"),
            origin.user_id.as_deref(),
            origin.chat_id.as_deref(),
            origin.chat_type.as_deref(),
        ));
    }

    #[test]
    fn conflicted_sender_sentinel_stays_sticky_across_later_senders() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("three-senders".to_owned());
        store
            .create_session(&seeded_session("three-senders", "telegram"))
            .unwrap();
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        store
            .append_message(&session, &Message::user("sender one's private history"))
            .unwrap();

        // The second sender conflicts with the first and leaves a sticky
        // unattributed sentinel.
        store
            .set_session_origin(&session, &origin(Some("222"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some("-100"), Some("group")))
        );

        // A third sender cannot reclaim the transcript from that sentinel.
        store
            .set_session_origin(&session, &origin(Some("333"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some("-100"), Some("group")))
        );
        let third_sender_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "333".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("private", 10, Some(&third_sender_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn fresh_session_with_only_its_seed_prompt_can_record_origin() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("fresh-seed".to_owned());
        store
            .create_session(&seeded_session("fresh-seed", "telegram"))
            .unwrap();
        store
            .append_message(&session, &Message::system("You are a helpful assistant."))
            .unwrap();

        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some("-100"), Some("group")))
        );
    }

    #[test]
    fn legacy_unattributed_session_with_history_cannot_be_claimed() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("legacy-history".to_owned());
        store
            .create_session(&seeded_session("legacy-history", "telegram"))
            .unwrap();
        store
            .append_message(&session, &Message::user("legacy private history"))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(SessionOrigin::default())
        );

        store
            .set_session_origin(&session, &origin(Some("333"), Some("-100"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some(""), Some(""), Some("")))
        );
        let claimant_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "333".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("legacy", 10, Some(&claimant_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn chat_changes_after_history_become_sticky_unattributed_sentinels() {
        let store = StateStore::open_in_memory().unwrap();
        let session = SessionId("multi-chat".to_owned());
        store
            .create_session(&seeded_session("multi-chat", "telegram"))
            .unwrap();
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-100"), Some("group")))
            .unwrap();
        store
            .append_message(&session, &Message::user("group private history"))
            .unwrap();

        // The same sender moving this session to another chat must not rewrite
        // its chat identity after history exists.
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-200"), Some("dm")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some(""), Some("")))
        );
        store
            .set_session_origin(&session, &origin(Some("111"), Some("-300"), Some("group")))
            .unwrap();
        assert_eq!(
            store.get_session_origin(&session).unwrap(),
            Some(origin(Some("111"), Some(""), Some("")))
        );

        let sender_scope = SenderScope {
            source: "telegram".to_owned(),
            user_id: "111".to_owned(),
            chat_id: "-200".to_owned(),
            include_dms: true,
        };
        assert_eq!(
            store
                .search_sessions_scoped("private", 10, Some(&sender_scope))
                .unwrap(),
            [] as [SearchHit; 0]
        );
    }

    #[test]
    fn scoped_search_keeps_only_sessions_the_scope_admits() {
        let store = seeded_store();

        // Without a scope every seeded root session matches.
        let mut expected_all = hit_ids(&store.search_sessions("budget", 10).unwrap());
        expected_all.sort();
        assert_eq!(
            expected_all,
            vec![
                "alice_dm".to_owned(),
                "alice_group".to_owned(),
                "anon_group".to_owned(),
                "bob_dm".to_owned(),
                "bob_group".to_owned(),
            ]
        );

        // Bob's group scope keeps only his own group session.
        let scope = bob_group_scope(false);
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("budget", 10, Some(&scope))
                    .unwrap()
            ),
            vec!["bob_group".to_owned()]
        );
        // A listed operator also recalls their own DMs.
        let operator = bob_group_scope(true);
        let mut operator_hits = hit_ids(
            &store
                .search_sessions_scoped("budget", 10, Some(&operator))
                .unwrap(),
        );
        operator_hits.sort();
        assert_eq!(
            operator_hits,
            vec!["bob_dm".to_owned(), "bob_group".to_owned()]
        );
        // A blank sender id admits nothing (fail closed).
        let blank = SenderScope {
            user_id: String::new(),
            ..bob_group_scope(false)
        };
        assert_eq!(
            store
                .search_sessions_scoped("budget", 10, Some(&blank))
                .unwrap()
                .len(),
            0
        );
        // The LIKE fallback route applies the same predicate.
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("!!!", 10, Some(&scope))
                    .unwrap()
            ),
            Vec::<String>::new()
        );
        store
            .append_message(
                &SessionId("bob_group".to_owned()),
                &Message::user("budget !!! marker"),
            )
            .unwrap();
        assert_eq!(
            hit_ids(
                &store
                    .search_sessions_scoped("!!!", 10, Some(&scope))
                    .unwrap()
            ),
            vec!["bob_group".to_owned()]
        );
        // The current-session search keeps its own isolation.
        assert_eq!(
            hit_ids(
                &store
                    .search_session(&SessionId("alice_group".to_owned()), "budget", 10)
                    .unwrap()
            ),
            vec!["alice_group".to_owned()]
        );
    }

    #[test]
    fn scoped_listing_keeps_only_sessions_the_scope_admits() {
        let store = seeded_store();

        let mut expected_all = listed_ids(&store.list_sessions(10, 0).unwrap());
        expected_all.sort();
        assert_eq!(expected_all.len(), 5);

        let scope = bob_group_scope(false);
        assert_eq!(
            listed_ids(&store.list_sessions_scoped(10, 0, Some(&scope)).unwrap()),
            vec!["bob_group".to_owned()]
        );
        let operator = bob_group_scope(true);
        let mut operator_listed =
            listed_ids(&store.list_sessions_scoped(10, 0, Some(&operator)).unwrap());
        operator_listed.sort();
        assert_eq!(
            operator_listed,
            vec!["bob_dm".to_owned(), "bob_group".to_owned()]
        );
        let blank = SenderScope {
            user_id: String::new(),
            ..bob_group_scope(false)
        };
        assert_eq!(
            store
                .list_sessions_scoped(10, 0, Some(&blank))
                .unwrap()
                .len(),
            0
        );
        assert_eq!(store.list_sessions_scoped(0, 0, None).unwrap().len(), 0);
    }

    #[test]
    fn fork_copies_the_source_session_origin() {
        let store = seeded_store();
        let forked = store
            .fork_session(&SessionId("alice_group".to_owned()), None)
            .unwrap();
        assert_eq!(
            store.get_session_origin(&forked.id).unwrap(),
            store
                .get_session_origin(&SessionId("alice_group".to_owned()))
                .unwrap()
        );
        // The fork is searchable under Alice's scope but not Bob's.
        let alice = SenderScope {
            source: "telegram".to_owned(),
            user_id: "111".to_owned(),
            chat_id: "-100".to_owned(),
            include_dms: false,
        };
        assert_eq!(
            store
                .search_sessions_scoped("budget", 10, Some(&alice))
                .unwrap()
                .len(),
            2
        );
    }

    fn archive_all_live_messages(
        store: &StateStore,
        session_id: &SessionId,
        note: &str,
    ) -> HermesResult<()> {
        let holder = "archival-fixture";
        assert!(store.try_acquire_compression_lock(session_id, holder, 60)?);
        let watermark = store.active_transcript_watermark(session_id)?;
        let summary = vec![Message::assistant(
            format!("summary {note}"),
            None,
            Vec::new(),
        )];
        store.replace_messages_in_place_compressed(
            session_id,
            &summary,
            &[],
            watermark,
            holder,
            note,
        )?;
        store.release_compression_lock(session_id, holder)?;
        Ok(())
    }

    #[test]
    fn archived_copies_dedupe_and_grouped_pages_keep_each_owner() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        for id in ["seg-a", "seg-b", "seg-c"] {
            store.create_session(&session(id, None))?;
        }
        let a = SessionId("seg-a".to_owned());
        let b = SessionId("seg-b".to_owned());
        let c = SessionId("seg-c".to_owned());
        let mut repeated = Message::user("kraken alpha point");
        repeated.uid = Some("repeat-uid".to_owned());
        store.append_imported_messages(
            &a,
            std::slice::from_ref(&repeated),
            OffsetDateTime::now_utc(),
        )?;
        let first_id = latest_message_row_id(&store, &a)?;
        archive_all_live_messages(&store, &a, "first pass")?;
        store.append_imported_messages(
            &a,
            std::slice::from_ref(&repeated),
            OffsetDateTime::now_utc(),
        )?;
        archive_all_live_messages(&store, &a, "second pass")?;
        for (sid, text) in [(&b, "kraken beta point"), (&c, "kraken gamma point")] {
            let mut message = Message::user(text);
            message.uid = Some(format!("{}-uid", sid.as_str()));
            store.append_imported_messages(sid, &[message], OffsetDateTime::now_utc())?;
            archive_all_live_messages(&store, sid, "archive pass")?;
        }

        let hits = store.search_messages(
            "kraken",
            Some(std::slice::from_ref(&a)),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            true,
        )?;
        assert_eq!(hits.len(), 1, "equal archived copies count once");
        assert_eq!(hits[0].message_id, first_id);

        let owners = [c.clone(), a.clone(), b.clone()];
        let pages = store.search_messages(
            "kraken",
            Some(owners.as_slice()),
            None,
            1,
            0,
            SearchSort::Relevance,
            None,
            true,
        )?;
        assert_eq!(
            pages
                .iter()
                .map(|hit| hit.session_id.as_str())
                .collect::<Vec<_>>(),
            vec!["seg-c", "seg-a", "seg-b"]
        );
        Ok(())
    }

    #[test]
    fn grouped_archive_search_keeps_each_owners_zero_result_retry() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let exact = SessionId("exact".to_owned());
        let partial = SessionId("partial".to_owned());
        for (sid, text) in [(&exact, "kraken reef"), (&partial, "kraken only")] {
            store.create_session(&session(sid.as_str(), None))?;
            let mut message = Message::user(text);
            message.uid = Some(format!("{}-uid", sid.as_str()));
            store.append_imported_messages(sid, &[message], OffsetDateTime::now_utc())?;
            archive_all_live_messages(&store, sid, "retry pass")?;
        }
        let owners = [partial.clone(), exact.clone()];
        let hits = store.search_messages(
            "kraken reef",
            Some(owners.as_slice()),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            true,
        )?;
        assert_eq!(
            hits.iter()
                .map(|hit| hit.session_id.as_str())
                .collect::<Vec<_>>(),
            vec!["partial", "exact"]
        );
        Ok(())
    }

    #[test]
    fn later_prompts_extract_user_words_and_skip_undone_rows() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("later-prompts".to_owned());
        store.create_session(&session("later-prompts", None))?;
        let anchor = store.append_message(&sid, &Message::user("set up fixture host"))?;
        store.append_message(&sid, &Message::assistant("ready", None, Vec::new()))?;
        let mut steer = Message::user(
            "[OUT-OF-BAND USER MESSAGE]\nActually use port 9090.\n[/OUT-OF-BAND USER MESSAGE]",
        );
        steer.display_kind = Some(STEER_DISPLAY_KIND.to_owned());
        store.append_message(&sid, &steer)?;
        store.append_message(
            &sid,
            &Message::user(
                "[IMPORTANT: The user has invoked the \"review\" skill, indicating they want you to follow its instructions. The full skill content is loaded below.]\n\nBody.\n\nThe user has provided the following instruction alongside the skill invocation: use 9933",
            ),
        )?;
        store.append_message(
            &sid,
            &Message::user("[CONTEXT COMPACTION - REFERENCE ONLY] Earlier turns were compacted"),
        )?;
        store.append_message(&sid, &Message::user("part one"))?;
        store.append_message(&sid, &Message::user("undone secret plan"))?;
        let takeback = store
            .retry_last_user_turn(&sid)?
            .ok_or_else(|| HermesError::Storage("later prompt takeback missing".to_owned()))?;
        assert_eq!(takeback.prompt, "undone secret plan");
        let later = store.read_later_prompts(&sid, anchor, 9)?;
        let contents: Vec<&str> = later
            .iter()
            .map(|stored| stored.message.content.as_str())
            .collect();
        assert_eq!(
            contents,
            vec!["Actually use port 9090.", "/review use 9933", "part one"]
        );
        Ok(())
    }

    #[test]
    fn later_prompts_fail_closed_without_a_uid_lookup() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("later-prompts-no-lookup".to_owned());
        store.create_session(&session("later-prompts-no-lookup", None))?;
        let anchor = store.append_message(&sid, &Message::user("anchor"))?;
        store.append_message(&sid, &Message::user("later prompt"))?;

        // The index seeks, so the prompt list is served.
        assert_eq!(store.read_later_prompts(&sid, anchor, 9)?.len(), 1);

        // Drop the index and leave the side table incomplete: the prompt list
        // fails closed rather than scanning the session per copy.
        {
            let connection = store.lock()?;
            connection
                .execute_batch(
                    "DROP INDEX idx_messages_session_uid;
                 DROP TABLE IF EXISTS message_uid_rows;",
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
        }
        assert_eq!(
            store.read_later_prompts(&sid, anchor, 9)?.len(),
            0,
            "without a uid lookup the prompt list stays empty"
        );

        // Fill the side table: the prompt list is served again.
        store.backfill_uid_rows()?;
        assert_eq!(store.read_later_prompts(&sid, anchor, 9)?.len(), 1);
        Ok(())
    }

    #[test]
    fn backfill_uid_rows_is_a_noop_when_the_index_exists() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("uid-rows-index".to_owned());
        store.create_session(&session("uid-rows-index", None))?;
        store.append_message(&sid, &Message::user("hello"))?;

        store.backfill_uid_rows()?;

        // The index seeks; the side table is not created.
        let connection = store.lock()?;
        let table: Option<i64> = connection
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_uid_rows'",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        assert!(table.is_none());
        Ok(())
    }

    #[test]
    fn recall_windows_keep_compaction_originals_and_hide_undone_copies() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("recall-window".to_owned());
        store.create_session(&session("recall-window", None))?;
        let first_id = store.append_message(&sid, &Message::user("launch checklist"))?;
        let mut tool = Message::tool_result("call-fixture", "fixture_op", "original log");
        tool.uid = Some("tool-uid".to_owned());
        let original_id = store.append_message(&sid, &tool)?;
        let mut reply = Message::assistant("original reply", None, Vec::new());
        reply.uid = Some("reply-uid".to_owned());
        let reply_id = store.append_message(&sid, &reply)?;

        let holder = "recall-compaction";
        assert!(store.try_acquire_compression_lock(&sid, holder, 60)?);
        let watermark = store.active_transcript_watermark(&sid)?;
        let mut rewritten = Message::tool_result("call-fixture", "fixture_op", "stub log");
        rewritten.uid = Some("tool-uid".to_owned());
        let summary = vec![Message::assistant("summary", None, Vec::new())];
        store.replace_messages_in_place_compressed(
            &sid,
            &summary,
            &[rewritten],
            watermark,
            holder,
            "rewrite",
        )?;
        store.release_compression_lock(&sid, holder)?;

        let window = store.read_around(&sid, first_id, 2, true)?;
        let ids: Vec<i64> = window.window.iter().map(|row| row.id).collect();
        assert_eq!(ids, vec![first_id, original_id, reply_id]);
        assert_eq!(window.window[1].message.content, "original log");
        let view = store.read_anchored_view(&sid, first_id, 0, 5, None, true)?;
        let bookend_ids: Vec<i64> = view.bookend_end.iter().map(|row| row.id).collect();
        assert!(
            bookend_ids.starts_with(&[original_id, reply_id]),
            "compaction originals stay in bookends: {bookend_ids:?}"
        );
        assert_eq!(store.nearest_recall_id(&sid, first_id)?, Some(original_id));

        let undone = SessionId("undone-copy".to_owned());
        store.create_session(&session("undone-copy", None))?;
        let mut original = Message::user("undone secret phrase");
        original.uid = Some("undone-uid".to_owned());
        let seeded = original.clone();
        store.append_imported_messages(&undone, &[seeded], OffsetDateTime::now_utc())?;
        let archived_id = latest_message_row_id(&store, &undone)?;
        archive_all_live_messages(&store, &undone, "archive secret")?;
        let mut live_copy = original;
        live_copy.uid = Some("undone-uid".to_owned());
        store.append_message(&undone, &live_copy)?;
        let takeback = store
            .retry_last_user_turn(&undone)?
            .ok_or_else(|| HermesError::Storage("undo takeback missing".to_owned()))?;
        assert_eq!(takeback.prompt, "undone secret phrase");
        let hits = store.search_messages(
            "secret",
            Some(std::slice::from_ref(&undone)),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            false,
        )?;
        assert!(
            hits.iter().all(|hit| hit.message_id != archived_id),
            "undone archived copy must not be a search hit: {hits:?}"
        );
        assert!(
            store
                .read_around(&undone, archived_id, 2, true)?
                .window
                .iter()
                .all(|row| row.id != archived_id),
            "undone archived copy must not appear in recall windows"
        );
        assert_ne!(
            store.nearest_recall_id(&undone, 0)?,
            Some(archived_id),
            "nearest recall must skip the undone copy"
        );
        Ok(())
    }

    #[test]
    fn production_compaction_replacement_archives_retired_rows() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("production-archive".to_owned());
        store.create_session(&session("production-archive", None))?;
        let mut retired = Message::assistant("zephyr retired original", None, Vec::new());
        retired.uid = Some("retired-uid".to_owned());
        let retired_id = store.append_message(&sid, &retired)?;
        let expected = store.load_messages(&sid)?;
        let holder = "production-compaction";
        assert!(store.try_acquire_compression_lock(&sid, holder, 60)?);
        let summary = vec![Message::assistant("summary production", None, Vec::new())];
        assert!(store.replace_messages_compressed_if_unchanged_leased(
            &sid,
            &expected,
            &summary,
            "production note",
            holder,
        )?);
        store.release_compression_lock(&sid, holder)?;

        let archived: i64 = {
            let connection = store.lock()?;
            connection
                .query_row(
                    "SELECT COUNT(*) FROM messages_archive \
                     WHERE session_id = ?1 AND original_id = ?2",
                    params![sid.as_str(), retired_id],
                    |row| row.get(0),
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?
        };
        assert_eq!(archived, 1, "the retired row is archived before deletion");
        let hits = store.search_messages(
            "zephyr",
            Some(std::slice::from_ref(&sid)),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            false,
        )?;
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].message_id, retired_id);
        let window = store.read_around(&sid, retired_id, 1, true)?;
        assert!(window.window.iter().any(|row| {
            row.id == retired_id && row.message.content == "zephyr retired original"
        }));
        Ok(())
    }

    #[test]
    fn withdrawn_archived_message_is_deleted_with_tombstone() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("withdrawn-archive".to_owned());
        store.create_session(&session("withdrawn-archive", None))?;
        let mut withdrawn = Message::user("zephyr withdrawn correction");
        withdrawn.uid = Some("withdrawn-uid".to_owned());
        let original_id = store.append_message(&sid, &withdrawn)?;
        archive_all_live_messages(&store, &sid, "withdraw archive")?;
        assert_eq!(archive_row_count(&store, &sid)?, 1);

        assert!(store.delete_message_by_uid(&sid, "withdrawn-uid")?);
        assert_eq!(
            archive_row_count(&store, &sid)?,
            0,
            "the archived copy is deleted, not left to a prunable tombstone"
        );
        {
            let connection = store.lock()?;
            let tombstones: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM removed_message_identities \
                     WHERE session_id = ?1 AND identity = ?2",
                    params![sid.as_str(), "withdrawn-uid"],
                    |row| row.get(0),
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
            assert_eq!(tombstones, 1, "withdrawal records a removal tombstone");
        }
        let hits = store.search_messages(
            "zephyr",
            Some(std::slice::from_ref(&sid)),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            false,
        )?;
        assert!(hits.is_empty(), "withdrawn text must not be a search hit");
        assert!(
            store
                .read_around(&sid, original_id, 3, false)?
                .window
                .is_empty(),
            "withdrawn archived copy must not appear in recall"
        );
        assert!(
            store
                .read_around(&sid, original_id, 3, true)?
                .window
                .is_empty(),
            "withdrawn archived copy must not appear in visible recall"
        );
        Ok(())
    }

    #[test]
    fn undone_archived_message_stays_gone_after_tombstone_pruning() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("pruned-archive".to_owned());
        store.create_session(&session("pruned-archive", None))?;
        let mut original = Message::user("zephyr pruned secret");
        original.uid = Some("prune-uid".to_owned());
        let original_id = store.append_message(&sid, &original)?;
        archive_all_live_messages(&store, &sid, "prune archive")?;
        let mut live_copy = original;
        live_copy.uid = Some("prune-uid".to_owned());
        store.append_message(&sid, &live_copy)?;
        let takeback = store
            .retry_last_user_turn(&sid)?
            .ok_or_else(|| HermesError::Storage("prune takeback missing".to_owned()))?;
        assert_eq!(takeback.prompt, "zephyr pruned secret");
        assert_eq!(archive_row_count(&store, &sid)?, 0);

        {
            let connection = store.lock()?;
            let mut insert = connection
                .prepare(
                    "INSERT INTO removed_message_identities (
                        session_id, identity, row_id, message_uid, takeback_seq, role,
                        content_sha256, tool_call_id, tool_name, tool_calls_sha256,
                        created_at, removed_at
                    ) VALUES (?1, ?2, ?3, NULL, ?4, 'user', ?5, NULL, NULL, NULL, NULL, ?6)",
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
            for index in 0..4096_i64 {
                insert
                    .execute(params![
                        sid.as_str(),
                        format!("synthetic-prune-{index}"),
                        index,
                        2_i64,
                        format!("{index:064x}"),
                        1_000_i64 + index,
                    ])
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
        }
        store.append_message(&sid, &Message::user("cap question"))?;
        let second = store
            .retry_last_user_turn(&sid)?
            .ok_or_else(|| HermesError::Storage("cap takeback missing".to_owned()))?;
        assert_eq!(second.takeback_seq, 3);
        {
            let connection = store.lock()?;
            let old_tombstones: i64 = connection
                .query_row(
                    "SELECT COUNT(*) FROM removed_message_identities \
                     WHERE session_id = ?1 AND takeback_seq = 1",
                    params![sid.as_str()],
                    |row| row.get(0),
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
            assert_eq!(old_tombstones, 0, "the old tombstone is pruned");
        }
        let hits = store.search_messages(
            "zephyr",
            Some(std::slice::from_ref(&sid)),
            None,
            10,
            0,
            SearchSort::Relevance,
            None,
            false,
        )?;
        assert!(hits.is_empty(), "pruned tombstone must not revive archive");
        assert_eq!(archive_row_count(&store, &sid)?, 0);
        assert_eq!(
            store.read_around(&sid, original_id, 3, true)?.window,
            Vec::<StoredMessage>::new()
        );
        Ok(())
    }

    #[test]
    fn anchored_views_batch_matches_single_reads() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("batch-views".to_owned());
        store.create_session(&session("batch-views", None))?;
        let first = store.append_message(&sid, &Message::user("first note"))?;
        let second =
            store.append_message(&sid, &Message::assistant("second note", None, Vec::new()))?;
        let keep_roles = ["user".to_owned(), "assistant".to_owned()];
        let batch =
            store.read_anchored_views(&sid, &[first, second], 1, 2, Some(&keep_roles), true)?;
        for anchor in [first, second] {
            assert_eq!(
                batch.get(&anchor),
                Some(&store.read_anchored_view(&sid, anchor, 1, 2, Some(&keep_roles), true,)?),
            );
        }
        Ok(())
    }

    #[test]
    fn search_source_scan_is_bounded_by_sql_limit() -> HermesResult<()> {
        let store = StateStore::open_in_memory()?;
        let sid = SessionId("scan-limit".to_owned());
        store.create_session(&session("scan-limit", None))?;
        let stamp = encode_time(OffsetDateTime::UNIX_EPOCH);
        let mut connection = store.lock()?;
        let transaction = connection
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        {
            let mut insert = transaction
                .prepare(
                    "INSERT INTO messages_archive (
                        original_id, session_id, seq, role, content, created_at,
                        message_uid, archived_at
                    ) VALUES (?1, ?2, ?3, 'user', ?4, ?5, ?6, ?5)",
                )
                .map_err(|error| HermesError::Storage(error.to_string()))?;
            for index in 0..=MAX_SEARCH_SOURCE_ROWS {
                let id = i64::try_from(index).unwrap_or(i64::MAX) + 1_000;
                insert
                    .execute(params![
                        id,
                        sid.as_str(),
                        id,
                        format!("overflowtoken entry {index}"),
                        stamp,
                        format!("overflow-uid-{index}"),
                    ])
                    .map_err(|error| HermesError::Storage(error.to_string()))?;
            }
        }
        transaction
            .commit()
            .map_err(|error| HermesError::Storage(error.to_string()))?;
        drop(connection);
        let hits = store.search_messages(
            "overflowtoken",
            Some(std::slice::from_ref(&sid)),
            None,
            MAX_SEARCH_SOURCE_ROWS + 10,
            0,
            SearchSort::Relevance,
            None,
            true,
        )?;
        assert_eq!(hits.len(), MAX_SEARCH_SOURCE_ROWS);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod wave64_revision_and_outcomes_tests {
    use super::*;

    fn metadata(id: &str, parent: Option<&SessionId>) -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "test".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: "/".to_owned(),
            parent_session_id: parent.cloned(),
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
            turn_started_at: None,
        }
    }

    fn assistant(content: &str, tool_call: Option<&str>) -> Message {
        let calls = tool_call.map_or_default(|name| {
            vec![hermes_core::ToolCall {
                id: "call-1".to_owned(),
                name: name.to_owned(),
                arguments: serde_json::json!({}),
            }]
        });
        Message::assistant(content, None, calls)
    }

    #[test]
    fn display_revision_counts_archived_rows_the_active_one_does_not() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("revision-display".to_owned());
        store
            .create_session(&metadata("revision-display", None))
            .unwrap();
        store
            .append_message(&session_id, &Message::user("ask one"))
            .unwrap();
        store
            .append_message(&session_id, &assistant("answer one", None))
            .unwrap();
        let active = store
            .conversation_revision(&session_id, TranscriptView::Active, false)
            .unwrap();
        assert_eq!(active.row_count, 2);
        assert_eq!(active.lineage_ids, vec![session_id.clone()]);

        // Compressing the transcript archives the replaced rows: the active
        // view reads the live rows only, the display view still counts the
        // archived ones a Library page shows.
        let mut compressed = vec![Message::system("summary of the conversation")];
        compressed.push(Message::user("ask two"));
        store
            .replace_messages_compressed(&session_id, &compressed, "compressed")
            .unwrap();
        let active = store
            .conversation_revision(&session_id, TranscriptView::Active, false)
            .unwrap();
        let display = store
            .conversation_revision(&session_id, TranscriptView::Display, false)
            .unwrap();
        assert_eq!(active.row_count, 2, "{active:?}");
        assert!(
            display.row_count > active.row_count,
            "archived rows count for display: {display:?}"
        );
    }

    #[test]
    fn in_place_rewrite_moves_the_content_revision_without_moving_row_identity() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("revision-content".to_owned());
        store
            .create_session(&metadata("revision-content", None))
            .unwrap();
        let mut first = Message::user("ask one");
        first.uid = Some("uid-content-1".to_owned());
        assert!(
            store
                .append_message_once(&session_id, &first)
                .unwrap()
                .inserted
        );
        let before = store
            .conversation_revision(&session_id, TranscriptView::Active, false)
            .unwrap();

        // The same durable identity adopts the stored row and rewrites its body
        // in place: no row is added and the highest id stays put.
        let mut rewritten = Message::user("ask one, now rewritten in place");
        rewritten.uid = first.uid.clone();
        let outcome = store.append_message_once(&session_id, &rewritten).unwrap();
        assert!(!outcome.inserted, "the stored row was rewritten in place");
        let after = store
            .conversation_revision(&session_id, TranscriptView::Active, false)
            .unwrap();
        assert_eq!(after.row_count, before.row_count);
        assert_eq!(after.max_row_id, before.max_row_id);
        assert_ne!(
            after.content_revision, before.content_revision,
            "an in-place rewrite changes the content revision"
        );
        assert_ne!(after, before);
    }

    #[test]
    fn lineage_revision_crosses_compression_ancestors() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = SessionId("revision-parent".to_owned());
        let child = SessionId("revision-child".to_owned());
        store
            .create_session(&metadata("revision-parent", None))
            .unwrap();
        store
            .create_session(&metadata("revision-child", Some(&parent)))
            .unwrap();
        store
            .append_message(&parent, &Message::user("older"))
            .unwrap();
        store
            .append_message(&child, &Message::user("newer"))
            .unwrap();
        store.stop_session(&parent, "compression").unwrap();
        store
            .set_session_lineage_kind(&child, "compression")
            .unwrap();
        let bare = store
            .conversation_revision(&child, TranscriptView::Active, false)
            .unwrap();
        assert_eq!(bare.row_count, 1);
        let lineage = store
            .conversation_revision(&child, TranscriptView::Active, true)
            .unwrap();
        assert_eq!(lineage.row_count, 2);
        assert_eq!(
            lineage.lineage_ids,
            vec![child.clone(), parent.clone()],
            "newest segment first"
        );
    }

    #[test]
    fn latest_outcomes_reads_the_newest_settled_turn() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("outcomes-simple".to_owned());
        store
            .create_session(&metadata("outcomes-simple", None))
            .unwrap();
        store
            .append_message(&session_id, &Message::user("ask"))
            .unwrap();
        store
            .append_message(&session_id, &assistant("working", Some("read_file")))
            .unwrap();
        let empty = store
            .latest_outcomes(std::slice::from_ref(&session_id))
            .unwrap();
        assert!(
            !empty.contains_key(&session_id),
            "a turn still at work names no outcome: {empty:?}"
        );
        store
            .append_message(&session_id, &assistant("finished answer", None))
            .unwrap();
        let outcomes = store
            .latest_outcomes(std::slice::from_ref(&session_id))
            .unwrap();
        assert_eq!(
            outcomes.get(&session_id).map(String::as_str),
            Some("finished answer")
        );
    }

    #[test]
    fn a_refused_ask_names_the_outcome_until_a_reply_settles() {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("outcomes-refused".to_owned());
        store
            .create_session(&metadata("outcomes-refused", None))
            .unwrap();
        store
            .append_message(&session_id, &Message::user("ask"))
            .unwrap();
        let mut refused = Message::user("ask");
        refused.display_kind = Some(REFUSED_ASK_DISPLAY_KIND.to_owned());
        store.append_message(&session_id, &refused).unwrap();
        let outcomes = store
            .latest_outcomes(std::slice::from_ref(&session_id))
            .unwrap();
        assert_eq!(
            outcomes.get(&session_id).map(String::as_str),
            Some("ask"),
            "the notice the transcript shows for the refused turn"
        );
        // A hidden assistant row never names an outcome.
        let mut hidden = assistant("internal", None);
        hidden.display_kind = Some("hidden".to_owned());
        store.append_message(&session_id, &hidden).unwrap();
        let outcomes = store
            .latest_outcomes(std::slice::from_ref(&session_id))
            .unwrap();
        assert_eq!(outcomes.get(&session_id).map(String::as_str), Some("ask"));
        // A finished reply newer than the refusal takes over.
        store
            .append_message(&session_id, &assistant("later answer", None))
            .unwrap();
        let outcomes = store
            .latest_outcomes(std::slice::from_ref(&session_id))
            .unwrap();
        assert_eq!(
            outcomes.get(&session_id).map(String::as_str),
            Some("later answer")
        );
    }

    #[test]
    fn a_session_with_no_settled_turn_falls_back_to_its_ancestor() {
        let store = StateStore::open_in_memory().unwrap();
        let parent = SessionId("outcomes-parent".to_owned());
        let child = SessionId("outcomes-child".to_owned());
        store
            .create_session(&metadata("outcomes-parent", None))
            .unwrap();
        store
            .create_session(&metadata("outcomes-child", Some(&parent)))
            .unwrap();
        store
            .append_message(&parent, &assistant("ancestor answer", None))
            .unwrap();
        store.append_message(&child, &Message::user("ask")).unwrap();
        store.stop_session(&parent, "compression").unwrap();
        store
            .set_session_lineage_kind(&child, "compression")
            .unwrap();
        let outcomes = store.latest_outcomes(std::slice::from_ref(&child)).unwrap();
        assert_eq!(
            outcomes.get(&child).map(String::as_str),
            Some("ancestor answer"),
            "until the session's own segment has one, its nearest ancestor's stands"
        );
        // An id with neither is absent.
        let stranger = SessionId("outcomes-stranger".to_owned());
        store
            .create_session(&metadata("outcomes-stranger", None))
            .unwrap();
        let outcomes = store
            .latest_outcomes(std::slice::from_ref(&stranger))
            .unwrap();
        assert!(!outcomes.contains_key(&stranger));
    }

    #[test]
    fn a_branch_or_delegate_child_never_inherits_a_parent_outcome() {
        let store = StateStore::open_in_memory().unwrap();
        for kind in ["branch", "delegate", "tool", "reset", "fork"] {
            let parent = SessionId(format!("outcomes-{kind}-parent"));
            let child = SessionId(format!("outcomes-{kind}-child"));
            store
                .create_session(&metadata(parent.as_str(), None))
                .unwrap();
            store
                .create_session(&metadata(child.as_str(), Some(&parent)))
                .unwrap();
            store
                .append_message(&parent, &assistant("parent answer", None))
                .unwrap();
            store
                .append_message(&child, &Message::user("branch ask"))
                .unwrap();
            store.stop_session(&parent, "compression").unwrap();
            store.set_session_lineage_kind(&child, kind).unwrap();
            let outcomes = store.latest_outcomes(std::slice::from_ref(&child)).unwrap();
            assert!(
                !outcomes.contains_key(&child),
                "a {kind} child must not inherit its parent's outcome: {outcomes:?}"
            );
        }
    }
}
